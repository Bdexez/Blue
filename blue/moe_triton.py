"""Experts routés du MoE au décodage, en deux noyaux Triton sans synchronisation (CUDA).

Au décodage, chaque couche ne route que quelques créneaux (tokens × top_k). La boucle par
expert lit les effectifs de chaque expert sur l'hôte (une synchronisation par couche) puis
lance une vingtaine de petits noyaux ; empiler les poids des experts pour un calcul groupé
coûterait plus qu'il ne rapporte. Ici, une table des adresses des poids de chaque expert
permet à chaque créneau de lire directement les poids de son expert : un noyau calcule
silu(porte) · montée (avec le terme de Tchebychev des experts KAN), un second la descente
pondérée. Inférence seulement (sans gradient).
"""

import torch

from .triton_support import triton_device

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

MAX_SLOTS = 64


def triton_ready(tokens: torch.Tensor, slots: int) -> bool:
    return (triton_device(tokens) and slots <= MAX_SLOTS
            and not (torch.is_grad_enabled() and tokens.requires_grad)
            and not torch.is_autocast_enabled("cuda"))


if triton is not None:

    @triton.jit
    def _expert_up_kernel(x_ptr, expert_ptr, table_ptr, coeff_table_ptr, act_ptr, D, H, TOP_K, N_EXPERTS, KAN_DEGREE,
                          BH: tl.constexpr, BD: tl.constexpr, KAN: tl.constexpr):
        slot = tl.program_id(0).to(tl.int64)
        hidden = tl.program_id(1) * BH + tl.arange(0, BH)
        hmask = hidden < H
        expert = tl.load(expert_ptr + slot)
        gate = tl.zeros((BH,), dtype=tl.float32)
        up = tl.zeros((BH,), dtype=tl.float32)
        if expert < N_EXPERTS:  # Expert nul : aucun calcul, activation nulle.
            weights = tl.load(table_ptr + expert).to(tl.pointer_type(x_ptr.dtype.element_ty))
            token = slot // TOP_K
            for start in range(0, D, BD):
                cols = start + tl.arange(0, BD)
                cmask = cols < D
                x = tl.load(x_ptr + token * D + cols, mask=cmask, other=0.0).to(tl.float32)
                block = hmask[:, None] & cmask[None, :]
                w_gate = tl.load(weights + hidden[:, None] * D + cols[None, :], mask=block, other=0.0)
                w_up = tl.load(weights + (H + hidden[:, None]) * D + cols[None, :], mask=block, other=0.0)
                gate += tl.sum(w_gate.to(tl.float32) * x[None, :], axis=1)
                up += tl.sum(w_up.to(tl.float32) * x[None, :], axis=1)
        activation = gate / (1.0 + tl.exp(-gate))
        if KAN:
            # Terme de Tchebychev de SwiGLU : somme des T_k(tanh(porte)) * c_k, k = 2..degré.
            chebyshev = tl.zeros((BH,), dtype=tl.float32)
            if expert < N_EXPERTS:
                coefficients = tl.load(coeff_table_ptr + expert).to(tl.pointer_type(x_ptr.dtype.element_ty))
                z = 2.0 / (1.0 + tl.exp(-2.0 * gate)) - 1.0
                previous, current = tl.full((BH,), 1.0, tl.float32), z
                for order in range(KAN_DEGREE - 1):
                    previous, current = current, 2.0 * z * current - previous
                    chebyshev += current * tl.load(coefficients + order * H + hidden, mask=hmask, other=0.0).to(tl.float32)
            activation += chebyshev
        tl.store(act_ptr + slot * H + hidden, activation * up, mask=hmask)

    @triton.jit
    def _expert_down_kernel(act_ptr, expert_ptr, weight_ptr, table_ptr, out_ptr, D, H, N_EXPERTS,
                            BD: tl.constexpr, BH: tl.constexpr):
        slot = tl.program_id(0).to(tl.int64)
        rows = tl.program_id(1) * BD + tl.arange(0, BD)
        rmask = rows < D
        expert = tl.load(expert_ptr + slot)
        total = tl.zeros((BD,), dtype=tl.float32)
        if expert < N_EXPERTS:
            weights = tl.load(table_ptr + expert).to(tl.pointer_type(out_ptr.dtype.element_ty))
            for start in range(0, H, BH):
                cols = start + tl.arange(0, BH)
                cmask = cols < H
                activation = tl.load(act_ptr + slot * H + cols, mask=cmask, other=0.0)
                w_down = tl.load(weights + rows[:, None] * H + cols[None, :], mask=rmask[:, None] & cmask[None, :],
                                 other=0.0)
                total += tl.sum(w_down.to(tl.float32) * activation[None, :], axis=1)
        total = total * tl.load(weight_ptr + slot)
        tl.store(out_ptr + slot * D + rows, total, mask=rmask)


_TABLES = {}


def _pointer_table(weights, device):
    """Adresses des poids des experts, mises en cache tant que les tenseurs ne changent pas."""
    key = tuple(weight.data_ptr() for weight in weights)
    table = _TABLES.get(key)
    if table is None:
        if len(_TABLES) > 256:
            _TABLES.clear()
        table = _TABLES[key] = torch.tensor(key, dtype=torch.int64, device=device)
    return table


def routed_experts(tokens, experts, selected, weights, n_experts):
    """Somme pondérée des experts choisis [T, D] ; ``selected`` et ``weights`` [T, top_k]."""
    # Triton lance sur le GPU courant : celui des tenseurs (--device cuda:1) doit l'être.
    with torch.cuda.device(tokens.device):
        return _routed_experts(tokens, experts, selected, weights, n_experts)


def _routed_experts(tokens, experts, selected, weights, n_experts):
    count, dim = tokens.shape
    top_k = selected.size(1)
    hidden = experts[0].down.in_features
    up_gate = [expert.up_gate.weight for expert in experts]
    down = [expert.down.weight for expert in experts]
    dtype = up_gate[0].dtype
    kan_degree = experts[0].kan_degree if experts[0].kan_coeffs is not None else 0
    up_table = _pointer_table(up_gate, tokens.device)
    # Sans KAN, la table des coefficients n'est pas lue : celle des poids tient lieu d'argument.
    coefficients = _pointer_table([expert.kan_coeffs for expert in experts], tokens.device) if kan_degree else up_table
    x = tokens.to(dtype).contiguous()
    slots = count * top_k
    flat_selected = selected.reshape(-1).contiguous()
    activation = torch.empty(slots, hidden, device=tokens.device, dtype=torch.float32)
    # Blocs étroits et longs, 2 warps : plus de programmes pour lire les poids (seul coût de ces noyaux).
    # Mesuré, D=768, H=2048, BF16, 2 créneaux : montée 76 -> 34 µs, descente 51 -> 17 µs ; D=256, H=512,
    # FP32, 16 créneaux : 49 -> 20 µs et 25 -> 11 µs.
    _expert_up_kernel[(slots, triton.cdiv(hidden, 8))](
        x, flat_selected, up_table, coefficients, activation, dim, hidden, top_k,
        n_experts, kan_degree, BH=8, BD=256, KAN=bool(kan_degree), num_warps=2)
    out = torch.empty(slots, dim, device=tokens.device, dtype=dtype)
    _expert_down_kernel[(slots, triton.cdiv(dim, 8))](
        activation, flat_selected, weights.reshape(-1).float().contiguous(), _pointer_table(down, tokens.device),
        out, dim, hidden, n_experts, BD=8, BH=512, num_warps=2)
    return out.view(count, top_k, dim).sum(1)
