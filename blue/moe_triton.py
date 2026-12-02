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


    @triton.jit
    def _expert_up_quant_kernel(x_ptr, expert_ptr, table_ptr, scale_table_ptr, act_ptr, D, H, TOP_K, N_EXPERTS,
                                PACKED, GROUPS, INT4: tl.constexpr, GROUP: tl.constexpr,
                                BH: tl.constexpr, BD: tl.constexpr):
        """Montée des experts quantifiés : INT8 (échelle par ligne, [2H, D]) ou INT4 (octets [2H, D'/2], poids
        2j en 4 bits bas et 2j + 1 en 4 bits hauts, valeurs u4 - 8, échelle FP16 par groupe de GROUP)."""
        slot = tl.program_id(0).to(tl.int64)
        hidden = tl.program_id(1) * BH + tl.arange(0, BH)
        hmask = hidden < H
        expert = tl.load(expert_ptr + slot)
        gate = tl.zeros((BH,), dtype=tl.float32)
        up = tl.zeros((BH,), dtype=tl.float32)
        if expert < N_EXPERTS:
            token = slot // TOP_K
            gate_rows = hidden.to(tl.int64)
            up_rows = (H + hidden).to(tl.int64)
            if INT4:
                weights = tl.load(table_ptr + expert).to(tl.pointer_type(tl.uint8))
                scales = tl.load(scale_table_ptr + expert).to(tl.pointer_type(tl.float16))
                for start in range(0, PACKED, BD):
                    pairs = start + tl.arange(0, BD)
                    pmask = pairs < PACKED
                    block = hmask[:, None] & pmask[None, :]
                    even = 2 * pairs
                    x_even = tl.load(x_ptr + token * D + even, mask=pmask & (even < D), other=0.0).to(tl.float32)
                    x_odd = tl.load(x_ptr + token * D + even + 1, mask=pmask & (even + 1 < D), other=0.0).to(tl.float32)
                    for half in tl.static_range(2):
                        rows = gate_rows if half == 0 else up_rows
                        packed = tl.load(weights + rows[:, None] * PACKED + pairs[None, :], mask=block, other=0)
                        scale = tl.load(scales + rows[:, None] * GROUPS + even[None, :] // GROUP, mask=block,
                                        other=0.0).to(tl.float32)
                        low = (packed & 0x0F).to(tl.float32) - 8.0
                        high = ((packed >> 4) & 0x0F).to(tl.float32) - 8.0
                        value = tl.sum(scale * (low * x_even[None, :] + high * x_odd[None, :]), axis=1)
                        if half == 0:
                            gate += value
                        else:
                            up += value
            else:
                weights = tl.load(table_ptr + expert).to(tl.pointer_type(tl.int8))
                scales = tl.load(scale_table_ptr + expert).to(tl.pointer_type(tl.float32))
                for start in range(0, D, BD):
                    cols = start + tl.arange(0, BD)
                    cmask = cols < D
                    block = hmask[:, None] & cmask[None, :]
                    x = tl.load(x_ptr + token * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    w_gate = tl.load(weights + gate_rows[:, None] * D + cols[None, :], mask=block, other=0)
                    w_up = tl.load(weights + up_rows[:, None] * D + cols[None, :], mask=block, other=0)
                    gate += tl.sum(w_gate.to(tl.float32) * x[None, :], axis=1)
                    up += tl.sum(w_up.to(tl.float32) * x[None, :], axis=1)
                gate *= tl.load(scales + gate_rows, mask=hmask, other=0.0)
                up *= tl.load(scales + up_rows, mask=hmask, other=0.0)
        activation = gate / (1.0 + tl.exp(-gate))
        tl.store(act_ptr + slot * H + hidden, activation * up, mask=hmask)

    @triton.jit
    def _expert_down_quant_kernel(act_ptr, expert_ptr, weight_ptr, table_ptr, scale_table_ptr, out_ptr, D, H,
                                  N_EXPERTS, PACKED, GROUPS, INT4: tl.constexpr, GROUP: tl.constexpr,
                                  BD: tl.constexpr, BH: tl.constexpr):
        """Descente des experts quantifiés (mêmes formats, poids [D, H]) pondérée par le routage."""
        slot = tl.program_id(0).to(tl.int64)
        rows = tl.program_id(1) * BD + tl.arange(0, BD)
        rmask = rows < D
        rows64 = rows.to(tl.int64)
        expert = tl.load(expert_ptr + slot)
        total = tl.zeros((BD,), dtype=tl.float32)
        if expert < N_EXPERTS:
            if INT4:
                weights = tl.load(table_ptr + expert).to(tl.pointer_type(tl.uint8))
                scales = tl.load(scale_table_ptr + expert).to(tl.pointer_type(tl.float16))
                for start in range(0, PACKED, BH):
                    pairs = start + tl.arange(0, BH)
                    pmask = pairs < PACKED
                    block = rmask[:, None] & pmask[None, :]
                    even = 2 * pairs
                    a_even = tl.load(act_ptr + slot * H + even, mask=pmask & (even < H), other=0.0)
                    a_odd = tl.load(act_ptr + slot * H + even + 1, mask=pmask & (even + 1 < H), other=0.0)
                    packed = tl.load(weights + rows64[:, None] * PACKED + pairs[None, :], mask=block, other=0)
                    scale = tl.load(scales + rows64[:, None] * GROUPS + even[None, :] // GROUP, mask=block,
                                    other=0.0).to(tl.float32)
                    low = (packed & 0x0F).to(tl.float32) - 8.0
                    high = ((packed >> 4) & 0x0F).to(tl.float32) - 8.0
                    total += tl.sum(scale * (low * a_even[None, :] + high * a_odd[None, :]), axis=1)
            else:
                weights = tl.load(table_ptr + expert).to(tl.pointer_type(tl.int8))
                scales = tl.load(scale_table_ptr + expert).to(tl.pointer_type(tl.float32))
                for start in range(0, H, BH):
                    cols = start + tl.arange(0, BH)
                    cmask = cols < H
                    activation = tl.load(act_ptr + slot * H + cols, mask=cmask, other=0.0)
                    w_down = tl.load(weights + rows64[:, None] * H + cols[None, :], mask=rmask[:, None] & cmask[None, :],
                                     other=0)
                    total += tl.sum(w_down.to(tl.float32) * activation[None, :], axis=1)
                total *= tl.load(scales + rows64, mask=rmask, other=0.0)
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
    if hasattr(experts[0].up_gate, "weight_int8") or hasattr(experts[0].up_gate, "weight_packed"):
        return _routed_quantized_experts(tokens, experts, selected, weights, n_experts)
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


def _routed_quantized_experts(tokens, experts, selected, weights, n_experts):
    """Experts SwiGLU aux projections quantifiées (``Int8Linear`` ou ``Int4Linear``, sans KAN)."""
    count, dim = tokens.shape
    top_k = selected.size(1)
    first_up, first_down = experts[0].up_gate, experts[0].down
    hidden = first_down.in_features
    int4 = hasattr(first_up, "weight_packed")
    field = "weight_packed" if int4 else "weight_int8"
    up_table = _pointer_table([getattr(expert.up_gate, field) for expert in experts], tokens.device)
    up_scales = _pointer_table([expert.up_gate.weight_scale for expert in experts], tokens.device)
    down_table = _pointer_table([getattr(expert.down, field) for expert in experts], tokens.device)
    down_scales = _pointer_table([expert.down.weight_scale for expert in experts], tokens.device)
    x = tokens.contiguous()
    slots = count * top_k
    flat_selected = selected.reshape(-1).contiguous()
    group = first_up.group_size if int4 else 2
    up_packed, up_groups = (first_up.weight_packed.size(1), first_up.n_groups) if int4 else (1, 1)
    down_packed, down_groups = (first_down.weight_packed.size(1), first_down.n_groups) if int4 else (1, 1)
    activation = torch.empty(slots, hidden, device=tokens.device, dtype=torch.float32)
    _expert_up_quant_kernel[(slots, triton.cdiv(hidden, 8))](
        x, flat_selected, up_table, up_scales, activation, dim, hidden, top_k, n_experts, up_packed, up_groups,
        INT4=int4, GROUP=group, BH=8, BD=128 if int4 else 256, num_warps=2)
    out = torch.empty(slots, dim, device=tokens.device, dtype=tokens.dtype)
    _expert_down_quant_kernel[(slots, triton.cdiv(dim, 8))](
        activation, flat_selected, weights.reshape(-1).float().contiguous(), down_table, down_scales, out, dim,
        hidden, n_experts, down_packed, down_groups, INT4=int4, GROUP=group, BD=8, BH=256 if int4 else 512,
        num_warps=2)
    return out.view(count, top_k, dim).sum(1)
