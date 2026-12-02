"""Produits matrice-vecteur sur poids quantifiés (INT8 par canal, INT4 symétrique par groupes), en Triton (CUDA).

Au décodage, ``Int8Linear`` et ``Int4Linear`` reconstruisaient toute la matrice de poids à chaque appel avant
le produit : bien plus de lectures et d'écritures que le produit lui-même. Ici, chaque programme lit les poids
quantifiés d'un bloc de sorties, les déquantifie en registres et accumule en FP32, pour quelques lignes
d'entrée (décodage d'un prompt, faisceau) : mêmes valeurs que le chemin déquantifié, à l'ordre des sommes près.
"""

import torch

from .triton_support import triton_device

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

# Au-delà, le chemin déquantifié (un seul produit matriciel) reprend l'avantage.
MAX_ROWS = 8


def triton_ready(x: torch.Tensor) -> bool:
    return (triton_device(x) and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and x.numel() // x.size(-1) <= MAX_ROWS and not (torch.is_grad_enabled() and x.requires_grad))


if triton is not None:

    @triton.jit
    def _int8_gemv_kernel(x_ptr, w_ptr, scale_ptr, out_ptr, N, K, BN: tl.constexpr, BK: tl.constexpr):
        rows = tl.program_id(0) * BN + tl.arange(0, BN)
        m = tl.program_id(1).to(tl.int64)
        rmask = rows < N
        total = tl.zeros((BN,), dtype=tl.float32)
        for start in range(0, K, BK):
            cols = start + tl.arange(0, BK)
            cmask = cols < K
            x = tl.load(x_ptr + m * K + cols, mask=cmask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + rows[:, None].to(tl.int64) * K + cols[None, :], mask=rmask[:, None] & cmask[None, :],
                        other=0)
            total += tl.sum(w.to(tl.float32) * x[None, :], axis=1)
        scale = tl.load(scale_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
        tl.store(out_ptr + m * N + rows, total * scale, mask=rmask)

    @triton.jit
    def _int4_gemv_kernel(x_ptr, w_ptr, scale_ptr, out_ptr, N, K, PACKED, GROUPS, GROUP: tl.constexpr,
                          BN: tl.constexpr, BK: tl.constexpr):
        # Octet j d'une ligne : poids 2j (4 bits bas) et 2j + 1 (4 bits hauts), valeurs u4 - 8 ; une échelle
        # FP16 par groupe de GROUP poids. Entrées paires et impaires lues séparément (pas d'entrelacement).
        rows = tl.program_id(0) * BN + tl.arange(0, BN)
        m = tl.program_id(1).to(tl.int64)
        rmask = rows < N
        total = tl.zeros((BN,), dtype=tl.float32)
        for start in range(0, PACKED, BK):
            pairs = start + tl.arange(0, BK)
            pmask = pairs < PACKED
            block = rmask[:, None] & pmask[None, :]
            packed = tl.load(w_ptr + rows[:, None].to(tl.int64) * PACKED + pairs[None, :], mask=block, other=0)
            low = (packed & 0x0F).to(tl.float32) - 8.0
            high = ((packed >> 4) & 0x0F).to(tl.float32) - 8.0
            even = 2 * pairs
            x_even = tl.load(x_ptr + m * K + even, mask=pmask & (even < K), other=0.0).to(tl.float32)
            x_odd = tl.load(x_ptr + m * K + even + 1, mask=pmask & (even + 1 < K), other=0.0).to(tl.float32)
            scale = tl.load(scale_ptr + rows[:, None].to(tl.int64) * GROUPS + even[None, :] // GROUP, mask=block,
                            other=0.0).to(tl.float32)
            total += tl.sum(scale * (low * x_even[None, :] + high * x_odd[None, :]), axis=1)
        tl.store(out_ptr + m * N + rows, total, mask=rmask)


def _rows(x):
    return x.reshape(-1, x.size(-1)).contiguous()


def int8_linear(x, weight, scale, bias):
    """``x @ (weight * scale)ᵀ + bias`` pour ``weight`` INT8 [N, K] et ``scale`` [N, 1]."""
    flat = _rows(x)
    out = torch.empty(flat.size(0), weight.size(0), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _int8_gemv_kernel[(triton.cdiv(weight.size(0), 8), flat.size(0))](
            flat, weight, scale, out, weight.size(0), weight.size(1), BN=8, BK=256, num_warps=2)
    out = out.to(x.dtype)
    if bias is not None:
        out = out + bias.to(x.dtype)
    return out.view(*x.shape[:-1], weight.size(0))


def int4_linear(x, packed, scale, bias, group_size):
    """Produit par ``Int4Linear`` : ``packed`` uint8 [N, K'/2], ``scale`` FP16 [N, K'/G, 1]."""
    flat = _rows(x)
    n, groups = packed.size(0), scale.size(1)
    out = torch.empty(flat.size(0), n, device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _int4_gemv_kernel[(triton.cdiv(n, 8), flat.size(0))](
            flat, packed, scale, out, n, flat.size(1), packed.size(1), groups, GROUP=group_size, BN=8, BK=128,
            num_warps=2)
    out = out.to(x.dtype)
    if bias is not None:
        out = out + bias.to(x.dtype)
    return out.view(*x.shape[:-1], n)
