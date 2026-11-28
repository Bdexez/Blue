"""Normalisation RMS stable (sans débordement) en un noyau Triton par passe (CUDA).

La version PyTorch de ``RMSNorm(stable=True)`` divise chaque ligne par son maximum absolu
avant d'élever au carré, puis compense dans eps : une dizaine de petits noyaux par appel,
soit plusieurs centaines par bloc du preset ``hyper``. Ici, la mise à l'échelle se fait en
registres : un noyau pour la passe avant, un pour la passe arrière, en FP32.

Avec s = x / m (m = max(|x|, 1)) et r = (mean(s²) + eps / m²)^(-1/2), la sortie normalisée vaut
y = s · r = x / sqrt(mean(x²) + eps) ; le gain w est appliqué dans le même noyau. En arrière, avec
dn = dsortie · w : dx = (r / m) · (dn - y · mean(y · dn)) et dw = Σ_lignes dsortie · y.
"""

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_FP32 = torch.finfo(torch.float32)


def triton_ready(x: torch.Tensor, eps: float) -> bool:
    return (triton is not None and x.is_cuda and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and _FP32.tiny <= eps <= _FP32.max and 0 < x.size(-1) <= 65536
            and torch.cuda.get_device_capability(x.device) >= (7, 0))


if triton is not None:

    @triton.jit
    def _stable_rms_forward(x_ptr, w_ptr, y_ptr, scale_ptr, rstd_ptr, N, D, eps,
                            ROWS: tl.constexpr, BLOCK: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK)
        rmask = rows < N
        mask = rmask[:, None] & (cols < D)[None, :]
        x = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1.0)
        scaled = x / scale[:, None]
        rstd = 1.0 / tl.sqrt(tl.sum(scaled * scaled, axis=1) / D + (eps / scale) / scale)
        weight = tl.load(w_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
        y = scaled * rstd[:, None] * weight[None, :]
        tl.store(y_ptr + rows[:, None] * D + cols[None, :], y.to(y_ptr.dtype.element_ty), mask=mask)
        tl.store(scale_ptr + rows, scale, mask=rmask)
        tl.store(rstd_ptr + rows, rstd, mask=rmask)

    @triton.jit
    def _stable_rms_backward(x_ptr, w_ptr, dy_ptr, scale_ptr, rstd_ptr, dx_ptr, dw_ptr, N, D,
                             ROWS: tl.constexpr, BLOCK: tl.constexpr):
        block = tl.program_id(0)
        rows = block.to(tl.int64) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK)
        rmask = rows < N
        mask = rmask[:, None] & (cols < D)[None, :]
        x = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + rows, mask=rmask, other=1.0)
        rstd = tl.load(rstd_ptr + rows, mask=rmask, other=0.0)
        weight = tl.load(w_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
        y = (x / scale[:, None]) * rstd[:, None]
        # Gradient du gain : somme partielle sur les lignes du bloc (additionnée ensuite, sans atomiques).
        tl.store(dw_ptr + block * D + cols, tl.sum(tl.where(mask, dy * y, 0.0), axis=0), mask=cols < D)
        dn = dy * weight[None, :]
        correction = tl.sum(y * dn, axis=1) / D
        dx = (rstd / scale)[:, None] * (dn - y * correction[:, None])
        tl.store(dx_ptr + rows[:, None] * D + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _launch(dim):
    block = triton.next_power_of_2(dim)
    rows = max(1, min(16, 4096 // block))  # Plusieurs lignes par programme pour les lignes courtes.
    return block, rows, max(1, min(16, rows * block // 256))


class _StableRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        dim = x.size(-1)
        flat = x.contiguous().view(-1, dim)
        rows = flat.size(0)
        out = torch.empty(flat.shape, device=x.device, dtype=torch.promote_types(x.dtype, weight.dtype))
        scale = torch.empty(rows, device=x.device, dtype=torch.float32)
        rstd = torch.empty_like(scale)
        if rows:
            block, per_program, warps = _launch(dim)
            _stable_rms_forward[(triton.cdiv(rows, per_program),)](flat, weight, out, scale, rstd, rows, dim, eps,
                                                                    ROWS=per_program, BLOCK=block, num_warps=warps)
        ctx.save_for_backward(flat, weight, scale, rstd)
        ctx.shape = x.shape
        return out.view(*x.shape[:-1], dim)

    @staticmethod
    @once_differentiable  # Noyaux non différentiables : dérivée seconde refusée, pas fausse.
    def backward(ctx, grad):
        flat, weight, scale, rstd = ctx.saved_tensors
        rows, dim = flat.shape
        dx = torch.empty_like(flat)
        block, per_program, warps = _launch(dim)
        programs = triton.cdiv(rows, per_program)
        partial = torch.zeros(max(programs, 1), dim, device=flat.device, dtype=torch.float32)
        if rows:
            _stable_rms_backward[(programs,)](flat, weight, grad.contiguous().view(-1, dim), scale, rstd, dx, partial,
                                              rows, dim, ROWS=per_program, BLOCK=block, num_warps=warps)
        return dx.view(ctx.shape), partial.sum(0).to(weight.dtype), None


def stable_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """x / sqrt(mean(x²) + eps) · weight [..., D], calculée en FP32 sans débordement pour toute entrée finie."""
    # Triton lance sur le GPU courant : celui des tenseurs (--device cuda:1) doit l'être. Autograd règle
    # déjà le GPU de ses fils pour la passe arrière.
    with torch.cuda.device(x.device):
        return _StableRMSNorm.apply(x, weight, float(eps))
