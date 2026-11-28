"""Normalisation RMS stable (sans débordement) en un noyau Triton par passe (CUDA).

La version PyTorch de ``RMSNorm(stable=True)`` divise chaque ligne par son maximum absolu
avant d'élever au carré, puis compense dans eps : une dizaine de petits noyaux par appel,
soit plusieurs centaines par bloc du preset ``hyper``. Ici, la mise à l'échelle se fait en
registres : un noyau pour la passe avant, un pour la passe arrière, en FP32.

Avec s = x / m (m = max(|x|, 1)) et r = (mean(s²) + eps / m²)^(-1/2), la sortie vaut
y = s · r = x / sqrt(mean(x²) + eps), et dx = (r / m) · (dy - y · mean(y · dy)).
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
    def _stable_rms_forward(x_ptr, y_ptr, scale_ptr, rstd_ptr, D, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0)
        scaled = x / scale
        rstd = 1.0 / tl.sqrt(tl.sum(scaled * scaled, axis=0) / D + (eps / scale) / scale)
        tl.store(y_ptr + row * D + cols, scaled * rstd, mask=mask)
        tl.store(scale_ptr + row, scale)
        tl.store(rstd_ptr + row, rstd)

    @triton.jit
    def _stable_rms_backward(x_ptr, dy_ptr, scale_ptr, rstd_ptr, dx_ptr, D, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + row)
        rstd = tl.load(rstd_ptr + row)
        y = (x / scale) * rstd
        correction = tl.sum(y * dy, axis=0) / D
        dx = (rstd / scale) * (dy - y * correction)
        tl.store(dx_ptr + row * D + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _launch(dim):
    block = triton.next_power_of_2(dim)
    return block, max(1, min(16, block // 256))


class _StableRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        dim = x.size(-1)
        flat = x.contiguous().view(-1, dim)
        rows = flat.size(0)
        out = torch.empty(flat.shape, device=x.device, dtype=torch.float32)
        scale = torch.empty(rows, device=x.device, dtype=torch.float32)
        rstd = torch.empty_like(scale)
        if rows:
            block, warps = _launch(dim)
            _stable_rms_forward[(rows,)](flat, out, scale, rstd, dim, eps, BLOCK=block, num_warps=warps)
        ctx.save_for_backward(flat, scale, rstd)
        ctx.shape = x.shape
        return out.view(x.shape)

    @staticmethod
    @once_differentiable  # Noyaux non différentiables : dérivée seconde refusée, pas fausse.
    def backward(ctx, grad):
        flat, scale, rstd = ctx.saved_tensors
        dim = flat.size(-1)
        dx = torch.empty_like(flat)
        if flat.size(0):
            block, warps = _launch(dim)
            _stable_rms_backward[(flat.size(0),)](flat, grad.contiguous().view(-1, dim), scale, rstd, dx, dim,
                                                  BLOCK=block, num_warps=warps)
        return dx.view(ctx.shape), None


def stable_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """x / sqrt(mean(x²) + eps) en FP32 [..., D], sans débordement pour toute entrée finie."""
    # Triton lance sur le GPU courant : celui des tenseurs (--device cuda:1) doit l'être. Autograd règle
    # déjà le GPU de ses fils pour la passe arrière.
    with torch.cuda.device(x.device):
        return _StableRMSNorm.apply(x, float(eps))
