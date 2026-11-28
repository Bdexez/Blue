"""Projection de Sinkhorn-Knopp en noyaux Triton (CUDA), passes avant et arrière.

En domaine logarithmique, chaque itération soustrait le logsumexp des lignes puis celui
des colonnes : vingt itérations font 80 petits noyaux PyTorch par appel, sur des matrices
de quelques flux, et autograd conserve une quarantaine de tenseurs intermédiaires pour la
passe arrière. Ici, chaque programme garde un bloc de matrices en registres pendant toutes
les itérations ; la passe arrière ne conserve que les logits d'entrée et refait, pour chaque
demi-itération parcourue à rebours, les itérations qui la précèdent (quelques centaines
d'opérations par matrice 4×4, négligeables devant la mémoire économisée).

Dérivée d'une demi-itération y = x - logsumexp(x) : dx = dy - exp(y) · somme(dy).
"""

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def triton_ready(x: torch.Tensor) -> bool:
    return triton is not None and x.is_cuda and torch.cuda.get_device_capability(x.device) >= (7, 0)


if triton is not None:

    @triton.jit
    def _normalize_rows(values, valid):
        peak = tl.max(values, axis=2)
        peak = tl.where(peak == -float("inf"), 0.0, peak)
        total = tl.sum(tl.exp(values - peak[:, :, None]), axis=2)
        return tl.where(valid, values - (peak + tl.log(total))[:, :, None], -float("inf"))

    @triton.jit
    def _normalize_cols(values, valid):
        peak = tl.max(values, axis=1)
        peak = tl.where(peak == -float("inf"), 0.0, peak)
        total = tl.sum(tl.exp(values - peak[:, None, :]), axis=1)
        return tl.where(valid, values - (peak + tl.log(total))[:, None, :], -float("inf"))

    @triton.jit
    def _sinkhorn_backward_kernel(x_ptr, out_ptr, grad_ptr, dx_ptr, count, N, iterations,
                                  BLOCK: tl.constexpr, BN: tl.constexpr):
        first = tl.program_id(0).to(tl.int64) * BLOCK
        matrices = first + tl.arange(0, BLOCK)
        rows = tl.arange(0, BN)
        cols = tl.arange(0, BN)
        valid = ((matrices < count)[:, None, None] & (rows < N)[None, :, None] & (cols < N)[None, None, :])
        offsets = matrices[:, None, None] * N * N + rows[None, :, None] * N + cols[None, None, :]
        logits = tl.load(x_ptr + offsets, mask=valid, other=-float("inf"))
        # Sortie exp(y) : dy = dP * P.
        grad = tl.load(grad_ptr + offsets, mask=valid, other=0.0) * tl.load(out_ptr + offsets, mask=valid, other=0.0)
        for index in range(iterations):
            step = iterations - 1 - index
            # Itérations précédentes refaites depuis les logits, puis la normalisation des lignes du pas.
            values = logits
            for _ in range(step):
                values = _normalize_cols(_normalize_rows(values, valid), valid)
            after_rows = _normalize_rows(values, valid)
            # Demi-itération des colonnes : y = x - logsumexp sur les lignes (axe 1).
            after_cols = _normalize_cols(after_rows, valid)
            grad = tl.where(valid, grad - tl.exp(after_cols) * tl.sum(grad, axis=1)[:, None, :], 0.0)
            # Demi-itération des lignes : logsumexp sur les colonnes (axe 2).
            grad = tl.where(valid, grad - tl.exp(after_rows) * tl.sum(grad, axis=2)[:, :, None], 0.0)
        tl.store(dx_ptr + offsets, grad, mask=valid)

    @triton.jit
    def _sinkhorn_kernel(x_ptr, out_ptr, count, N, iterations,
                         BLOCK: tl.constexpr, BN: tl.constexpr):
        first = tl.program_id(0).to(tl.int64) * BLOCK
        matrices = first + tl.arange(0, BLOCK)
        rows = tl.arange(0, BN)
        cols = tl.arange(0, BN)
        valid = ((matrices < count)[:, None, None] & (rows < N)[None, :, None] & (cols < N)[None, None, :])
        offsets = matrices[:, None, None] * N * N + rows[None, :, None] * N + cols[None, None, :]
        values = tl.load(x_ptr + offsets, mask=valid, other=-float("inf"))
        for _ in range(iterations):
            values = _normalize_cols(_normalize_rows(values, valid), valid)
        tl.store(out_ptr + offsets, tl.exp(values), mask=valid)


def _launch(n, count):
    width = triton.next_power_of_2(n)
    block = max(1, min(64, 1024 // (width * width)))
    return (triton.cdiv(count, block),), block, width


class _Sinkhorn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat, iterations):
        out = torch.empty_like(flat)
        count, n = flat.size(0), flat.size(-1)
        if count:
            grid, block, width = _launch(n, count)
            _sinkhorn_kernel[grid](flat, out, count, n, iterations, BLOCK=block, BN=width, num_warps=4)
        ctx.iterations = iterations
        ctx.save_for_backward(flat, out)
        return out

    @staticmethod
    @once_differentiable  # Noyaux non différentiables : dérivée seconde refusée, pas fausse.
    def backward(ctx, grad):
        flat, out = ctx.saved_tensors
        dx = torch.empty_like(flat)
        count, n = flat.size(0), flat.size(-1)
        if count:
            grid, block, width = _launch(n, count)
            _sinkhorn_backward_kernel[grid](flat, out, grad.contiguous(), dx, count, n, ctx.iterations,
                                            BLOCK=block, BN=width, num_warps=4)
        return dx, None


def sinkhorn_forward(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    """Matrices doublement stochastiques [..., N, N] en FP32 (différentiables)."""
    n = logits.size(-1)
    flat = logits.float().contiguous().view(-1, n, n)
    # Triton lance sur le GPU courant : celui des tenseurs (--device cuda:1) doit l'être. Autograd règle
    # déjà le GPU de ses fils pour la passe arrière.
    with torch.cuda.device(flat.device):
        return _Sinkhorn.apply(flat, iterations).view(logits.shape)
