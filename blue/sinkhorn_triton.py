"""Projection de Sinkhorn-Knopp en un seul noyau Triton (CUDA, sans gradient).

En domaine logarithmique, chaque itération soustrait le logsumexp des lignes puis celui
des colonnes : vingt itérations font 80 petits noyaux PyTorch par appel, sur des matrices
de quelques flux. En inférence (décodage), ces lancements dominent ; ici, chaque programme
garde un bloc de matrices en registres pendant toutes les itérations.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def triton_ready(x: torch.Tensor) -> bool:
    return (triton is not None and x.is_cuda and not (torch.is_grad_enabled() and x.requires_grad)
            and torch.cuda.get_device_capability(x.device) >= (7, 0))


if triton is not None:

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
            peak = tl.max(values, axis=2)
            peak = tl.where(peak == -float("inf"), 0.0, peak)
            total = tl.sum(tl.exp(values - peak[:, :, None]), axis=2)
            values = tl.where(valid, values - (peak + tl.log(total))[:, :, None], -float("inf"))
            peak = tl.max(values, axis=1)
            peak = tl.where(peak == -float("inf"), 0.0, peak)
            total = tl.sum(tl.exp(values - peak[:, None, :]), axis=1)
            values = tl.where(valid, values - (peak + tl.log(total))[:, None, :], -float("inf"))
        tl.store(out_ptr + offsets, tl.exp(values), mask=valid)


def sinkhorn_forward(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    """Matrices doublement stochastiques [..., N, N] en FP32, sans graphe autograd."""
    n = logits.size(-1)
    flat = logits.float().contiguous().view(-1, n, n)
    out = torch.empty_like(flat)
    count = flat.size(0)
    if count:
        width = triton.next_power_of_2(n)
        block = max(1, min(64, 1024 // (width * width)))
        _sinkhorn_kernel[(triton.cdiv(count, block),)](flat, out, count, n, iterations,
                                                        BLOCK=block, BN=width, num_warps=4)
    return out.view(logits.shape)
