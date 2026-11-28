"""Activation SwiGLU (avec le terme de Tchebychev des experts KAN) en un noyau Triton par passe.

``SwiGLU`` calcule silu(porte) · montée, plus, pour les experts KAN, la somme
Σ_k c_k T_k(tanh(porte)) des polynômes de Tchebychev : une dizaine de noyaux élémentaires
en passe avant (cinq par ordre pour KAN) et le double en arrière, avec leurs activations
conservées. Ici, un noyau lit directement la sortie [N, 2H] de la projection (porte puis
montée), et la passe arrière recalcule tout depuis cette entrée, en FP32 :

    act = silu(g) + Σ_k c_k T_k(z),  z = tanh(g),  sortie = act · u
    dg = d(act) · (σ(g)(1 + g(1 - σ(g))) + (1 - z²) Σ_k c_k T'_k(z)),  du = dsortie · act
"""

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def triton_ready(x: torch.Tensor) -> bool:
    return (triton is not None and x.is_cuda and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and torch.cuda.get_device_capability(x.device) >= (7, 0))


if triton is not None:

    @triton.jit
    def _swiglu_forward_kernel(gu_ptr, coeff_ptr, out_ptr, N, H,
                               DEGREE: tl.constexpr, BN: tl.constexpr, BH: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
        cols = tl.program_id(1) * BH + tl.arange(0, BH)
        mask = (rows < N)[:, None] & (cols < H)[None, :]
        gate = tl.load(gu_ptr + rows[:, None] * 2 * H + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gu_ptr + rows[:, None] * 2 * H + H + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        activation = gate / (1.0 + tl.exp(-gate))
        if DEGREE >= 2:
            z = 2.0 / (1.0 + tl.exp(-2.0 * gate)) - 1.0
            previous = tl.full((BN, BH), 1.0, tl.float32)
            current = z
            for order in tl.static_range(DEGREE - 1):
                previous, current = current, 2.0 * z * current - previous
                coefficient = tl.load(coeff_ptr + order * H + cols, mask=cols < H, other=0.0).to(tl.float32)
                activation += current * coefficient[None, :]
        tl.store(out_ptr + rows[:, None] * H + cols[None, :], (activation * up).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_backward_kernel(gu_ptr, coeff_ptr, dout_ptr, dgu_ptr, dcoeff_ptr, N, H,
                                DEGREE: tl.constexpr, BN: tl.constexpr, BH: tl.constexpr):
        block_row = tl.program_id(0)
        rows = block_row.to(tl.int64) * BN + tl.arange(0, BN)
        cols = tl.program_id(1) * BH + tl.arange(0, BH)
        cmask = cols < H
        mask = (rows < N)[:, None] & cmask[None, :]
        gate = tl.load(gu_ptr + rows[:, None] * 2 * H + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gu_ptr + rows[:, None] * 2 * H + H + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        d_out = tl.load(dout_ptr + rows[:, None] * H + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        activation = gate * sig
        d_activation = d_out * up
        d_gate = d_activation * sig * (1.0 + gate * (1.0 - sig))
        if DEGREE >= 2:
            z = 2.0 / (1.0 + tl.exp(-2.0 * gate)) - 1.0
            # T_k et leurs dérivées T'_k : T'_{k+1} = 2 T_k + 2 z T'_k - T'_{k-1}.
            previous = tl.full((BN, BH), 1.0, tl.float32)
            current = z
            d_previous = tl.zeros((BN, BH), dtype=tl.float32)
            d_current = tl.full((BN, BH), 1.0, tl.float32)
            slope = tl.zeros((BN, BH), dtype=tl.float32)
            for order in tl.static_range(DEGREE - 1):
                previous, current, d_previous, d_current = (
                    current, 2.0 * z * current - previous, d_current, 2.0 * current + 2.0 * z * d_current - d_previous)
                coefficient = tl.load(coeff_ptr + order * H + cols, mask=cmask, other=0.0).to(tl.float32)
                activation += current * coefficient[None, :]
                slope += d_current * coefficient[None, :]
                # Somme partielle sur les lignes de ce bloc ; les blocs sont additionnés ensuite.
                partial = tl.sum(tl.where(mask, d_activation * current, 0.0), axis=0)
                tl.store(dcoeff_ptr + (block_row * (DEGREE - 1) + order) * H + cols, partial, mask=cmask)
            d_gate += d_activation * slope * (1.0 - z * z)
        element = dgu_ptr.dtype.element_ty
        tl.store(dgu_ptr + rows[:, None] * 2 * H + cols[None, :], d_gate.to(element), mask=mask)
        tl.store(dgu_ptr + rows[:, None] * 2 * H + H + cols[None, :], (d_out * activation).to(element), mask=mask)


_BN, _BH = 16, 128


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up, coefficients, degree):
        hidden = gate_up.size(-1) // 2
        flat = gate_up.reshape(-1, 2 * hidden)
        rows = flat.size(0)
        out = flat.new_empty(rows, hidden)
        grid = (triton.cdiv(rows, _BN), triton.cdiv(hidden, _BH))
        if rows:
            _swiglu_forward_kernel[grid](flat, coefficients if degree else flat, out, rows, hidden,
                                         DEGREE=degree, BN=_BN, BH=_BH, num_warps=4)
        ctx.save_for_backward(flat, coefficients if degree else None)
        ctx.degree, ctx.shape = degree, gate_up.shape
        return out.view(*gate_up.shape[:-1], hidden)

    @staticmethod
    @once_differentiable  # Noyaux non différentiables : dérivée seconde refusée, pas fausse.
    def backward(ctx, grad):
        flat, coefficients = ctx.saved_tensors
        rows, hidden = flat.size(0), flat.size(1) // 2
        d_flat = torch.empty_like(flat)
        blocks = triton.cdiv(rows, _BN)
        d_coeff = None
        partial = flat.new_empty(blocks, max(ctx.degree - 1, 1), hidden, dtype=torch.float32) if ctx.degree else flat
        if rows:
            _swiglu_backward_kernel[(blocks, triton.cdiv(hidden, _BH))](
                flat, coefficients if ctx.degree else flat, grad.contiguous().view(rows, hidden), d_flat, partial,
                rows, hidden, DEGREE=ctx.degree, BN=_BN, BH=_BH, num_warps=4)
        if ctx.degree and ctx.needs_input_grad[1]:
            d_coeff = (partial.sum(0) if rows else torch.zeros_like(coefficients, dtype=torch.float32)).to(coefficients.dtype)
        return d_flat.view(ctx.shape), d_coeff, None


def swiglu(gate_up: torch.Tensor, coefficients: torch.Tensor | None = None, degree: int = 0) -> torch.Tensor:
    """silu(g) (+ Σ c_k T_k(tanh g)) · u pour ``gate_up`` = [..., 2H] (porte puis montée), sur CUDA."""
    # Triton lance sur le GPU courant : celui des tenseurs doit l'être.
    with torch.cuda.device(gate_up.device):
        return _SwiGLU.apply(gate_up.contiguous(), None if not degree else coefficients.contiguous(), degree)
