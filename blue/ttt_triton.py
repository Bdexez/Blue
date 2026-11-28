"""Récurrence TTT-Linear en noyaux Triton (CUDA), passes avant et arrière.

La boucle PyTorch de ``TTTLinear`` lance une soixantaine de petits noyaux par token
(avant et arrière) : sur GPU, le temps est dominé par ces lancements, pas par le calcul.
Ici, chaque couple (exemple, tête) est traité par un programme Triton qui garde l'état
empilé [K+1, K] en registres et parcourt toute la séquence en un seul lancement.

La passe arrière refait chaque pas depuis l'état précédent (états conservés par la passe
avant, comme le fait déjà autograd pour la boucle) et applique la dérivée exacte du
gradient interne de la normalisation. Les résultats ne diffèrent de la boucle que par
l'ordre des sommes en FP32.
"""

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:  # PyTorch sans Triton (CPU, certaines plateformes) : boucle de référence.
    triton = None


def triton_ready(x: torch.Tensor) -> bool:
    # Triton ne génère pas de code pour les GPU antérieurs à Volta (capacité 7.0).
    return triton is not None and x.is_cuda and torch.cuda.get_device_capability(x.device) >= (7, 0)


if triton is not None:

    @triton.jit
    def _ttt_forward_kernel(k_ptr, q_ptr, off_ptr, eta_ptr, alpha_ptr, mask_ptr, gsq_ptr, init_ptr, anchor_ptr,
                            out_ptr, states_ptr, final_ptr, T, H, K, eps,
                            HAS_ALPHA: tl.constexpr, HAS_MASK: tl.constexpr, SAVE: tl.constexpr,
                            BR: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        h = pid % H
        rows = tl.arange(0, BR)
        cols = tl.arange(0, BK)
        rmask = rows < K + 1
        cmask = cols < K
        pmask = rmask[:, None] & cmask[None, :]
        size = (K + 1) * K
        poff = rows[:, None] * K + cols[None, :]
        state = tl.load(init_ptr + pid * size + poff, mask=pmask, other=0.0)
        anchor = state
        if HAS_ALPHA:
            anchor = tl.load(anchor_ptr + pid * size + poff, mask=pmask, other=0.0)
        gsq = tl.load(gsq_ptr + h * K + cols, mask=cmask, other=0.0)
        for t in range(T):
            step = pid * T + t
            kv = tl.load(k_ptr + step * (K + 1) + rows, mask=rmask, other=0.0)
            qv = tl.load(q_ptr + step * (K + 1) + rows, mask=rmask, other=0.0)
            offset = tl.load(off_ptr + step * K + cols, mask=cmask, other=0.0)
            eta = tl.load(eta_ptr + step)
            # Passe avant interne, puis gradient de 0.5 * ||LN(z) - cible||^2 par rapport à z.
            z = tl.sum(kv[:, None] * state, axis=0)
            mean = tl.sum(z, axis=0) / K
            centered = tl.where(cmask, z - mean, 0.0)
            inv = 1.0 / tl.sqrt(tl.sum(centered * centered, axis=0) / K + eps)
            z_hat = centered * inv
            grad = tl.where(cmask, offset + gsq * z_hat, 0.0)
            m1 = tl.sum(grad, axis=0) / K
            m2 = tl.sum(grad * z_hat, axis=0) / K
            update = eta * (inv * tl.where(cmask, grad - m1 - z_hat * m2, 0.0))
            base = state
            if HAS_ALPHA:
                alpha = tl.load(alpha_ptr + step)
                base = alpha * state + (1.0 - alpha) * anchor
            updated = base - kv[:, None] * update[None, :]
            if HAS_MASK:
                state = tl.where(tl.load(mask_ptr + step) != 0, updated, state)
            else:
                state = updated
            tl.store(out_ptr + step * K + cols, tl.sum(qv[:, None] * state, axis=0), mask=cmask)
            if SAVE:
                tl.store(states_ptr + step * size + poff, state, mask=pmask)
        tl.store(final_ptr + pid * size + poff, state, mask=pmask)

    @triton.jit
    def _ttt_backward_kernel(k_ptr, q_ptr, off_ptr, eta_ptr, alpha_ptr, mask_ptr, gsq_ptr, init_ptr, anchor_ptr,
                             states_ptr, dout_ptr, dfinal_ptr,
                             dk_ptr, dq_ptr, doff_ptr, deta_ptr, dalpha_ptr, dgsq_ptr, dinit_ptr, danchor_ptr,
                             T, H, K, eps,
                             HAS_ALPHA: tl.constexpr, HAS_MASK: tl.constexpr,
                             BR: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        h = pid % H
        rows = tl.arange(0, BR)
        cols = tl.arange(0, BK)
        rmask = rows < K + 1
        cmask = cols < K
        pmask = rmask[:, None] & cmask[None, :]
        size = (K + 1) * K
        poff = rows[:, None] * K + cols[None, :]
        init = tl.load(init_ptr + pid * size + poff, mask=pmask, other=0.0)
        anchor = init
        if HAS_ALPHA:
            anchor = tl.load(anchor_ptr + pid * size + poff, mask=pmask, other=0.0)
        gsq = tl.load(gsq_ptr + h * K + cols, mask=cmask, other=0.0)
        d_state = tl.load(dfinal_ptr + pid * size + poff, mask=pmask, other=0.0)
        d_anchor = tl.zeros((BR, BK), dtype=tl.float32)
        d_gsq = tl.zeros((BK,), dtype=tl.float32)
        for index in range(T):
            t = T - 1 - index
            step = pid * T + t
            kv = tl.load(k_ptr + step * (K + 1) + rows, mask=rmask, other=0.0)
            qv = tl.load(q_ptr + step * (K + 1) + rows, mask=rmask, other=0.0)
            offset = tl.load(off_ptr + step * K + cols, mask=cmask, other=0.0)
            eta = tl.load(eta_ptr + step)
            current = tl.load(states_ptr + step * size + poff, mask=pmask, other=0.0)
            if t > 0:
                previous = tl.load(states_ptr + (step - 1) * size + poff, mask=pmask, other=0.0)
            else:
                previous = init
            # Sortie o_t = q_t^T P_t.
            d_out = tl.load(dout_ptr + step * K + cols, mask=cmask, other=0.0)
            tl.store(dq_ptr + step * (K + 1) + rows, tl.sum(current * d_out[None, :], axis=1), mask=rmask)
            d_state += qv[:, None] * d_out[None, :]
            # Pas t refait depuis P_{t-1}.
            z = tl.sum(kv[:, None] * previous, axis=0)
            mean = tl.sum(z, axis=0) / K
            centered = tl.where(cmask, z - mean, 0.0)
            inv = 1.0 / tl.sqrt(tl.sum(centered * centered, axis=0) / K + eps)
            z_hat = centered * inv
            grad = tl.where(cmask, offset + gsq * z_hat, 0.0)
            m1 = tl.sum(grad, axis=0) / K
            m2 = tl.sum(grad * z_hat, axis=0) / K
            projected = tl.where(cmask, grad - m1 - z_hat * m2, 0.0)
            update = eta * inv * projected
            # P' = base - k u^T.
            d_update = -tl.sum(kv[:, None] * d_state, axis=0)
            d_k = -tl.sum(d_state * update[None, :], axis=1)
            d_previous = d_state
            d_alpha = 0.0
            if HAS_ALPHA:
                alpha = tl.load(alpha_ptr + step)
                d_alpha = tl.sum(tl.sum((previous - anchor) * d_state, axis=1), axis=0)
                d_previous = alpha * d_state
            d_eta = tl.sum(d_update * inv * projected, axis=0)
            # u = eta * inv * (g - mean(g) - z_hat * mean(g z_hat)), g = offset + gamma^2 z_hat.
            d_y = eta * d_update
            d_inv = tl.sum(d_y * projected, axis=0)
            d_proj = tl.where(cmask, inv * d_y, 0.0)
            sum_proj = tl.sum(d_proj, axis=0)
            sum_proj_hat = tl.sum(d_proj * z_hat, axis=0)
            d_grad = tl.where(cmask, d_proj - sum_proj / K - z_hat * sum_proj_hat / K, 0.0)
            d_hat = -d_proj * m2 - grad * sum_proj_hat / K + d_grad * gsq
            d_inv += tl.sum(d_hat * centered, axis=0)
            d_var = -0.5 * d_inv * inv * inv * inv
            d_centered = d_hat * inv + d_var * 2.0 * centered / K
            d_z = tl.where(cmask, d_centered - tl.sum(d_centered, axis=0) / K, 0.0)
            d_k += tl.sum(previous * d_z[None, :], axis=1)
            d_previous += kv[:, None] * d_z[None, :]
            if HAS_MASK:
                # Pas masqué : l'état est conservé et la mise à jour n'a aucun effet.
                active = tl.load(mask_ptr + step) != 0
                d_k = tl.where(active, d_k, 0.0)
                d_grad = tl.where(active, d_grad, 0.0)
                d_eta = tl.where(active, d_eta, 0.0)
                d_alpha = tl.where(active, d_alpha, 0.0)
                if HAS_ALPHA:
                    d_anchor += tl.where(active, (1.0 - alpha) * d_state, 0.0)
                d_state = tl.where(active, d_previous, d_state)
            else:
                if HAS_ALPHA:
                    d_anchor += (1.0 - alpha) * d_state
                d_state = d_previous
            d_gsq += d_grad * z_hat
            tl.store(dk_ptr + step * (K + 1) + rows, d_k, mask=rmask)
            tl.store(doff_ptr + step * K + cols, d_grad, mask=cmask)
            tl.store(deta_ptr + step, d_eta)
            if HAS_ALPHA:
                tl.store(dalpha_ptr + step, d_alpha)
        tl.store(dinit_ptr + pid * size + poff, d_state, mask=pmask)
        if HAS_ALPHA:
            tl.store(danchor_ptr + pid * size + poff, d_anchor, mask=pmask)
        tl.store(dgsq_ptr + pid * K + cols, d_gsq, mask=cmask)


def _launch_sizes(state_dim):
    rows = triton.next_power_of_2(state_dim + 1)
    cols = triton.next_power_of_2(state_dim)
    # Mesuré (T=1024) : 1 warp pour K=16 ; pour K=32 (titan), 2 warps (14.0 ms) battent 4 (16.1) et 8 (18.1).
    return rows, cols, 1 if rows * cols <= 1024 else 2


class _TTTRecurrence(torch.autograd.Function):
    """Sorties brutes q_t^T P_t [BH, T, K] et état final [BH, K+1, K]."""

    @staticmethod
    def forward(ctx, k_ext, q_ext, offset, eta, alpha, mask, gamma_sq, init, anchor, heads, eps):
        bh, t, state_dim = offset.shape
        rows, cols, warps = _launch_sizes(state_dim)
        save = any(ctx.needs_input_grad)  # États conservés seulement pour une passe arrière.
        out = offset.new_empty(bh, t, state_dim)
        final = init.new_empty(init.shape)
        states = offset.new_empty(bh, t, state_dim + 1, state_dim) if save else out
        has_alpha, has_mask = alpha is not None, mask is not None
        _ttt_forward_kernel[(bh,)](
            k_ext, q_ext, offset, eta, alpha if has_alpha else eta, mask if has_mask else eta, gamma_sq, init,
            anchor if has_alpha else init, out, states, final, t, heads, state_dim, eps,
            HAS_ALPHA=has_alpha, HAS_MASK=has_mask, SAVE=save, BR=rows, BK=cols, num_warps=warps)
        ctx.heads, ctx.eps = heads, eps
        ctx.has_alpha, ctx.has_mask = has_alpha, has_mask
        if save:
            ctx.save_for_backward(k_ext, q_ext, offset, eta, alpha, mask, gamma_sq, init, anchor, states)
        return out, final

    @staticmethod
    @once_differentiable  # Noyaux non différentiables : dérivée seconde refusée, pas fausse.
    def backward(ctx, d_out, d_final):
        k_ext, q_ext, offset, eta, alpha, mask, gamma_sq, init, anchor, states = ctx.saved_tensors
        bh, t, state_dim = offset.shape
        rows, cols, warps = _launch_sizes(state_dim)
        d_out = torch.zeros_like(offset) if d_out is None else d_out.contiguous()
        d_final = torch.zeros_like(init) if d_final is None else d_final.contiguous()
        d_k, d_q = torch.empty_like(k_ext), torch.empty_like(q_ext)
        d_offset, d_eta = torch.empty_like(offset), torch.empty_like(eta)
        d_alpha = torch.empty_like(alpha) if ctx.has_alpha else None
        d_init = torch.empty_like(init)
        d_anchor = torch.empty_like(init) if ctx.has_alpha else None
        d_gamma_sq = offset.new_empty(bh, state_dim)
        _ttt_backward_kernel[(bh,)](
            k_ext, q_ext, offset, eta, alpha if ctx.has_alpha else eta, mask if ctx.has_mask else eta, gamma_sq,
            init, anchor if ctx.has_alpha else init, states, d_out, d_final,
            d_k, d_q, d_offset, d_eta, d_alpha if ctx.has_alpha else d_eta, d_gamma_sq, d_init,
            d_anchor if ctx.has_alpha else d_init, t, ctx.heads, state_dim, ctx.eps,
            HAS_ALPHA=ctx.has_alpha, HAS_MASK=ctx.has_mask, BR=rows, BK=cols, num_warps=warps)
        d_gamma_sq = d_gamma_sq.view(-1, ctx.heads, state_dim).sum(0)
        return d_k, d_q, d_offset, d_eta, d_alpha, None, d_gamma_sq, d_init, d_anchor, None, None


def ttt_recurrence(k_ext, q_ext, offset, eta, alpha, mask, gamma_sq, init, anchor, *, heads, eps=1e-5):
    """Récurrence TTT-Linear complète sur CUDA.

    Entrées par couple (exemple, tête) et par pas, contiguës : ``k_ext`` et ``q_ext`` [BH, T, K+1],
    ``offset`` [BH, T, K], ``eta`` et ``alpha`` (ou None) [BH, T], ``mask`` (ou None) [BH, T] en uint8,
    ``gamma_sq`` [H, K], ``init`` et ``anchor`` (ou None) [BH, K+1, K], tous en FP32.
    """
    # Triton lance sur le GPU courant : celui des tenseurs (--device cuda:1) doit l'être. Autograd règle
    # déjà le GPU de ses fils pour la passe arrière.
    with torch.cuda.device(k_ext.device):
        return _TTTRecurrence.apply(
            k_ext.contiguous(), q_ext.contiguous(), offset.contiguous(), eta.contiguous(),
            None if alpha is None else alpha.contiguous(), None if mask is None else mask.contiguous(),
            gamma_sq.contiguous(), init.contiguous(), None if anchor is None else anchor.contiguous(), heads, eps)
