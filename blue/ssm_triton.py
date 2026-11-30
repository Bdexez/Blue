"""Récurrence Gated DeltaNet en noyaux Triton (CUDA), passes avant et arrière.

L'algorithme par blocs WY de ``GatedDeltaNet`` lance une soixantaine de noyaux par appel
(et une boucle de blocs) : sur de courtes séquences, ces lancements dominent. Ici, chaque
couple (exemple, tête) parcourt la séquence dans un programme qui garde l'état [K, V] en
registres :

    D = alpha_t · S ;  delta = beta_t · (v_t - Dᵀ k_t) ;  S_t = D + k_t deltaᵀ ;  o_t = S_tᵀ q_t

(positions masquées : état inchangé, sortie nulle). La passe avant conserve l'état tous les
CHUNK pas ; la passe arrière refait chaque tranche depuis son point de reprise, range ses
états dans un espace de travail, puis la parcourt à rebours.

Les colonnes de S évoluent indépendamment (delta, sortie et gradient de l'état sont calculés
colonne par colonne) : quand il y a peu de couples (exemple, tête) pour occuper le GPU, chaque
programme ne traite qu'un bloc de colonnes. Seuls dq, dk, dalpha et dbeta somment sur toutes
les colonnes : chaque bloc écrit sa part, additionnée ensuite (ordre fixe, déterministe).
"""

import torch
from torch.autograd.function import once_differentiable

from .triton_support import triton_device

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

CHUNK = 64


def triton_ready(x: torch.Tensor) -> bool:
    return triton_device(x)


if triton is not None:

    @triton.jit
    def _delta_forward_kernel(q_ptr, k_ptr, v_ptr, alpha_ptr, beta_ptr, mask_ptr, s0_ptr,
                              out_ptr, checkpoint_ptr, final_ptr, T, K, V, N_CHUNKS,
                              HAS_MASK: tl.constexpr, SAVE: tl.constexpr, CHUNK_SIZE: tl.constexpr,
                              BK: tl.constexpr, BV: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        rows = tl.arange(0, BK)
        cols = tl.program_id(1) * BV + tl.arange(0, BV)
        rmask = rows < K
        cmask = cols < V
        block = rmask[:, None] & cmask[None, :]
        offsets = rows[:, None] * V + cols[None, :]
        state = tl.load(s0_ptr + pid * K * V + offsets, mask=block, other=0.0)
        for t in range(T):
            step = pid * T + t
            if SAVE:
                if t % CHUNK_SIZE == 0:
                    tl.store(checkpoint_ptr + (pid * N_CHUNKS + t // CHUNK_SIZE) * K * V + offsets, state, mask=block)
            key = tl.load(k_ptr + step * K + rows, mask=rmask, other=0.0)
            query = tl.load(q_ptr + step * K + rows, mask=rmask, other=0.0)
            value = tl.load(v_ptr + step * V + cols, mask=cmask, other=0.0)
            decayed = tl.load(alpha_ptr + step) * state
            delta = tl.load(beta_ptr + step) * (value - tl.sum(decayed * key[:, None], axis=0))
            updated = decayed + key[:, None] * delta[None, :]
            output = tl.sum(updated * query[:, None], axis=0)
            if HAS_MASK:
                keep = tl.load(mask_ptr + step) != 0
                state = tl.where(keep, updated, state)
                output = tl.where(keep, output, 0.0)
            else:
                state = updated
            tl.store(out_ptr + step * V + cols, output, mask=cmask)
        tl.store(final_ptr + pid * K * V + offsets, state, mask=block)

    @triton.jit
    def _delta_backward_kernel(q_ptr, k_ptr, v_ptr, alpha_ptr, beta_ptr, mask_ptr, checkpoint_ptr, work_ptr,
                               dout_ptr, dfinal_ptr, dq_ptr, dk_ptr, dv_ptr, dalpha_ptr, dbeta_ptr, ds0_ptr,
                               T, K, V, N_CHUNKS, BH,
                               HAS_MASK: tl.constexpr, CHUNK_SIZE: tl.constexpr,
                               BK: tl.constexpr, BV: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        part = tl.program_id(1).to(tl.int64)
        rows = tl.arange(0, BK)
        cols = part * BV + tl.arange(0, BV)
        rmask = rows < K
        cmask = cols < V
        block = rmask[:, None] & cmask[None, :]
        offsets = rows[:, None] * V + cols[None, :]
        work = work_ptr + pid * (CHUNK_SIZE + 1) * K * V
        d_state = tl.load(dfinal_ptr + pid * K * V + offsets, mask=block, other=0.0)
        for index in range(N_CHUNKS):
            chunk = N_CHUNKS - 1 - index
            start = chunk * CHUNK_SIZE
            length = tl.minimum(CHUNK_SIZE, T - start)
            # Tranche refaite depuis son point de reprise ; work[i] = état avant le pas start + i.
            state = tl.load(checkpoint_ptr + (pid * N_CHUNKS + chunk) * K * V + offsets, mask=block, other=0.0)
            tl.store(work + offsets, state, mask=block)
            for i in range(length):
                step = pid * T + start + i
                key = tl.load(k_ptr + step * K + rows, mask=rmask, other=0.0)
                value = tl.load(v_ptr + step * V + cols, mask=cmask, other=0.0)
                decayed = tl.load(alpha_ptr + step) * state
                delta = tl.load(beta_ptr + step) * (value - tl.sum(decayed * key[:, None], axis=0))
                updated = decayed + key[:, None] * delta[None, :]
                if HAS_MASK:
                    state = tl.where(tl.load(mask_ptr + step) != 0, updated, state)
                else:
                    state = updated
                tl.store(work + (i + 1) * K * V + offsets, state, mask=block)
            tl.debug_barrier()
            for j in range(length):
                i = length - 1 - j
                step = pid * T + start + i
                previous = tl.load(work + i * K * V + offsets, mask=block, other=0.0)
                current = tl.load(work + (i + 1) * K * V + offsets, mask=block, other=0.0)
                key = tl.load(k_ptr + step * K + rows, mask=rmask, other=0.0)
                query = tl.load(q_ptr + step * K + rows, mask=rmask, other=0.0)
                value = tl.load(v_ptr + step * V + cols, mask=cmask, other=0.0)
                alpha = tl.load(alpha_ptr + step)
                beta = tl.load(beta_ptr + step)
                d_out = tl.load(dout_ptr + step * V + cols, mask=cmask, other=0.0)
                if HAS_MASK:
                    active = tl.load(mask_ptr + step) != 0
                else:
                    active = i >= 0  # Toujours vrai, sous forme de tenseur.
                d_out = tl.where(active, d_out, 0.0)
                # o = S_tᵀ q.
                # dq, dk, dalpha, dbeta : part de ce bloc de colonnes (bloc ``part`` des tampons partiels).
                tl.store(dq_ptr + (part * BH * T) * K + step * K + rows, tl.sum(current * d_out[None, :], axis=1),
                         mask=rmask)
                d_state += query[:, None] * d_out[None, :]
                # S_t = D + k deltaᵀ, delta = beta (v - Dᵀ k), D = alpha S_{t-1}.
                decayed = alpha * previous
                predicted = tl.sum(decayed * key[:, None], axis=0)
                delta = beta * (value - predicted)
                d_delta = tl.sum(d_state * key[:, None], axis=0)
                d_key = tl.sum(d_state * delta[None, :], axis=1)
                d_value = beta * d_delta
                d_predicted = -d_value
                d_beta = tl.sum(d_delta * (value - predicted), axis=0)
                d_decayed = d_state + key[:, None] * d_predicted[None, :]
                d_key += tl.sum(decayed * d_predicted[None, :], axis=1)
                d_alpha = tl.sum(tl.sum(previous * d_decayed, axis=1), axis=0)
                tl.store(dk_ptr + (part * BH * T) * K + step * K + rows, tl.where(active, d_key, 0.0), mask=rmask)
                tl.store(dv_ptr + step * V + cols, tl.where(active, d_value, 0.0), mask=cmask)
                tl.store(dalpha_ptr + part * BH * T + step, tl.where(active, d_alpha, 0.0))
                tl.store(dbeta_ptr + part * BH * T + step, tl.where(active, d_beta, 0.0))
                d_state = tl.where(active, alpha * d_decayed, d_state)
            tl.debug_barrier()
        tl.store(ds0_ptr + pid * K * V + offsets, d_state, mask=block)


def _launch(bh, k_dim, v_dim, device):
    """Taille des blocs (lignes, colonnes), nombre de blocs de colonnes et de warps."""
    rows, cols = triton.next_power_of_2(k_dim), triton.next_power_of_2(v_dim)
    # Couper les colonnes en blocs (8 au moins) tant que les programmes n'occupent pas deux fois les
    # multiprocesseurs. Mesuré, état 32 × 64, 12 têtes, avant + arrière : 38.5 -> 31.4 ms (8 192 pas).
    target = 2 * torch.cuda.get_device_properties(device).multi_processor_count
    while cols > 8 and bh * triton.cdiv(v_dim, cols) < target:
        cols //= 2
    # Mesuré : 1 warp pour un état 16 × 32 ; 2 warps pour 32 × 64 (4 096 pas : 19.6 ms contre 21.1 avec 4).
    return rows, cols, triton.cdiv(v_dim, cols), 1 if rows * cols <= 512 else 2


class _DeltaRecurrence(torch.autograd.Function):
    """Sorties [BH, T, V] et état final [BH, K, V]."""

    @staticmethod
    def forward(ctx, q, k, v, alpha, beta, mask, s0):
        bh, steps, k_dim = k.shape
        v_dim = v.size(-1)
        rows, cols, parts, warps = _launch(bh, k_dim, v_dim, v.device)
        chunks = triton.cdiv(steps, CHUNK)
        save = any(ctx.needs_input_grad)
        out = v.new_empty(bh, steps, v_dim)
        final = s0.new_empty(s0.shape)
        checkpoints = s0.new_empty(bh, chunks, k_dim, v_dim) if save else final
        _delta_forward_kernel[(bh, parts)](q, k, v, alpha, beta, mask if mask is not None else alpha, s0, out, checkpoints,
                                     final, steps, k_dim, v_dim, chunks, HAS_MASK=mask is not None, SAVE=save,
                                     CHUNK_SIZE=CHUNK, BK=rows, BV=cols, num_warps=warps)
        if save:
            ctx.save_for_backward(q, k, v, alpha, beta, mask, checkpoints)
        ctx.has_mask = mask is not None
        return out, final

    @staticmethod
    @once_differentiable  # Noyaux non différentiables : dérivée seconde refusée, pas fausse.
    def backward(ctx, d_out, d_final):
        q, k, v, alpha, beta, mask, checkpoints = ctx.saved_tensors
        bh, steps, k_dim = k.shape
        v_dim = v.size(-1)
        rows, cols, parts, warps = _launch(bh, k_dim, v_dim, v.device)
        d_out = torch.zeros_like(v) if d_out is None else d_out.contiguous()
        d_final = checkpoints.new_zeros(bh, k_dim, v_dim) if d_final is None else d_final.contiguous()
        work = checkpoints.new_empty(bh, CHUNK + 1, k_dim, v_dim)
        # Une part de dq, dk, dalpha, dbeta par bloc de colonnes, additionnées ensuite.
        d_q, d_k = q.new_empty(parts, *q.shape), k.new_empty(parts, *k.shape)
        d_alpha, d_beta = alpha.new_empty(parts, *alpha.shape), beta.new_empty(parts, *beta.shape)
        d_v = torch.empty_like(v)
        d_s0 = torch.empty_like(d_final)
        _delta_backward_kernel[(bh, parts)](q, k, v, alpha, beta, mask if ctx.has_mask else alpha, checkpoints, work,
                                            d_out, d_final, d_q, d_k, d_v, d_alpha, d_beta, d_s0,
                                            steps, k_dim, v_dim, checkpoints.size(1), bh, HAS_MASK=ctx.has_mask,
                                            CHUNK_SIZE=CHUNK, BK=rows, BV=cols, num_warps=warps)
        if parts == 1:
            return d_q[0], d_k[0], d_v, d_alpha[0], d_beta[0], None, d_s0
        return d_q.sum(0), d_k.sum(0), d_v, d_alpha.sum(0), d_beta.sum(0), None, d_s0


def delta_recurrence(q, k, v, alpha, beta, mask, s0):
    """Récurrence Gated DeltaNet sur CUDA, en FP32 : ``q`` et ``k`` [BH, T, K] (normalisées), ``v`` [BH, T, V],
    ``alpha`` et ``beta`` [BH, T] (après sigmoïde), ``mask`` (ou None) [BH, T] uint8, ``s0`` [BH, K, V]."""
    # Triton lance sur le GPU courant : celui des tenseurs (--device cuda:1) doit l'être. Autograd règle
    # déjà le GPU de ses fils pour la passe arrière.
    with torch.cuda.device(v.device):
        return _DeltaRecurrence.apply(q.contiguous(), k.contiguous(), v.contiguous(), alpha.contiguous(),
                                      beta.contiguous(), None if mask is None else mask.contiguous(), s0.contiguous())
