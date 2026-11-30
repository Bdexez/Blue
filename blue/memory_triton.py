"""Récurrence de la mémoire épisodique en noyaux Triton (CUDA), passes avant et arrière.

La boucle PyTorch de ``EpisodicMemoryBank`` lance environ 85 petits noyaux par pas (avant et
arrière) ; sur GPU, ces lancements dominent. Ici, un programme Triton par exemple parcourt
toute la séquence. La mémoire [M, D] et sa projection de lecture P = mem · Wᵀ [M, 2D] sont
tenues dans un espace de travail en mémoire globale (resté en cache), tête par tête.

La mise à jour de la mémoire est linéaire : mem' = lerp(base, v, blend), donc
P' = lerp(P_base, v · Wᵀ, blend). P est ainsi tenue à jour par interpolation, sans le
produit [M, D] × [D, 2D] que la boucle refait à chaque pas ; ``v · Wᵀ`` est calculé
pour tous les pas en un seul produit matriciel. Le facteur de normalisation RMS de chaque
emplacement s'applique ensuite à P, comme dans la boucle (W inclut le gain de la norme).

La passe arrière parcourt les pas à rebours depuis les états conservés par la passe avant.
"""

import torch
from torch.autograd.function import once_differentiable

from .triton_support import triton_device

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def triton_ready(x: torch.Tensor) -> bool:
    return triton_device(x)


if triton is not None:

    @triton.jit
    def _mem_forward_kernel(q_ptr, v_ptr, vp_ptr, addr_ptr, gate_ptr, decay_ptr, mask_ptr, s_ptr,
                            init_ptr, pinit_ptr, mem_ptr, p_ptr, out_ptr, mem_hist_ptr, p_hist_ptr,
                            T, M, D, H, DH, rms_eps, inv_sqrt_d,
                            HAS_DECAY: tl.constexpr, HAS_MASK: tl.constexpr, SAVE: tl.constexpr,
                            BM: tl.constexpr, HG: tl.constexpr, BD: tl.constexpr):
        """Grandes mémoires : état en mémoire globale, parcouru par groupes de HG têtes [M, HG, Dh]."""
        b = tl.program_id(0).to(tl.int64)
        slots = tl.arange(0, BM)
        heads = tl.arange(0, HG)
        dims = tl.arange(0, BD)
        smask = slots < M
        mem_base = mem_ptr + b * M * D
        p_base = p_ptr + b * M * 2 * D
        s_scale = tl.load(s_ptr)
        # Somme des carrés de chaque emplacement de la mémoire initiale.
        squares = tl.zeros((BM,), dtype=tl.float32)
        for g in range(0, H, HG):
            hd_mask = ((g + heads) < H)[:, None] & (dims < DH)[None, :]
            cols = (g + heads)[:, None] * DH + dims[None, :]
            block = smask[:, None, None] & hd_mask[None, :, :]
            values = tl.load(mem_base + slots[:, None, None] * D + cols[None, :, :], mask=block, other=0.0)
            squares += tl.sum(tl.sum(values * values, axis=2), axis=1)
        for t in range(T):
            step = b * T + t
            inv = 1.0 / tl.sqrt(squares / D + rms_eps)
            # Lecture multi-têtes et distance au contenu écrit.
            distance = 0.0
            for g in range(0, H, HG):
                hd_mask = ((g + heads) < H)[:, None] & (dims < DH)[None, :]
                cols = (g + heads)[:, None] * DH + dims[None, :]
                block = smask[:, None, None] & hd_mask[None, :, :]
                p_off = slots[:, None, None] * 2 * D + cols[None, :, :]
                pk = tl.load(p_base + p_off, mask=block, other=0.0)
                pv = tl.load(p_base + D + p_off, mask=block, other=0.0)
                key = pk * inv[:, None, None]
                key = key / tl.maximum(tl.sqrt(tl.sum(key * key, axis=2)), 1e-6)[:, :, None]
                query = tl.load(q_ptr + step * D + cols, mask=hd_mask, other=0.0)
                scores = tl.where(smask[:, None], tl.sum(key * query[None, :, :], axis=2), -float("inf"))
                weights = tl.exp(scores - tl.max(scores, axis=0)[None, :])
                weights = weights / tl.sum(weights, axis=0)[None, :]
                read = tl.sum((weights * inv[:, None])[:, :, None] * pv, axis=0)
                tl.store(out_ptr + step * D + cols, read, mask=hd_mask)
                written = tl.load(v_ptr + step * D + cols, mask=hd_mask, other=0.0)
                gap = tl.where(hd_mask, written - read, 0.0)
                distance += tl.sum(tl.sum(gap * gap, axis=1), axis=0)
            surprise = tl.log(1.0 + tl.sqrt(tl.maximum(distance, 1e-12)) * inv_sqrt_d)
            gate = tl.load(gate_ptr + step * M + slots, mask=smask, other=0.0)
            eta = 1.0 / (1.0 + tl.exp(-(gate + s_scale * surprise)))
            blend = (tl.load(addr_ptr + step * M + slots, mask=smask, other=0.0) * eta)[:, None, None]
            if HAS_MASK:
                keep = tl.load(mask_ptr + step) != 0
            if HAS_DECAY:
                decay = tl.load(decay_ptr + step * M + slots, mask=smask, other=0.0)[:, None, None]
            tl.debug_barrier()
            squares = tl.zeros((BM,), dtype=tl.float32)
            for g in range(0, H, HG):
                hd_mask = ((g + heads) < H)[:, None] & (dims < DH)[None, :]
                cols = (g + heads)[:, None] * DH + dims[None, :]
                block = smask[:, None, None] & hd_mask[None, :, :]
                offsets = slots[:, None, None] * D + cols[None, :, :]
                current = tl.load(mem_base + offsets, mask=block, other=0.0)
                base = current
                if HAS_DECAY:
                    start = tl.load(init_ptr + offsets, mask=block, other=0.0)
                    base = start + decay * (current - start)
                written = tl.load(v_ptr + step * D + cols, mask=hd_mask, other=0.0)
                updated = base + blend * (written[None, :, :] - base)
                if HAS_MASK:
                    updated = tl.where(keep, updated, current)
                tl.store(mem_base + offsets, updated, mask=block)
                squares += tl.sum(tl.sum(tl.where(block, updated * updated, 0.0), axis=2), axis=1)
                if SAVE:
                    tl.store(mem_hist_ptr + step * M * D + offsets, updated, mask=block)
                for part in range(2):
                    p_offsets = slots[:, None, None] * 2 * D + part * D + cols[None, :, :]
                    current = tl.load(p_base + p_offsets, mask=block, other=0.0)
                    base = current
                    if HAS_DECAY:
                        start = tl.load(pinit_ptr + p_offsets, mask=block, other=0.0)
                        base = start + decay * (current - start)
                    projected = tl.load(vp_ptr + step * 2 * D + part * D + cols, mask=hd_mask, other=0.0)
                    updated = base + blend * (projected[None, :, :] - base)
                    if HAS_MASK:
                        updated = tl.where(keep, updated, current)
                    tl.store(p_base + p_offsets, updated, mask=block)
                    if SAVE:
                        tl.store(p_hist_ptr + step * M * 2 * D + p_offsets, updated, mask=block)
            tl.debug_barrier()

    @triton.jit
    def _mem_backward_kernel(q_ptr, v_ptr, vp_ptr, addr_ptr, gate_ptr, decay_ptr, mask_ptr, s_ptr,
                             init_ptr, pinit_ptr, mem0_ptr, p0_ptr, mem_hist_ptr, p_hist_ptr,
                             dout_ptr, dmem_ptr, dp_ptr,
                             dq_ptr, dv_ptr, dvp_ptr, daddr_ptr, dgate_ptr, ddecay_ptr, ds_ptr, dinit_ptr, dpinit_ptr,
                             T, M, D, H, DH, rms_eps, inv_sqrt_d,
                             HAS_DECAY: tl.constexpr, HAS_MASK: tl.constexpr,
                             BM: tl.constexpr, HG: tl.constexpr, BD: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        slots = tl.arange(0, BM)
        heads = tl.arange(0, HG)
        dims = tl.arange(0, BD)
        smask = slots < M
        dmem_base = dmem_ptr + b * M * D  # Gradient par rapport à la mémoire après le pas courant.
        dp_base = dp_ptr + b * M * 2 * D
        s_scale = tl.load(s_ptr)
        ds_total = 0.0
        for index in range(T):
            t = T - 1 - index
            step = b * T + t
            if t > 0:
                prev_mem = mem_hist_ptr + (step - 1) * M * D
                prev_p = p_hist_ptr + (step - 1) * M * 2 * D
            else:
                prev_mem = mem0_ptr + b * M * D
                prev_p = p0_ptr + b * M * 2 * D
            # Pas t refait depuis l'état précédent : normes, lecture, surprise et mélange.
            squares = tl.zeros((BM,), dtype=tl.float32)
            for g in range(0, H, HG):
                hd_mask = ((g + heads) < H)[:, None] & (dims < DH)[None, :]
                cols = (g + heads)[:, None] * DH + dims[None, :]
                block = smask[:, None, None] & hd_mask[None, :, :]
                values = tl.load(prev_mem + slots[:, None, None] * D + cols[None, :, :], mask=block, other=0.0)
                squares += tl.sum(tl.sum(values * values, axis=2), axis=1)
            inv = 1.0 / tl.sqrt(squares / D + rms_eps)
            distance = 0.0
            for g in range(0, H, HG):
                hd_mask = ((g + heads) < H)[:, None] & (dims < DH)[None, :]
                cols = (g + heads)[:, None] * DH + dims[None, :]
                block = smask[:, None, None] & hd_mask[None, :, :]
                p_off = slots[:, None, None] * 2 * D + cols[None, :, :]
                pk = tl.load(prev_p + p_off, mask=block, other=0.0)
                pv = tl.load(prev_p + D + p_off, mask=block, other=0.0)
                key = pk * inv[:, None, None]
                key = key / tl.maximum(tl.sqrt(tl.sum(key * key, axis=2)), 1e-6)[:, :, None]
                query = tl.load(q_ptr + step * D + cols, mask=hd_mask, other=0.0)
                scores = tl.where(smask[:, None], tl.sum(key * query[None, :, :], axis=2), -float("inf"))
                weights = tl.exp(scores - tl.max(scores, axis=0)[None, :])
                weights = weights / tl.sum(weights, axis=0)[None, :]
                read = tl.sum((weights * inv[:, None])[:, :, None] * pv, axis=0)
                written = tl.load(v_ptr + step * D + cols, mask=hd_mask, other=0.0)
                gap = tl.where(hd_mask, written - read, 0.0)
                distance += tl.sum(tl.sum(gap * gap, axis=1), axis=0)
            norm = tl.sqrt(tl.maximum(distance, 1e-12))
            surprise = tl.log(1.0 + norm * inv_sqrt_d)
            gate = tl.load(gate_ptr + step * M + slots, mask=smask, other=0.0)
            eta = 1.0 / (1.0 + tl.exp(-(gate + s_scale * surprise)))
            addr = tl.load(addr_ptr + step * M + slots, mask=smask, other=0.0)
            blend = addr * eta
            blend3 = blend[:, None, None]
            if HAS_MASK:
                active = tl.load(mask_ptr + step) != 0
            else:
                active = t >= 0  # Toujours vrai, sous forme de tenseur.
            decay = tl.zeros((BM,), dtype=tl.float32)
            if HAS_DECAY:
                decay = tl.load(decay_ptr + step * M + slots, mask=smask, other=0.0)
            decay3 = decay[:, None, None]
            # 1. Mise à jour : mem_t = lerp(base, v, blend), base = lerp(init, mem_{t-1}, decay) ; idem pour P.
            d_blend = tl.zeros((BM,), dtype=tl.float32)
            d_decay = tl.zeros((BM,), dtype=tl.float32)
            tl.debug_barrier()
            for g in range(0, H, HG):
                hd_mask = ((g + heads) < H)[:, None] & (dims < DH)[None, :]
                cols = (g + heads)[:, None] * DH + dims[None, :]
                block = smask[:, None, None] & hd_mask[None, :, :]
                offsets = slots[:, None, None] * D + cols[None, :, :]
                grad = tl.load(dmem_base + offsets, mask=block, other=0.0)
                previous = tl.load(prev_mem + offsets, mask=block, other=0.0)
                base = previous
                start = previous
                if HAS_DECAY:
                    start = tl.load(init_ptr + offsets, mask=block, other=0.0)
                    base = start + decay3 * (previous - start)
                written = tl.load(v_ptr + step * D + cols, mask=hd_mask, other=0.0)
                d_blend += tl.sum(tl.sum(tl.where(block, (written[None, :, :] - base) * grad, 0.0), axis=2), axis=1)
                d_written = tl.sum(tl.where(block, blend3 * grad, 0.0), axis=0)
                d_base = (1.0 - blend3) * grad
                d_previous = d_base
                if HAS_DECAY:
                    d_decay += tl.sum(tl.sum(tl.where(block, (previous - start) * d_base, 0.0), axis=2), axis=1)
                    d_previous = decay3 * d_base
                    d_init = tl.load(dinit_ptr + b * M * D + offsets, mask=block, other=0.0)
                    d_init += tl.where(active, (1.0 - decay3) * d_base, 0.0)
                    tl.store(dinit_ptr + b * M * D + offsets, d_init, mask=block)
                tl.store(dv_ptr + step * D + cols, tl.where(active, d_written, 0.0), mask=hd_mask)
                tl.store(dmem_base + offsets, tl.where(active, d_previous, grad), mask=block)
                for part in range(2):
                    p_offsets = slots[:, None, None] * 2 * D + part * D + cols[None, :, :]
                    grad = tl.load(dp_base + p_offsets, mask=block, other=0.0)
                    previous = tl.load(prev_p + p_offsets, mask=block, other=0.0)
                    base = previous
                    start = previous
                    if HAS_DECAY:
                        start = tl.load(pinit_ptr + p_offsets, mask=block, other=0.0)
                        base = start + decay3 * (previous - start)
                    projected = tl.load(vp_ptr + step * 2 * D + part * D + cols, mask=hd_mask, other=0.0)
                    d_blend += tl.sum(tl.sum(tl.where(block, (projected[None, :, :] - base) * grad, 0.0), axis=2),
                                      axis=1)
                    d_projected = tl.sum(tl.where(block, blend3 * grad, 0.0), axis=0)
                    d_base = (1.0 - blend3) * grad
                    d_previous = d_base
                    if HAS_DECAY:
                        d_decay += tl.sum(tl.sum(tl.where(block, (previous - start) * d_base, 0.0), axis=2), axis=1)
                        d_previous = decay3 * d_base
                        d_pinit = tl.load(dpinit_ptr + b * M * 2 * D + p_offsets, mask=block, other=0.0)
                        d_pinit += tl.where(active, (1.0 - decay3) * d_base, 0.0)
                        tl.store(dpinit_ptr + b * M * 2 * D + p_offsets, d_pinit, mask=block)
                    tl.store(dvp_ptr + step * 2 * D + part * D + cols, tl.where(active, d_projected, 0.0),
                             mask=hd_mask)
                    tl.store(dp_base + p_offsets, tl.where(active, d_previous, grad), mask=block)
            d_blend = tl.where(active, d_blend, 0.0)
            if HAS_DECAY:
                tl.store(ddecay_ptr + step * M + slots, tl.where(active, d_decay, 0.0), mask=smask)
            # 2. blend = addr * sigmoid(gate + s * surprise).
            tl.store(daddr_ptr + step * M + slots, d_blend * eta, mask=smask)
            d_pre = tl.where(smask, d_blend * addr * eta * (1.0 - eta), 0.0)
            tl.store(dgate_ptr + step * M + slots, d_pre, mask=smask)
            ds_total += tl.sum(d_pre, axis=0) * surprise
            d_surprise = s_scale * tl.sum(d_pre, axis=0)
            # surprise = log1p(||v - r|| / sqrt(D)), norme bornée inférieurement par 1e-6.
            d_norm = d_surprise * inv_sqrt_d / (1.0 + norm * inv_sqrt_d)
            d_gap_scale = tl.where(distance > 1e-12, d_norm / norm, 0.0)
            # 3. Lecture : r = sum_m attn_m * v_m, attn = softmax(k_m . q), k_m = normalize(Pk_m * inv_m).
            tl.debug_barrier()
            d_inv = tl.zeros((BM,), dtype=tl.float32)
            inv3 = inv[:, None, None]
            for g in range(0, H, HG):
                hd_mask = ((g + heads) < H)[:, None] & (dims < DH)[None, :]
                cols = (g + heads)[:, None] * DH + dims[None, :]
                block = smask[:, None, None] & hd_mask[None, :, :]
                k_offsets = slots[:, None, None] * 2 * D + cols[None, :, :]
                v_offsets = k_offsets + D
                pk = tl.load(prev_p + k_offsets, mask=block, other=0.0)
                pv = tl.load(prev_p + v_offsets, mask=block, other=0.0)
                unit = pk * inv3
                length = tl.sqrt(tl.sum(unit * unit, axis=2))
                clamped = tl.maximum(length, 1e-6)
                key = unit / clamped[:, :, None]
                query = tl.load(q_ptr + step * D + cols, mask=hd_mask, other=0.0)
                scores = tl.where(smask[:, None], tl.sum(key * query[None, :, :], axis=2), -float("inf"))
                weights = tl.exp(scores - tl.max(scores, axis=0)[None, :])
                weights = weights / tl.sum(weights, axis=0)[None, :]
                values = pv * inv3
                read = tl.sum(weights[:, :, None] * values, axis=0)
                written = tl.load(v_ptr + step * D + cols, mask=hd_mask, other=0.0)
                d_gap = tl.where(hd_mask, d_gap_scale * (written - read), 0.0)
                d_read = tl.load(dout_ptr + step * D + cols, mask=hd_mask, other=0.0) - d_gap
                d_written = tl.load(dv_ptr + step * D + cols, mask=hd_mask, other=0.0) + d_gap
                tl.store(dv_ptr + step * D + cols, d_written, mask=hd_mask)
                d_weights = tl.sum(values * d_read[None, :, :], axis=2)
                d_values = weights[:, :, None] * d_read[None, :, :]
                d_inv += tl.sum(tl.sum(tl.where(block, d_values * pv, 0.0), axis=2), axis=1)
                d_scores = tl.where(smask[:, None], weights * (d_weights - tl.sum(weights * d_weights, axis=0)[None, :]),
                                    0.0)
                tl.store(dq_ptr + step * D + cols, tl.sum(d_scores[:, :, None] * key, axis=0), mask=hd_mask)
                d_key = d_scores[:, :, None] * query[None, :, :]
                d_unit = tl.where((length > 1e-6)[:, :, None],
                                  (d_key - key * tl.sum(key * d_key, axis=2)[:, :, None]) / clamped[:, :, None],
                                  d_key / clamped[:, :, None])
                d_inv += tl.sum(tl.sum(tl.where(block, d_unit * pk, 0.0), axis=2), axis=1)
                tl.store(dp_base + k_offsets, tl.load(dp_base + k_offsets, mask=block, other=0.0)
                         + d_unit * inv3, mask=block)
                tl.store(dp_base + v_offsets, tl.load(dp_base + v_offsets, mask=block, other=0.0)
                         + d_values * inv3, mask=block)
            # 4. inv = (mean(mem²) + eps)^(-1/2).
            d_squares = (-0.5 * d_inv * inv * inv * inv / D)[:, None, None]
            tl.debug_barrier()
            for g in range(0, H, HG):
                hd_mask = ((g + heads) < H)[:, None] & (dims < DH)[None, :]
                cols = (g + heads)[:, None] * DH + dims[None, :]
                block = smask[:, None, None] & hd_mask[None, :, :]
                offsets = slots[:, None, None] * D + cols[None, :, :]
                previous = tl.load(prev_mem + offsets, mask=block, other=0.0)
                tl.store(dmem_base + offsets, tl.load(dmem_base + offsets, mask=block, other=0.0)
                         + 2.0 * d_squares * previous, mask=block)
            tl.debug_barrier()
        tl.store(ds_ptr + b, ds_total)


if triton is not None:

    @triton.jit
    def _mem_forward_reg_kernel(q_ptr, v_ptr, vp_ptr, addr_ptr, gate_ptr, decay_ptr, mask_ptr, s_ptr,
                                init_ptr, pinit_ptr, mem_ptr, p_ptr, out_ptr, mem_hist_ptr, p_hist_ptr,
                                T, M, D, H, DH, rms_eps, inv_sqrt_d,
                                HAS_DECAY: tl.constexpr, HAS_MASK: tl.constexpr, SAVE: tl.constexpr,
                                BM: tl.constexpr, BH: tl.constexpr, BD: tl.constexpr):
        """Petites mémoires : état [M, H, Dh] en registres, toutes les têtes ensemble."""
        b = tl.program_id(0).to(tl.int64)
        slots = tl.arange(0, BM)
        heads = tl.arange(0, BH)
        dims = tl.arange(0, BD)
        smask = slots < M
        hd_mask = (heads < H)[:, None] & (dims < DH)[None, :]
        block = smask[:, None, None] & hd_mask[None, :, :]
        cols = heads[:, None] * DH + dims[None, :]  # [BH, BD] : colonne dans D
        mem_off = slots[:, None, None] * D + cols[None, :, :]
        p_off = slots[:, None, None] * 2 * D + cols[None, :, :]
        mem = tl.load(mem_ptr + b * M * D + mem_off, mask=block, other=0.0)
        pk = tl.load(p_ptr + b * M * 2 * D + p_off, mask=block, other=0.0)
        pv = tl.load(p_ptr + b * M * 2 * D + D + p_off, mask=block, other=0.0)
        start = mem
        start_k = pk
        start_v = pv
        if HAS_DECAY:
            start = tl.load(init_ptr + mem_off, mask=block, other=0.0)
            start_k = tl.load(pinit_ptr + p_off, mask=block, other=0.0)
            start_v = tl.load(pinit_ptr + D + p_off, mask=block, other=0.0)
        s_scale = tl.load(s_ptr)
        squares = tl.sum(tl.sum(mem * mem, axis=2), axis=1)
        for t in range(T):
            step = b * T + t
            inv = 1.0 / tl.sqrt(squares / D + rms_eps)
            key = pk * inv[:, None, None]
            key = key / tl.maximum(tl.sqrt(tl.sum(key * key, axis=2)), 1e-6)[:, :, None]
            query = tl.load(q_ptr + step * D + cols, mask=hd_mask, other=0.0)
            scores = tl.where(smask[:, None], tl.sum(key * query[None, :, :], axis=2), -float("inf"))
            weights = tl.exp(scores - tl.max(scores, axis=0)[None, :])
            weights = weights / tl.sum(weights, axis=0)[None, :]
            read = tl.sum((weights * inv[:, None])[:, :, None] * pv, axis=0)
            tl.store(out_ptr + step * D + cols, read, mask=hd_mask)
            written = tl.load(v_ptr + step * D + cols, mask=hd_mask, other=0.0)
            gap = tl.where(hd_mask, written - read, 0.0)
            distance = tl.sum(tl.sum(gap * gap, axis=1), axis=0)
            surprise = tl.log(1.0 + tl.sqrt(tl.maximum(distance, 1e-12)) * inv_sqrt_d)
            gate = tl.load(gate_ptr + step * M + slots, mask=smask, other=0.0)
            eta = 1.0 / (1.0 + tl.exp(-(gate + s_scale * surprise)))
            blend = (tl.load(addr_ptr + step * M + slots, mask=smask, other=0.0) * eta)[:, None, None]
            base, base_k, base_v = mem, pk, pv
            if HAS_DECAY:
                decay = tl.load(decay_ptr + step * M + slots, mask=smask, other=0.0)[:, None, None]
                base = start + decay * (mem - start)
                base_k = start_k + decay * (pk - start_k)
                base_v = start_v + decay * (pv - start_v)
            proj_k = tl.load(vp_ptr + step * 2 * D + cols, mask=hd_mask, other=0.0)
            proj_v = tl.load(vp_ptr + step * 2 * D + D + cols, mask=hd_mask, other=0.0)
            new_mem = base + blend * (written[None, :, :] - base)
            new_k = base_k + blend * (proj_k[None, :, :] - base_k)
            new_v = base_v + blend * (proj_v[None, :, :] - base_v)
            if HAS_MASK:
                keep = tl.load(mask_ptr + step) != 0
                new_mem = tl.where(keep, new_mem, mem)
                new_k = tl.where(keep, new_k, pk)
                new_v = tl.where(keep, new_v, pv)
            mem = tl.where(block, new_mem, 0.0)
            pk = tl.where(block, new_k, 0.0)
            pv = tl.where(block, new_v, 0.0)
            squares = tl.sum(tl.sum(mem * mem, axis=2), axis=1)
            if SAVE:
                tl.store(mem_hist_ptr + step * M * D + mem_off, mem, mask=block)
                tl.store(p_hist_ptr + step * M * 2 * D + p_off, pk, mask=block)
                tl.store(p_hist_ptr + step * M * 2 * D + D + p_off, pv, mask=block)
        # État final (mémoire et projection), repris par la tranche suivante quand la séquence est découpée.
        tl.store(mem_ptr + b * M * D + mem_off, mem, mask=block)
        tl.store(p_ptr + b * M * 2 * D + p_off, pk, mask=block)
        tl.store(p_ptr + b * M * 2 * D + D + p_off, pv, mask=block)

    @triton.jit
    def _mem_backward_reg_kernel(q_ptr, v_ptr, vp_ptr, addr_ptr, gate_ptr, decay_ptr, mask_ptr, s_ptr,
                                 init_ptr, pinit_ptr, mem0_ptr, p0_ptr, mem_hist_ptr, p_hist_ptr,
                                 dout_ptr, dmem_ptr, dp_ptr,
                                 dq_ptr, dv_ptr, dvp_ptr, daddr_ptr, dgate_ptr, ddecay_ptr, ds_ptr, dinit_ptr,
                                 dpinit_ptr, T, M, D, H, DH, rms_eps, inv_sqrt_d,
                                 HAS_DECAY: tl.constexpr, HAS_MASK: tl.constexpr,
                                 BM: tl.constexpr, BH: tl.constexpr, BD: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        slots = tl.arange(0, BM)
        heads = tl.arange(0, BH)
        dims = tl.arange(0, BD)
        smask = slots < M
        hd_mask = (heads < H)[:, None] & (dims < DH)[None, :]
        block = smask[:, None, None] & hd_mask[None, :, :]
        cols = heads[:, None] * DH + dims[None, :]
        mem_off = slots[:, None, None] * D + cols[None, :, :]
        p_off = slots[:, None, None] * 2 * D + cols[None, :, :]
        d_mem = tl.load(dmem_ptr + b * M * D + mem_off, mask=block, other=0.0)
        d_pk = tl.load(dp_ptr + b * M * 2 * D + p_off, mask=block, other=0.0)
        d_pv = tl.load(dp_ptr + b * M * 2 * D + D + p_off, mask=block, other=0.0)
        start = d_mem
        start_k = d_pk
        start_v = d_pv
        d_init = tl.zeros((BM, BH, BD), dtype=tl.float32)
        d_init_k = tl.zeros((BM, BH, BD), dtype=tl.float32)
        d_init_v = tl.zeros((BM, BH, BD), dtype=tl.float32)
        if HAS_DECAY:
            start = tl.load(init_ptr + mem_off, mask=block, other=0.0)
            start_k = tl.load(pinit_ptr + p_off, mask=block, other=0.0)
            start_v = tl.load(pinit_ptr + D + p_off, mask=block, other=0.0)
        s_scale = tl.load(s_ptr)
        ds_total = 0.0
        for index in range(T):
            t = T - 1 - index
            step = b * T + t
            if t > 0:
                mem = tl.load(mem_hist_ptr + (step - 1) * M * D + mem_off, mask=block, other=0.0)
                pk = tl.load(p_hist_ptr + (step - 1) * M * 2 * D + p_off, mask=block, other=0.0)
                pv = tl.load(p_hist_ptr + (step - 1) * M * 2 * D + D + p_off, mask=block, other=0.0)
            else:
                mem = tl.load(mem0_ptr + b * M * D + mem_off, mask=block, other=0.0)
                pk = tl.load(p0_ptr + b * M * 2 * D + p_off, mask=block, other=0.0)
                pv = tl.load(p0_ptr + b * M * 2 * D + D + p_off, mask=block, other=0.0)
            # Pas t refait depuis l'état précédent.
            squares = tl.sum(tl.sum(mem * mem, axis=2), axis=1)
            inv = 1.0 / tl.sqrt(squares / D + rms_eps)
            unit = pk * inv[:, None, None]
            length = tl.sqrt(tl.sum(unit * unit, axis=2))
            clamped = tl.maximum(length, 1e-6)
            key = unit / clamped[:, :, None]
            query = tl.load(q_ptr + step * D + cols, mask=hd_mask, other=0.0)
            scores = tl.where(smask[:, None], tl.sum(key * query[None, :, :], axis=2), -float("inf"))
            weights = tl.exp(scores - tl.max(scores, axis=0)[None, :])
            weights = weights / tl.sum(weights, axis=0)[None, :]
            values = pv * inv[:, None, None]
            read = tl.sum(weights[:, :, None] * values, axis=0)
            written = tl.load(v_ptr + step * D + cols, mask=hd_mask, other=0.0)
            gap = tl.where(hd_mask, written - read, 0.0)
            distance = tl.sum(tl.sum(gap * gap, axis=1), axis=0)
            norm = tl.sqrt(tl.maximum(distance, 1e-12))
            surprise = tl.log(1.0 + norm * inv_sqrt_d)
            gate = tl.load(gate_ptr + step * M + slots, mask=smask, other=0.0)
            eta = 1.0 / (1.0 + tl.exp(-(gate + s_scale * surprise)))
            addr = tl.load(addr_ptr + step * M + slots, mask=smask, other=0.0)
            blend = addr * eta
            if HAS_MASK:
                active = tl.load(mask_ptr + step) != 0
            else:
                active = t >= 0  # Toujours vrai, sous forme de tenseur.
            # 1. Mise à jour : X_t = lerp(base, cible, blend), base = lerp(init, X_{t-1}, decay).
            base, base_k, base_v = mem, pk, pv
            if HAS_DECAY:
                decay = tl.load(decay_ptr + step * M + slots, mask=smask, other=0.0)
                base = start + decay[:, None, None] * (mem - start)
                base_k = start_k + decay[:, None, None] * (pk - start_k)
                base_v = start_v + decay[:, None, None] * (pv - start_v)
            proj_k = tl.load(vp_ptr + step * 2 * D + cols, mask=hd_mask, other=0.0)
            proj_v = tl.load(vp_ptr + step * 2 * D + D + cols, mask=hd_mask, other=0.0)
            d_blend = (tl.sum(tl.sum(tl.where(block, (written[None, :, :] - base) * d_mem, 0.0), axis=2), axis=1)
                       + tl.sum(tl.sum(tl.where(block, (proj_k[None, :, :] - base_k) * d_pk, 0.0), axis=2), axis=1)
                       + tl.sum(tl.sum(tl.where(block, (proj_v[None, :, :] - base_v) * d_pv, 0.0), axis=2), axis=1))
            blend3 = blend[:, None, None]
            d_written = tl.sum(tl.where(block, blend3 * d_mem, 0.0), axis=0)
            tl.store(dvp_ptr + step * 2 * D + cols, tl.where(active, tl.sum(tl.where(block, blend3 * d_pk, 0.0), axis=0), 0.0),
                     mask=hd_mask)
            tl.store(dvp_ptr + step * 2 * D + D + cols,
                     tl.where(active, tl.sum(tl.where(block, blend3 * d_pv, 0.0), axis=0), 0.0), mask=hd_mask)
            d_base = (1.0 - blend3) * d_mem
            d_base_k = (1.0 - blend3) * d_pk
            d_base_v = (1.0 - blend3) * d_pv
            prev_mem, prev_k, prev_v = d_base, d_base_k, d_base_v
            if HAS_DECAY:
                decay3 = decay[:, None, None]
                d_decay = (tl.sum(tl.sum(tl.where(block, (mem - start) * d_base, 0.0), axis=2), axis=1)
                           + tl.sum(tl.sum(tl.where(block, (pk - start_k) * d_base_k, 0.0), axis=2), axis=1)
                           + tl.sum(tl.sum(tl.where(block, (pv - start_v) * d_base_v, 0.0), axis=2), axis=1))
                tl.store(ddecay_ptr + step * M + slots, tl.where(active, d_decay, 0.0), mask=smask)
                prev_mem, prev_k, prev_v = decay3 * d_base, decay3 * d_base_k, decay3 * d_base_v
                d_init += tl.where(active, (1.0 - decay3) * d_base, 0.0)
                d_init_k += tl.where(active, (1.0 - decay3) * d_base_k, 0.0)
                d_init_v += tl.where(active, (1.0 - decay3) * d_base_v, 0.0)
            d_mem = tl.where(active, prev_mem, d_mem)
            d_pk = tl.where(active, prev_k, d_pk)
            d_pv = tl.where(active, prev_v, d_pv)
            d_blend = tl.where(active, d_blend, 0.0)
            # 2. blend = addr * sigmoid(gate + s * surprise).
            tl.store(daddr_ptr + step * M + slots, d_blend * eta, mask=smask)
            d_pre = tl.where(smask, d_blend * addr * eta * (1.0 - eta), 0.0)
            tl.store(dgate_ptr + step * M + slots, d_pre, mask=smask)
            ds_total += tl.sum(d_pre, axis=0) * surprise
            d_surprise = s_scale * tl.sum(d_pre, axis=0)
            d_norm = d_surprise * inv_sqrt_d / (1.0 + norm * inv_sqrt_d)
            d_gap = tl.where(distance > 1e-12, d_norm / norm, 0.0) * gap
            # 3. Lecture.
            d_read = tl.load(dout_ptr + step * D + cols, mask=hd_mask, other=0.0) - d_gap
            tl.store(dv_ptr + step * D + cols, tl.where(active, d_written, 0.0) + d_gap, mask=hd_mask)
            d_weights = tl.sum(values * d_read[None, :, :], axis=2)
            d_values = weights[:, :, None] * d_read[None, :, :]
            d_inv = tl.sum(tl.sum(tl.where(block, d_values * pv, 0.0), axis=2), axis=1)
            d_scores = tl.where(smask[:, None], weights * (d_weights - tl.sum(weights * d_weights, axis=0)[None, :]), 0.0)
            tl.store(dq_ptr + step * D + cols, tl.sum(d_scores[:, :, None] * key, axis=0), mask=hd_mask)
            d_key = d_scores[:, :, None] * query[None, :, :]
            d_unit = tl.where((length > 1e-6)[:, :, None],
                              (d_key - key * tl.sum(key * d_key, axis=2)[:, :, None]) / clamped[:, :, None],
                              d_key / clamped[:, :, None])
            d_inv += tl.sum(tl.sum(tl.where(block, d_unit * pk, 0.0), axis=2), axis=1)
            d_pk += tl.where(block, d_unit * inv[:, None, None], 0.0)
            d_pv += tl.where(block, d_values * inv[:, None, None], 0.0)
            # 4. inv = (mean(mem²) + eps)^(-1/2).
            d_mem += tl.where(block, 2.0 * (-0.5 * d_inv * inv * inv * inv / D)[:, None, None] * mem, 0.0)
        tl.store(dmem_ptr + b * M * D + mem_off, d_mem, mask=block)
        tl.store(dp_ptr + b * M * 2 * D + p_off, d_pk, mask=block)
        tl.store(dp_ptr + b * M * 2 * D + D + p_off, d_pv, mask=block)
        if HAS_DECAY:
            tl.store(dinit_ptr + b * M * D + mem_off, d_init, mask=block)
            tl.store(dpinit_ptr + b * M * 2 * D + p_off, d_init_k, mask=block)
            tl.store(dpinit_ptr + b * M * 2 * D + D + p_off, d_init_v, mask=block)
        tl.store(ds_ptr + b, ds_total)


# Grandes mémoires : têtes traitées par groupes d'au plus GROUP_ELEMENTS éléments [M, HG, Dh], sur
# GROUP_WARPS warps. Mesuré (avant + arrière), M=32, D=768, 12 têtes, T=1 024, un exemple : 137.6 ms tête par
# tête, 94.2 ms par groupes de 4 têtes sur 8 warps, 86.7 ms sur 16 (104.8 ms par groupes de 8) ; M=16, D=512,
# 8 têtes, T=96, 8 exemples : 7.9 -> 4.0 ms.
GROUP_ELEMENTS = 8192
GROUP_WARPS = 16


def _launch_sizes(slots, heads, head_dim):
    """Blocs des grandes mémoires : emplacements, têtes par groupe, dimension de tête et warps."""
    rows, cols = triton.next_power_of_2(slots), triton.next_power_of_2(head_dim)
    group = 1
    while group < heads and rows * 2 * group * cols <= GROUP_ELEMENTS:
        group *= 2
    size = rows * group * cols
    return rows, group, cols, 2 if size <= 512 else (4 if size <= 1024 else (8 if size <= 4096 else GROUP_WARPS))


def _register_heads(slots, heads, head_dim, decay):
    """Largeur (puissance de deux) des têtes si tout l'état tient en registres, sinon 0 (groupes de têtes).
    La relaxation vers ``init_slots`` double l'état gardé (états de départ, gradients accumulés) : limite
    divisée par deux."""
    width = triton.next_power_of_2(heads)
    size = triton.next_power_of_2(slots) * width * triton.next_power_of_2(head_dim)
    return width if size <= (REGISTER_LIMIT // 2 if decay else REGISTER_LIMIT) else 0


# Au-delà, l'état ne tient plus en registres et la version par groupes de têtes devient meilleure
# (M=32, D=512, 8 têtes, 512 pas : 41.1 contre 30.1 ms). En deçà, le noyau en registres l'emporte, sur 8 warps
# (16 sont plus lents) : 8 192 valeurs, M=32, D=256, 8 têtes, 1 024 pas, 2 exemples : 21.8 contre 34.6 ms ;
# M=16, D=512 : 23.8 contre 32.6 ms ; M=64, D=128, 4 têtes : 21.8 contre 27.0 ms. Avec relaxation
# (``memory_decay``), 4 096 valeurs au plus : à 8 192, 59.8 contre 37.5 ms (registres débordés).
REGISTER_LIMIT = 8192


# Historique conservé pour la passe arrière (mémoire et projection à chaque pas, [B, T, M, 3D] en FP32) :
# au-delà de cette taille, la séquence est traitée par tranches. La passe avant ne garde que l'état au début
# de chaque tranche ; la passe arrière refait chaque tranche avec son historique, puis la parcourt à rebours.
HISTORY_LIMIT = 2**30


def _chunk_steps(batch, steps, slots, dim):
    """Pas par tranche : toute la séquence si son historique tient sous HISTORY_LIMIT, sinon le moins de
    tranches égales possible."""
    total = batch * slots * 3 * dim * 4 * steps
    if total <= HISTORY_LIMIT:
        return steps
    return -(-steps // -(-total // HISTORY_LIMIT))


def _sliced(value, start, end):
    """Pas [start, end[ d'une entrée [B, T, ...] (ou None), contigus pour les noyaux."""
    return None if value is None else value[:, start:end].contiguous()


def _run_forward(q, v, vp, addr, gate, decay, mask, s_scale, init, pinit, mem, projection, heads, rms_eps, save):
    """Noyau avant sur des pas contigus ; ``mem`` et ``projection`` sont mis à jour sur place."""
    batch, steps, dim = v.shape
    slots = mem.size(1)
    head_dim = dim // heads
    out = v.new_empty(batch, steps, dim)
    mem_hist = v.new_empty(batch, steps, slots, dim) if save else out
    p_hist = v.new_empty(batch, steps, slots, 2 * dim) if save else out
    has_decay, has_mask = decay is not None, mask is not None
    args = (q, v, vp, addr, gate, decay if has_decay else gate, mask if has_mask else gate, s_scale,
            init if has_decay else mem, pinit if has_decay else projection, mem, projection, out, mem_hist, p_hist,
            steps, slots, dim, heads, head_dim, rms_eps, dim ** -0.5)
    width = _register_heads(slots, heads, head_dim, has_decay)
    if width:
        _mem_forward_reg_kernel[(batch,)](*args, HAS_DECAY=has_decay, HAS_MASK=has_mask, SAVE=save,
                                          BM=triton.next_power_of_2(slots), BH=width,
                                          BD=triton.next_power_of_2(head_dim), num_warps=8)
    else:
        rows, group, cols, warps = _launch_sizes(slots, heads, head_dim)
        _mem_forward_kernel[(batch,)](*args, HAS_DECAY=has_decay, HAS_MASK=has_mask, SAVE=save, BM=rows,
                                      HG=group, BD=cols, num_warps=warps)
    return out, mem_hist, p_hist


def _run_backward(q, v, vp, addr, gate, decay, mask, s_scale, init, pinit, mem0, p0, mem_hist, p_hist,
                  d_out, d_mem_work, d_p_work, heads, rms_eps):
    """Noyau arrière sur des pas contigus. ``d_mem_work`` et ``d_p_work`` (gradients après le dernier pas)
    deviennent sur place ceux de l'état initial ; renvoie les gradients des entrées de ces pas."""
    batch, steps, dim = v.shape
    slots = mem0.size(1)
    head_dim = dim // heads
    has_decay, has_mask = decay is not None, mask is not None
    d_q, d_v, d_vp = torch.empty_like(q), torch.empty_like(v), torch.empty_like(vp)
    d_addr, d_gate = torch.empty_like(addr), torch.empty_like(gate)
    d_decay = torch.empty_like(decay) if has_decay else None
    d_s = v.new_empty(batch)
    d_init = v.new_zeros(batch, slots, dim) if has_decay else None
    d_pinit = v.new_zeros(batch, slots, 2 * dim) if has_decay else None
    args = (q, v, vp, addr, gate, decay if has_decay else gate, mask if has_mask else gate, s_scale,
            init if has_decay else mem0, pinit if has_decay else p0, mem0, p0, mem_hist, p_hist,
            d_out, d_mem_work, d_p_work,
            d_q, d_v, d_vp, d_addr, d_gate, d_decay if has_decay else d_gate, d_s,
            d_init if has_decay else d_mem_work, d_pinit if has_decay else d_p_work,
            steps, slots, dim, heads, head_dim, rms_eps, dim ** -0.5)
    width = _register_heads(slots, heads, head_dim, has_decay)
    if width:
        _mem_backward_reg_kernel[(batch,)](*args, HAS_DECAY=has_decay, HAS_MASK=has_mask,
                                           BM=triton.next_power_of_2(slots), BH=width,
                                           BD=triton.next_power_of_2(head_dim), num_warps=8)
    else:
        rows, group, cols, warps = _launch_sizes(slots, heads, head_dim)
        _mem_backward_kernel[(batch,)](*args, HAS_DECAY=has_decay, HAS_MASK=has_mask, BM=rows,
                                       HG=group, BD=cols, num_warps=warps)
    return d_q, d_v, d_vp, d_addr, d_gate, d_decay, d_s, d_init, d_pinit


class _MemoryRecurrence(torch.autograd.Function):
    """Lectures r_t [B, T, D] et mémoire finale [B, M, D]."""

    @staticmethod
    def forward(ctx, q, v, vp, addr, gate, decay, mask, s_scale, init, pinit, mem0, p0, heads, rms_eps):
        batch, steps, dim = v.shape
        save = any(ctx.needs_input_grad)
        chunk = _chunk_steps(batch, steps, mem0.size(1), dim) if save else steps
        mem, projection = mem0.clone(), p0.clone()
        ctx.heads, ctx.rms_eps, ctx.chunk = heads, rms_eps, chunk
        steps_inputs = (q, v, vp, addr, gate, decay, mask)
        if chunk >= steps:
            out, mem_hist, p_hist = _run_forward(*steps_inputs, s_scale, init, pinit, mem, projection,
                                                 heads, rms_eps, save)
            if save:
                ctx.save_for_backward(*steps_inputs, s_scale, init, pinit, mem0, p0, mem_hist, p_hist)
            return out, mem
        # Par tranches : état au début de chacune, sans historique.
        out = v.new_empty(batch, steps, dim)
        starts_mem, starts_p = [], []
        for start in range(0, steps, chunk):
            end = min(start + chunk, steps)
            starts_mem.append(mem.clone())
            starts_p.append(projection.clone())
            out[:, start:end] = _run_forward(*(_sliced(x, start, end) for x in steps_inputs), s_scale, init, pinit,
                                             mem, projection, heads, rms_eps, False)[0]
        ctx.save_for_backward(*steps_inputs, s_scale, init, pinit, torch.stack(starts_mem), torch.stack(starts_p))
        return out, mem

    @staticmethod
    @once_differentiable  # Noyaux non différentiables : dérivée seconde refusée, pas fausse.
    def backward(ctx, d_out, d_mem):
        saved = ctx.saved_tensors
        steps_inputs, (s_scale, init, pinit) = saved[:7], saved[7:10]
        q, v, vp, addr, gate, decay, _ = steps_inputs
        steps = v.size(1)
        d_out = torch.zeros_like(v) if d_out is None else d_out.contiguous()
        d_mem_work = v.new_zeros(saved[10].shape[-3:]) if d_mem is None else d_mem.contiguous().clone()
        if ctx.chunk >= steps:
            mem0, p0, mem_hist, p_hist = saved[10:]
            d_p_work = torch.zeros_like(p0)
            d_q, d_v, d_vp, d_addr, d_gate, d_decay, d_s, d_init, d_pinit = _run_backward(
                *steps_inputs, s_scale, init, pinit, mem0, p0, mem_hist, p_hist, d_out, d_mem_work, d_p_work,
                ctx.heads, ctx.rms_eps)
        else:
            starts_mem, starts_p = saved[10:]
            d_p_work = torch.zeros_like(starts_p[0])
            grads = [torch.empty_like(x) if x is not None else None for x in (q, v, vp, addr, gate, decay)]
            d_s = v.new_zeros(v.size(0))
            d_init = d_pinit = None
            chunks = list(range(0, steps, ctx.chunk))
            for index in reversed(range(len(chunks))):
                start, end = chunks[index], min(chunks[index] + ctx.chunk, steps)
                inputs = [_sliced(x, start, end) for x in steps_inputs]
                mem0, p0 = starts_mem[index], starts_p[index]
                # Tranche refaite avec son historique, puis parcourue à rebours.
                _, mem_hist, p_hist = _run_forward(*inputs, s_scale, init, pinit, mem0.clone(), p0.clone(),
                                                   ctx.heads, ctx.rms_eps, True)
                part = _run_backward(*inputs, s_scale, init, pinit, mem0, p0, mem_hist, p_hist,
                                     d_out[:, start:end].contiguous(), d_mem_work, d_p_work, ctx.heads, ctx.rms_eps)
                for grad, value in zip(grads, part[:6]):
                    if grad is not None:
                        grad[:, start:end] = value
                d_s += part[6]
                if part[7] is not None:
                    d_init = part[7] if d_init is None else d_init + part[7]
                    d_pinit = part[8] if d_pinit is None else d_pinit + part[8]
                del mem_hist, p_hist, part  # Libérés avant l'historique de la tranche suivante.
            d_q, d_v, d_vp, d_addr, d_gate, d_decay = grads
        return (d_q, d_v, d_vp, d_addr, d_gate, d_decay, None, d_s.sum().view_as(s_scale),
                None if d_init is None else d_init.sum(0), None if d_pinit is None else d_pinit.sum(0),
                d_mem_work, d_p_work, None, None)


def memory_recurrence(q, v, vp, addr, gate, decay, mask, s_scale, init, pinit, mem0, p0, *, heads, rms_eps):
    """Récurrence complète de ``EpisodicMemoryBank`` sur CUDA (toutes les entrées en FP32).

    ``q`` [B, T, D] (requêtes normalisées par tête et mises à l'échelle), ``v`` [B, T, D] (contenus écrits),
    ``vp`` [B, T, 2D] (= v · Wᵀ), ``addr`` (softmax d'adressage), ``gate`` et ``decay`` (ou None) [B, T, M],
    ``mask`` (ou None) [B, T] uint8, ``s_scale`` scalaire, ``init`` [M, D] et ``pinit`` [M, 2D] (avec decay),
    ``mem0`` [B, M, D] et ``p0`` = mem0 · Wᵀ [B, M, 2D].
    """
    def prepared(value):
        return None if value is None else value.contiguous()
    # Triton lance sur le GPU courant : celui des tenseurs (--device cuda:1) doit l'être. Autograd règle
    # déjà le GPU de ses fils pour la passe arrière.
    with torch.cuda.device(v.device):
        return _MemoryRecurrence.apply(
            prepared(q), prepared(v), prepared(vp), prepared(addr), prepared(gate), prepared(decay), prepared(mask),
            s_scale.reshape(()).contiguous(), prepared(init), prepared(pinit), prepared(mem0), prepared(p0),
            heads, rms_eps)
