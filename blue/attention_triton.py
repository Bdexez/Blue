"""Attention d'un token sur un cache KV de capacité fixe, en Triton (CUDA) : décodage rejoué en CUDA graph.

Le cœur ``GroupedQueryAttention._decode_attend_static`` construisait le masque (validité, causalité,
fenêtre), convertissait clés et valeurs en FP32 puis enchaînait deux produits, un remplissage et un
softmax : une dizaine de noyaux par couche et par token, et une copie FP32 de tout le cache en BF16.
Ici, chaque programme lit une tranche des clés et valeurs d'une tête dans leur type, calcule le masque
et un softmax en ligne en FP32 ; une seconde passe combine les tranches quand le cache est long
(« flash-decoding »). Mêmes valeurs que le chemin PyTorch, à l'ordre des sommes près.
"""

import torch

from .triton_support import triton_device

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

BLOCK_C = 32
# Huit programmes par multiprocesseur pour lire un long cache près de la bande passante (RTX 3060 Ti, FP32, deux
# lignes de 2 048 clés : 24.5 µs pour 8.4 Mo ; 49 avec deux programmes).
PROGRAMS_PER_SM = 8
_SM_COUNT = {}


def triton_ready(q, key_buf, value_buf, valid_buf, sink_k=None, sink_v=None) -> bool:
    if not (triton_device(q) and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and key_buf.dtype == value_buf.dtype == q.dtype and q.size(-1) <= 256 and q.size(-2) == 1
            and q.stride(-1) == key_buf.stride(-1) == value_buf.stride(-1) == valid_buf.stride(-1) == 1
            and not (torch.is_grad_enabled() and q.requires_grad)):
        return False
    if sink_k is not None:
        return (sink_v is not None and sink_k.dtype == sink_v.dtype == q.dtype
                and sink_k.stride(-1) == sink_v.stride(-1) == 1)
    return True


if triton is not None:

    @triton.jit
    def _decode_attention_kernel(q_ptr, k_ptr, v_ptr, valid_ptr, start_ptr, pos_ptr,
                                 sink_k_ptr, sink_v_ptr, acc_ptr, stat_ptr,
                                 H, GROUP, C, D, CHUNK, scale,
                                 sq_b, sq_h, sk_b, sk_h, sk_c, sv_b, sv_h, sv_c, sm_b,
                                 ssk_h, ssk_c, ssv_h, ssv_c,
                                 WINDOW: tl.constexpr, SOFTCAP: tl.constexpr,
                                 NUM_SINKS: tl.constexpr, BLOCK_SINK: tl.constexpr,
                                 BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr):
        bh = tl.program_id(0)
        split = tl.program_id(1)
        splits = tl.num_programs(1)
        b = bh // H
        kv = (bh % H) // GROUP
        d = tl.arange(0, BLOCK_D)
        dmask = d < D
        q = tl.load(q_ptr + b * sq_b + (bh % H) * sq_h + d, mask=dmask, other=0.0).to(tl.float32) * scale
        position = tl.load(pos_ptr)
        start = tl.load(start_ptr)
        k_base = k_ptr + b.to(tl.int64) * sk_b + kv * sk_h
        v_base = v_ptr + b.to(tl.int64) * sv_b + kv * sv_h
        # Maximum fini : un bloc entièrement masqué ne produit ni inf - inf ni NaN.
        m = tl.full((), -1.0e30, tl.float32)
        total = tl.zeros((), tl.float32)
        acc = tl.zeros((BLOCK_D,), tl.float32)
        if NUM_SINKS > 0:
            if split == 0:
                sk_base = sink_k_ptr + kv * ssk_h
                sv_base = sink_v_ptr + kv * ssv_h
                for s0 in range(0, NUM_SINKS, BLOCK_SINK):
                    s = s0 + tl.arange(0, BLOCK_SINK)
                    smask = s < NUM_SINKS
                    sblock = smask[:, None] & dmask[None, :]
                    sk = tl.load(sk_base + s[:, None] * ssk_c + d[None, :], mask=sblock, other=0.0).to(tl.float32)
                    s_scores = tl.sum(sk * q[None, :], axis=1)
                    if SOFTCAP > 0.0:
                        z = s_scores / SOFTCAP
                        s_scores = SOFTCAP * (2.0 * tl.sigmoid(2.0 * z) - 1.0)
                    s_scores = tl.where(smask, s_scores, -1.0e30)
                    m_new = tl.maximum(m, tl.max(s_scores, axis=0))
                    alpha = tl.exp(m - m_new)
                    p = tl.where(smask, tl.exp(s_scores - m_new), 0.0)
                    sv = tl.load(sv_base + s[:, None] * ssv_c + d[None, :], mask=sblock, other=0.0).to(tl.float32)
                    total = total * alpha + tl.sum(p, axis=0)
                    acc = acc * alpha + tl.sum(p[:, None] * sv, axis=0)
                    m = m_new
        lo = split * CHUNK
        hi = tl.minimum(lo + CHUNK, C)
        for c0 in range(lo, hi, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            cmask = c < hi
            key_pos = start + c
            visible = cmask & (key_pos <= position)
            visible &= tl.load(valid_ptr + b * sm_b + c, mask=cmask, other=0) != 0
            if WINDOW > 0:
                visible &= key_pos > position - WINDOW
            block = cmask[:, None] & dmask[None, :]
            keys = tl.load(k_base + c[:, None] * sk_c + d[None, :], mask=block, other=0.0).to(tl.float32)
            scores = tl.sum(keys * q[None, :], axis=1)
            if SOFTCAP > 0.0:
                z = scores / SOFTCAP
                scores = SOFTCAP * (2.0 * tl.sigmoid(2.0 * z) - 1.0)
            scores = tl.where(visible, scores, -1.0e30)
            m_new = tl.maximum(m, tl.max(scores, axis=0))
            alpha = tl.exp(m - m_new)
            p = tl.where(visible, tl.exp(scores - m_new), 0.0)
            values = tl.load(v_base + c[:, None] * sv_c + d[None, :], mask=block, other=0.0).to(tl.float32)
            total = total * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * values, axis=0)
            m = m_new
        row = bh * splits + split
        tl.store(acc_ptr + row * D + d, acc, mask=dmask)
        tl.store(stat_ptr + row * 2, m)
        tl.store(stat_ptr + row * 2 + 1, total)

    @triton.jit
    def _combine_kernel(acc_ptr, stat_ptr, out_ptr, D, SPLITS: tl.constexpr, BLOCK_S: tl.constexpr,
                        BLOCK_D: tl.constexpr):
        bh = tl.program_id(0)
        s = tl.arange(0, BLOCK_S)
        smask = s < SPLITS
        d = tl.arange(0, BLOCK_D)
        dmask = d < D
        rows = bh * SPLITS + s
        m = tl.load(stat_ptr + rows * 2, mask=smask, other=-1.0e30)
        total = tl.load(stat_ptr + rows * 2 + 1, mask=smask, other=0.0)
        weight = tl.exp(m - tl.max(m, axis=0))
        acc = tl.load(acc_ptr + rows[:, None] * D + d[None, :], mask=smask[:, None] & dmask[None, :], other=0.0)
        numerator = tl.sum(acc * weight[:, None], axis=0)
        denominator = tl.sum(total * weight, axis=0)
        # Aucune clé visible (ligne entièrement masquée) : sortie nulle, comme nan_to_num du chemin PyTorch.
        out = tl.where(denominator > 0, numerator / tl.maximum(denominator, 1e-30), 0.0)
        tl.store(out_ptr + bh * D + d, out, mask=dmask)


def _splits(device, rows, capacity):
    sm = _SM_COUNT.get(device.index)
    if sm is None:
        sm = _SM_COUNT[device.index] = torch.cuda.get_device_properties(device).multi_processor_count
    blocks = triton.cdiv(capacity, BLOCK_C)
    return max(1, min(blocks, triton.cdiv(PROGRAMS_PER_SM * sm, rows)))


def decode_attention(q, key_buf, value_buf, valid_buf, start, positions, window, softcap=0.0,
                     sink_k=None, sink_v=None):
    """Attention de ``q`` [B, H, 1, D] sur les ``C`` entrées de ``key_buf``/``value_buf`` [B, KV, C, D] : clé ``c``
    à la position ``start + c``, visible si valide (``valid_buf`` [B, C]), non postérieure à ``positions`` (une
    position commune [1]) et dans la fenêtre, avec écrêtage doux optionnel ``softcap`` et ``sink_k``/``sink_v``
    [1, KV, S, D] toujours visibles. Renvoie [B, 1, H·D]."""
    b, heads, _, dim = q.shape
    kv_heads, capacity = key_buf.size(1), key_buf.size(2)
    rows = b * heads
    splits = _splits(q.device, rows, capacity)
    chunk = triton.cdiv(triton.cdiv(capacity, splits), BLOCK_C) * BLOCK_C
    splits = triton.cdiv(capacity, chunk)
    acc = torch.empty(rows * splits, dim, device=q.device, dtype=torch.float32)
    stats = torch.empty(rows * splits, 2, device=q.device, dtype=torch.float32)
    out = torch.empty(b, heads, dim, device=q.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(dim)
    num_sinks = 0 if sink_k is None else int(sink_k.size(2))
    block_sink = 1 if num_sinks == 0 else max(16, min(32, triton.next_power_of_2(num_sinks)))
    sk_arg = key_buf if num_sinks == 0 else sink_k
    sv_arg = value_buf if num_sinks == 0 else sink_v
    ssk_h = 0 if num_sinks == 0 else sink_k.stride(1)
    ssk_c = 0 if num_sinks == 0 else sink_k.stride(2)
    ssv_h = 0 if num_sinks == 0 else sink_v.stride(1)
    ssv_c = 0 if num_sinks == 0 else sink_v.stride(2)
    with torch.cuda.device(q.device):
        _decode_attention_kernel[(rows, splits)](
            q, key_buf, value_buf, valid_buf, start, positions, sk_arg, sv_arg, acc, stats,
            heads, heads // kv_heads, capacity, dim, chunk, dim ** -0.5,
            q.stride(0), q.stride(1), key_buf.stride(0), key_buf.stride(1), key_buf.stride(2),
            value_buf.stride(0), value_buf.stride(1), value_buf.stride(2), valid_buf.stride(0),
            ssk_h, ssk_c, ssv_h, ssv_c,
            WINDOW=int(window or 0), SOFTCAP=float(softcap),
            NUM_SINKS=num_sinks, BLOCK_SINK=block_sink,
            BLOCK_C=BLOCK_C, BLOCK_D=block_d, num_warps=2)
        _combine_kernel[(rows,)](acc, stats, out, dim, SPLITS=splits, BLOCK_S=triton.next_power_of_2(splits),
                                 BLOCK_D=block_d, num_warps=1)
    return out.to(q.dtype).view(b, 1, heads * dim)
