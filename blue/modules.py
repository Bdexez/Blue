"""Briques différentiables du modèle ; aucun poids préentraîné externe."""

from dataclasses import dataclass
import math
from typing import NamedTuple
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .config import BlueConfig
from .fsq import FiniteScalarQuantizer
from .hyper_connections import ManifoldHyperConnection
from .hyperbolic import poincare_exp0, poincare_pairwise_distance
from .decode_graphs import active_graphs
from .attention_triton import decode_attention, triton_ready as decode_attention_ready
from .moe_triton import routed_experts, triton_ready as moe_triton_ready
from .quantize import Int4Linear, Int8Linear
from .norm_triton import stable_rms_norm, triton_ready as stable_norm_triton_ready
from .swiglu_triton import swiglu, triton_ready as swiglu_triton_ready
from .sparse_attention import CompressedBlockSparseAttention
from .ragged import map_valid_rows
from .spectral import SpectralTemporalMixer
from .ssm import GatedDeltaNet
from .temporal_precision import temporal_work_dtype
from .ttt import TTTLinear
from .wavelet import HaarWaveletMixer


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, *, stable=False):
        super().__init__()
        if type(stable) is not bool:
            raise ValueError("stable doit être booléen")
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.stable = stable
        self.dyt_alpha: nn.Parameter | None = None

    def enable_dyt(self, init_alpha: float = 0.5):
        if self.dyt_alpha is None:
            self.dyt_alpha = nn.Parameter(torch.full((), float(init_alpha), device=self.weight.device, dtype=self.weight.dtype))
        else:
            with torch.no_grad():
                self.dyt_alpha.fill_(float(init_alpha))

    def forward(self, x):
        if self.dyt_alpha is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                normalized = torch.tanh(self.dyt_alpha.float() * x.float())
            return normalized.to(x.dtype) * self.weight
        if not self.stable:
            if torch.promote_types(x.dtype, self.weight.dtype) == torch.float32:
                # Cas courant (poids fp32, entrée fp32 ou précision mixte) : un seul noyau
                # fusionné, sans arrondi intermédiaire vers le dtype réduit de l'entrée.
                return F.rms_norm(x.float(), x.shape[-1:], self.weight, eps=self.eps)
            if x.dtype == self.weight.dtype:
                # Modèle entier en BF16/FP16 : le noyau fusionné calcule en FP32 et n'arrondit qu'une fois, après le
                # gain (erreur relative BF16 3.0e-3 contre 4.1e-3), en un noyau au lieu de quatre (décodage small en
                # BF16 : 61 normes par token).
                return F.rms_norm(x, x.shape[-1:], self.weight, eps=self.eps)
            normalized = F.rms_norm(x.float(), x.shape[-1:], eps=self.eps)
        elif stable_norm_triton_ready(x, self.eps):
            # Même mise à l'échelle par ligne, gain compris, en un noyau par passe au lieu d'une dizaine. Aussi
            # pour les petits tenseurs du décodage : dans les CUDA graphs, 1.9 µs contre 28 µs par norme en FP64
            # (décodage hyper 51.3 -> 43.3 ms par token) ; hors graphe, le lancement Triton coûte plus cher
            # (génération courte de hyper 167 -> 181 ms par token), mais graphes et exécution normale restent
            # identiques au bit près.
            return stable_rms_norm(x, self.weight, self.eps)
        elif x.is_cuda and x.dtype != torch.float64 and x.numel() <= 16384:
            # Sans Triton, petits tenseurs : toute valeur finie FP32/BF16/FP16 est inférieure à 3.4e38, son
            # carré (1.2e77) tient en FP64 ; un seul noyau fusionné, sans débordement. Au-delà, le FP64
            # des GPU grand public devient plus lent que la mise à l'échelle.
            normalized = F.rms_norm(x.double(), x.shape[-1:], eps=self.eps)
        else:
            # Le facteur détaché s'élimine algébriquement ; il borne les carrés
            # sans modifier le gradient, même pour des activations très grandes.
            fp32 = torch.finfo(torch.float32)
            dtype = torch.float64 if x.dtype == torch.float64 or not fp32.tiny <= self.eps <= fp32.max else torch.float32
            value = x.to(dtype=dtype)
            scale = value.detach().abs().amax(-1, keepdim=True).clamp_min(1.)
            scaled = value / scale
            normalized = scaled * torch.rsqrt(scaled.square().mean(-1, keepdim=True) + (self.eps / scale) / scale)
        return normalized.to(x.dtype) * self.weight


def _fused_swiglu(gate_up, kan_degree):
    """Noyau Triton de SwiGLU : toujours pour KAN (388 contre 518 µs dès 16 lignes) ; sans KAN, à partir
    d'un million d'activations, où le lancement Triton (environ 60 µs) devient négligeable."""
    return swiglu_triton_ready(gate_up) and (kan_degree >= 2 or gate_up.numel() >= 2 * (1 << 20))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden, *, kan_degree: int = 0):
        super().__init__()
        self.up_gate = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        self.kan_degree = kan_degree
        self.kan_coeffs: nn.Parameter | None = (
            nn.Parameter(torch.zeros(kan_degree - 1, hidden)) if kan_degree >= 2 else None
        )

    def enable_kan(self, degree: int):
        if degree < 2:
            self.kan_degree = 0
            self.kan_coeffs = None
            return
        self.kan_degree = degree
        hidden = self.down.in_features
        if self.kan_coeffs is None or self.kan_coeffs.shape != (degree - 1, hidden):
            self.kan_coeffs = nn.Parameter(
                torch.zeros((degree - 1, hidden), device=self.down.weight.device, dtype=self.down.weight.dtype)
            )
        else:
            with torch.no_grad():
                self.kan_coeffs.zero_()

    def forward(self, x):
        gate_up = self.up_gate(x)
        degree = self.kan_degree if self.kan_coeffs is not None else 0
        if _fused_swiglu(gate_up, degree):
            # Activation (et terme de Tchebychev) en un noyau par passe, recalculée en arrière.
            return self.down(swiglu(gate_up, self.kan_coeffs, degree))
        gate, up = gate_up.chunk(2, dim=-1)
        act = F.silu(gate)
        if self.kan_coeffs is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                z = torch.tanh(gate.float())
                t_prev2 = torch.ones_like(z)
                t_prev1 = z
                cheb_sum = torch.zeros_like(z)
                coeffs = self.kan_coeffs.float()
                for order in range(2, self.kan_degree + 1):
                    t_cur = 2.0 * z * t_prev1 - t_prev2
                    cheb_sum = cheb_sum + t_cur * coeffs[order - 2]
                    t_prev2, t_prev1 = t_prev1, t_cur
            act = act + cheb_sum.to(act.dtype)
        return self.down(act * up)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta, *, scaling_type="none", scaling_factor=1.0,
                 original_max_seq_len=None, max_seq_len=2048):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self.scaling_type = scaling_type
        self.scaling_factor = float(scaling_factor)
        self.original_max_seq_len = original_max_seq_len
        self.max_seq_len = max_seq_len
        self.mscale = (0.1 * math.log(self.scaling_factor) + 1.0
                       if scaling_type == "yarn" and self.scaling_factor > 1.0 else 1.0)
        self.register_buffer("inv_freq", self.frequencies(), persistent=False)
        self._tables = None

    def _phase_tables(self, offset, length, device, dtype):
        """Cosinus et sinus des positions [offset, offset + length[, mis en cache.

        Les tables croissent par puissances de deux, sont reconstruites si
        ``inv_freq`` est remplacé (chargement) et ne participent jamais au graphe.
        """
        end = offset + length
        tables = self._tables
        if (tables is None or tables[0] is not self.inv_freq or tables[1] != (device, dtype)
                or tables[2].size(0) < end):
            size = 1 << max(end - 1, 1).bit_length()
            with torch.inference_mode(False), torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                positions = torch.arange(size, device=device, dtype=torch.float32)
                phase = torch.outer(positions, self.inv_freq.to(device).float())
                cos = (phase.cos() * self.mscale).to(dtype)
                sin = (phase.sin() * self.mscale).to(dtype)
                # En FP32, la rotation s'applique aussi comme produit complexe par cos + i·sin.
                rotation = torch.complex(cos, sin) if dtype == torch.float32 else None
            tables = self._tables = (self.inv_freq, (device, dtype), cos, sin, rotation)
        return tables[2][offset:end], tables[3][offset:end]

    def __getstate__(self):
        state = super().__getstate__()
        state["_tables"] = None  # Cache dérivé : ni copié ni sérialisé.
        return state

    def frequencies(self, device=None):
        exponent = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim
        if self.scaling_type == "ntk" and self.scaling_factor > 1.0:
            power = self.head_dim / max(self.head_dim - 2, 1)
            base_theta = self.theta * (self.scaling_factor ** power)
            return 1.0 / (base_theta ** exponent)
        base = 1.0 / (self.theta ** exponent)
        if self.scaling_type == "linear" and self.scaling_factor > 1.0:
            return base / self.scaling_factor
        if self.scaling_type == "yarn" and self.scaling_factor > 1.0:
            original_len = (self.original_max_seq_len if self.original_max_seq_len is not None
                            else max(1, int(self.max_seq_len / self.scaling_factor)))
            beta_fast, beta_slow = 32.0, 1.0
            rotations = original_len * base / (2.0 * math.pi)
            ramp = ((rotations - beta_slow) / (beta_fast - beta_slow)).clamp(0.0, 1.0)
            return (base / self.scaling_factor) * (1.0 - ramp) + base * ramp
        return base

    def forward(self, x, offset=0, shift=None, *, positions=None):
        """``positions`` : positions d'un token, [1] ou une par ligne [B], lues à la place de ``offset`` (décodage
        rejoué en CUDA graph, où un décalage Python serait figé) ; les tables doivent déjà couvrir ces positions."""
        # [B, H, T, D] ; phases calculées en fp32, même en précision mixte.
        if positions is not None:
            if shift is not None:
                raise ValueError("positions et shift sont exclusifs")
            self._phase_tables(0, 1, x.device, x.dtype)  # Tables du dtype de x, déjà agrandies par l'appelant.
            _, _, cos_table, sin_table, rotation = self._tables
            if rotation is not None:
                pairs = x.reshape(*x.shape[:-1], -1, 2)
                if pairs.stride(-1) == 1 and pairs.storage_offset() % 2 == 0 and all(
                        stride % 2 == 0 for stride in pairs.stride()[:-1]):
                    rotation = rotation[positions].view(-1, 1, 1, rotation.size(-1))
                    return torch.view_as_real(torch.view_as_complex(pairs) * rotation).flatten(-2)
            # Une position commune [1] ou une par ligne [B] (padding à gauche) : [B ou 1, 1, 1, D/2].
            cos = cos_table[positions].view(-1, 1, 1, cos_table.size(-1))
            sin = sin_table[positions].view(-1, 1, 1, sin_table.size(-1))
            even, odd = x[..., 0::2], x[..., 1::2]
            return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
        if x.dtype == torch.float32:
            pairs = x.reshape(*x.shape[:-1], -1, 2)
            if pairs.stride(-1) == 1 and pairs.storage_offset() % 2 == 0 and all(
                    stride % 2 == 0 for stride in pairs.stride()[:-1]):
                # Chaque paire (pair, impair) tourne comme un nombre complexe : un seul produit
                # au lieu de six opérations élémentaires, d'un empilement et d'une copie.
                if shift is None:
                    self._phase_tables(offset, x.size(-2), x.device, x.dtype)
                    rotation = self._tables[4][offset:offset + x.size(-2)]
                else:
                    positions = (torch.arange(offset, offset + x.size(-2), device=x.device)[None]
                                 - shift[:, None]).clamp_min(0)
                    self._phase_tables(0, offset + x.size(-2), x.device, x.dtype)
                    rotation = self._tables[4][positions].unsqueeze(1)
                return torch.view_as_real(torch.view_as_complex(pairs) * rotation).flatten(-2)
        if shift is None:
            cos, sin = self._phase_tables(offset, x.size(-2), x.device, x.dtype)
        else:
            # Positions comptées depuis le premier token valide de chaque ligne (padding à gauche).
            positions = (torch.arange(offset, offset + x.size(-2), device=x.device)[None] - shift[:, None]).clamp_min(0)
            cos, sin = self._phase_tables(0, offset + x.size(-2), x.device, x.dtype)
            cos, sin = cos[positions].unsqueeze(1), sin[positions].unsqueeze(1)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class RotaryEmbedding2D(RotaryEmbedding):
    """Positions rotatives axiales 2D (hauteur et largeur) pour grille de patches."""

    def __init__(self, head_dim, theta, grid_size):
        if head_dim % 4:
            raise ValueError("RotaryEmbedding2D nécessite head_dim divisible par 4")
        self.grid_size = grid_size
        super().__init__(head_dim, theta)

    def frequencies(self, device=None):
        half = self.head_dim // 2
        exponent = torch.arange(0, half, 2, dtype=torch.float32, device=device) / half
        return 1.0 / (self.theta ** exponent)

    def forward(self, x, offset=0, shift=None):
        if shift is not None:
            raise ValueError("RotaryEmbedding2D ne prend pas de décalage de positions")
        # x: [B, H, G*G, D] ; première moitié en coordonnée verticale, seconde en horizontale.
        if offset != 0 or x.size(-2) != self.grid_size * self.grid_size:
            raise ValueError("RotaryEmbedding2D attend une grille complète de patches sans décalage")
        half = self.head_dim // 2
        with torch.autocast(device_type=x.device.type, enabled=False):
            coords = torch.arange(self.grid_size, device=x.device, dtype=torch.float32)
            rows = coords.repeat_interleave(self.grid_size)
            cols = coords.repeat(self.grid_size)
            freq = self.inv_freq.float()
            phase_y = torch.outer(rows, freq)
            phase_x = torch.outer(cols, freq)
            cos_y, sin_y = phase_y.cos().to(x.dtype), phase_y.sin().to(x.dtype)
            cos_x, sin_x = phase_x.cos().to(x.dtype), phase_x.sin().to(x.dtype)
        y_part, x_part = x[..., :half], x[..., half:]
        y_even, y_odd = y_part[..., 0::2], y_part[..., 1::2]
        x_even, x_odd = x_part[..., 0::2], x_part[..., 1::2]
        rot_y = torch.stack((y_even * cos_y - y_odd * sin_y, y_even * sin_y + y_odd * cos_y), dim=-1).flatten(-2)
        rot_x = torch.stack((x_even * cos_x - x_odd * sin_x, x_even * sin_x + x_odd * cos_x), dim=-1).flatten(-2)
        return torch.cat((rot_y, rot_x), dim=-1)


@dataclass
class LayerCache:
    key: torch.Tensor
    value: torch.Tensor
    valid: torch.Tensor
    conv_state: torch.Tensor
    start_pos: int = 0
    context_key: torch.Tensor | None = None
    context_value: torch.Tensor | None = None
    ssm_state: torch.Tensor | None = None
    ttt_state: torch.Tensor | None = None


try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:  # PyTorch sans FlexAttention : chemins denses uniquement.
    create_block_mask = flex_attention = None

# FlexAttention (noyaux Triton compilés par forme) remplace les scores [B, H, T, S] matérialisés par
# le chemin manuel (écrêtage, oubli) ou par un masque dense (puits, fenêtre, clés invalides). Réservée
# aux séquences d'au moins FLEX_MIN_LENGTH requêtes et clés : jamais au décodage, dont la longueur
# des clés change à chaque token et imposerait une compilation par pas. Options hyper, 4 couches,
# pas d'entraînement : 512 tokens 247 -> 214 ms, 1 024 tokens 294 -> 215 ms (1 600 -> 803 Mio),
# 2 048 tokens 383 -> 203 ms (2 428 -> 766 Mio). Preset small avec padding : neutre à 512 tokens,
# 152 -> 132 ms à 1 024, mais 4 % plus lent à 256, d'où le seuil.
USE_FLEX_ATTENTION = True
FLEX_MIN_LENGTH = 512
_compiled_flex = _compiled_block_mask = None


def _flex_ready(x, queries, keys, head_dim, dropout_p) -> bool:
    """``head_dim`` : dimension des requêtes et clés effectivement comparées (moitié en attention différentielle)."""
    return (USE_FLEX_ATTENTION and flex_attention is not None and x.is_cuda and dropout_p == 0.0
            and queries >= FLEX_MIN_LENGTH and keys >= FLEX_MIN_LENGTH and head_dim >= 16 and head_dim % 16 == 0
            and not torch.are_deterministic_algorithms_enabled()
            and torch.cuda.get_device_capability(x.device) >= (8, 0))


@dataclass
class _FlexPlan:
    block_mask: object
    score_mod: object


class _FlexFailure(RuntimeError):
    """Échec de FlexAttention (compilation ou exécution) : l'attention reprend par les chemins denses."""


def _flex_attend(q, k, v, plan, enable_gqa):
    global _compiled_flex
    try:
        if _compiled_flex is None:
            _compiled_flex = torch.compile(flex_attention)
        dtype = q.dtype
        with torch.cuda.device(q.device):
            return _compiled_flex(q, k.to(dtype), v.to(dtype), score_mod=plan.score_mod, block_mask=plan.block_mask,
                                  enable_gqa=enable_gqa)
    except Exception as exc:  # noqa: BLE001 - compilation à l'exécution : tout échec doit pouvoir être contourné.
        raise _FlexFailure(str(exc)) from exc


def _single_query_attention(q, k, v, attn_mask):
    """Attention d'une seule requête [B, H, 1, D] par produits directs en FP32 (têtes KV groupées), au type de q."""
    b, heads, _, dim = q.shape
    kv_heads = k.size(1)
    grouped = q.float().reshape(b, kv_heads, heads // kv_heads, dim)
    scores = torch.matmul(grouped, k.float().transpose(-2, -1)) * (dim ** -0.5)
    if attn_mask is not None:
        mask = attn_mask
        if heads != kv_heads and mask.size(1) == heads:
            mask = mask.reshape(mask.size(0), kv_heads, heads // kv_heads, mask.size(-1))
        scores = scores.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else scores + mask.float()
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return torch.matmul(probs, v.float()).reshape(b, heads, 1, v.size(-1)).to(q.dtype)


def _sdpa(q, k, v, *, attn_mask=None, is_causal=False, dropout_p=0.0,
          enable_gqa=False, softcap=0.0, forget_bias=None, flex=None):
    if flex is not None:
        return _flex_attend(q, k, v, flex, enable_gqa)
    if (softcap <= 0.0 and forget_bias is None and q.is_cuda and q.size(-2) == 1 and dropout_p == 0.0
            and not is_causal and q.size(1) % k.size(1) == 0 and not torch.is_grad_enabled()):
        # Une requête (décodage) : les noyaux d'attention, conçus pour de nombreuses requêtes, parcourent leurs
        # tuiles de clés en série (attention croisée du décodage : 9.4 µs par appel).
        return _single_query_attention(q, k, v, attn_mask)
    if softcap <= 0.0 and forget_bias is None:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal,
            dropout_p=dropout_p, enable_gqa=enable_gqa,
        )
    if enable_gqa and k.size(1) != q.size(1):
        repeats = q.size(1) // k.size(1)
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
    with torch.autocast(device_type=q.device.type, enabled=False):
        scale = 1.0 / math.sqrt(q.size(-1))
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)
        if forget_bias is not None:
            scores = scores + forget_bias
        if is_causal:
            t_q, t_k = scores.size(-2), scores.size(-1)
            causal_mask = torch.tril(torch.ones((t_q, t_k), device=q.device, dtype=torch.bool),
                                     diagonal=t_k - t_q)
            scores = scores.masked_fill(~causal_mask, -float("inf"))
        elif attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, -float("inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        if dropout_p > 0.0:
            probs = F.dropout(probs, p=dropout_p, training=True)
        out = torch.matmul(probs, v.float())
    return out.to(q.dtype)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: BlueConfig, *, causal=True, window=0, layer_index=0, grid_size=None):
        super().__init__()
        self.n_heads, self.n_kv_heads = config.n_heads, config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.causal, self.window = causal, window
        self.dropout = config.dropout
        self.differential = config.differential_attention
        self.kv_lora_rank = config.kv_lora_rank
        self.attention_sinks = config.attention_sinks if causal else 0
        self.value_residual = config.value_residual and causal
        self.qk_residual = config.qk_residual and causal
        self.attn_logit_softcap = float(config.attn_logit_softcap)
        self.dynamic_attn_scale = config.dynamic_attn_scale and causal
        self.pos_temp_base = float(max(config.sliding_window, 16))
        self.layer_index = layer_index
        self.q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)
        if self.kv_lora_rank > 0:
            self.kv_down = nn.Linear(config.d_model, self.kv_lora_rank, bias=False)
            self.kv_norm = RMSNorm(self.kv_lora_rank, config.norm_eps)
            if self.differential:
                self.nope_dim = self.head_dim // 4
                self.rope_dim = self.head_dim // 4
                self.k_up = nn.Linear(self.kv_lora_rank, self.n_heads * 2 * self.nope_dim, bias=False)
                self.k_rope = nn.Linear(config.d_model, 2 * self.rope_dim, bias=False)
                self.q_norm = RMSNorm(self.head_dim // 2, config.norm_eps)
            else:
                self.nope_dim = self.head_dim // 2
                self.rope_dim = self.head_dim // 2
                self.k_up = nn.Linear(self.kv_lora_rank, self.n_heads * self.nope_dim, bias=False)
                self.k_rope = nn.Linear(config.d_model, self.rope_dim, bias=False)
                self.q_norm = RMSNorm(self.head_dim, config.norm_eps)
            self.v_up = nn.Linear(self.kv_lora_rank, self.n_heads * self.head_dim, bias=False)
            self.k_norm = RMSNorm(self.nope_dim, config.norm_eps)
            self.k_rope_norm = RMSNorm(self.rope_dim, config.norm_eps)
            rope_dim = self.rope_dim
            diff_dim = self.head_dim // 2
        else:
            self.kv = nn.Linear(config.d_model, 2 * self.n_kv_heads * self.head_dim, bias=False)
            rope_dim = self.head_dim // 2 if self.differential else self.head_dim
            diff_dim = rope_dim
            self.q_norm = RMSNorm(rope_dim, config.norm_eps)
            self.k_norm = RMSNorm(rope_dim, config.norm_eps)
        if grid_size is not None:
            self.rope = RotaryEmbedding2D(rope_dim, config.rope_theta, grid_size)
        else:
            self.rope = RotaryEmbedding(
                rope_dim, config.rope_theta,
                scaling_type=config.rope_scaling_type,
                scaling_factor=config.rope_scaling_factor,
                original_max_seq_len=config.rope_original_max_seq_len,
                max_seq_len=config.max_seq_len,
            )
        if self.differential:
            self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_index)
            self.lambda_q1 = nn.Parameter(torch.empty(diff_dim))
            self.lambda_k1 = nn.Parameter(torch.empty(diff_dim))
            self.lambda_q2 = nn.Parameter(torch.empty(diff_dim))
            self.lambda_k2 = nn.Parameter(torch.empty(diff_dim))
            self.sub_norm = RMSNorm(self.head_dim, config.norm_eps)
            nn.init.normal_(self.lambda_q1, std=0.1)
            nn.init.normal_(self.lambda_k1, std=0.1)
            nn.init.normal_(self.lambda_q2, std=0.1)
            nn.init.normal_(self.lambda_k2, std=0.1)
        if self.attention_sinks > 0:
            sink_heads = self.n_heads if self.kv_lora_rank > 0 else self.n_kv_heads
            self.sink_k = nn.Parameter(torch.empty(1, sink_heads, self.attention_sinks, self.head_dim))
            self.sink_v = nn.Parameter(torch.empty(1, sink_heads, self.attention_sinks, self.head_dim))
        else:
            self.sink_k = self.sink_v = None
        if self.value_residual and layer_index > 0:
            if self.kv_lora_rank > 0:
                self.v_res_gate = nn.Parameter(torch.full((1, 1, 1, self.kv_lora_rank), -2.0))
            else:
                self.v_res_gate = nn.Parameter(torch.full((1, self.n_kv_heads, 1, 1), -2.0))
        else:
            self.v_res_gate = None
        if self.qk_residual and layer_index > 0:
            self.q_res_gate = nn.Parameter(torch.full((1, 1, config.d_model), -2.0))
        else:
            self.q_res_gate = None
        if causal and window == 0 and config.nsa_block_size > 0:
            nsa_key_dim = self.head_dim // 2 if self.differential else self.head_dim
            self.nsa = CompressedBlockSparseAttention(
                self.n_heads, self.head_dim, config.nsa_block_size, config.nsa_top_k,
                key_dim=nsa_key_dim,
            )
        else:
            self.nsa = None
        if self.dynamic_attn_scale:
            self.pos_temp_alpha = nn.Parameter(torch.zeros(1, self.n_heads, 1, 1))
        else:
            self.pos_temp_alpha = None
        if config.qk_norm_temperature and causal:
            self.qk_log_scale = nn.Parameter(torch.zeros(1, self.n_heads, 1, 1))
        else:
            self.qk_log_scale = None
        self.forgetting = config.forgetting_attention and causal
        if self.forgetting:
            self.forget_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
            self.forget_slopes = nn.Parameter(torch.zeros(1, self.n_heads, 1, 1))
        else:
            self.forget_proj = self.forget_slopes = None
        if config.gated_value_attention and causal:
            gate_rank = max(8, config.d_model // 4)
            self.v_out_down = nn.Linear(config.d_model, gate_rank, bias=False)
            self.v_out_up = nn.Linear(gate_rank, config.d_model, bias=True)
        else:
            self.v_out_down = self.v_out_up = None
        if config.talking_heads and causal:
            self.head_mix = nn.Linear(self.n_heads, self.n_heads, bias=False)
        else:
            self.head_mix = None
        if config.head_confidence_gate and causal:
            self.head_gate_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
        else:
            self.head_gate_proj = None
        self.reset_sink_parameters()

    def reset_sink_parameters(self):
        if self.sink_k is not None:
            with torch.no_grad():
                nn.init.normal_(self.sink_k, std=0.02)
                nn.init.zeros_(self.sink_v)
        if self.v_res_gate is not None:
            with torch.no_grad():
                self.v_res_gate.fill_(-2.0)
        if self.q_res_gate is not None:
            with torch.no_grad():
                self.q_res_gate.fill_(-2.0)
        if self.pos_temp_alpha is not None:
            with torch.no_grad():
                self.pos_temp_alpha.zero_()
        if self.qk_log_scale is not None:
            with torch.no_grad():
                self.qk_log_scale.zero_()
        if self.forget_proj is not None:
            with torch.no_grad():
                self.forget_proj.bias.fill_(-1.0)
                idx = torch.arange(1, self.n_heads + 1, dtype=torch.float32, device=self.forget_slopes.device)
                slopes = 2.0 ** (-4.0 * idx / self.n_heads)
                self.forget_slopes.copy_(torch.log(torch.expm1(slopes)).view(1, self.n_heads, 1, 1))
        if self.v_out_up is not None:
            with torch.no_grad():
                self.v_out_up.bias.fill_(2.0)
        if self.head_mix is not None:
            with torch.no_grad():
                self.head_mix.weight.zero_()
        if self.head_gate_proj is not None:
            with torch.no_grad():
                self.head_gate_proj.weight.zero_()
                self.head_gate_proj.bias.zero_()
        if self.nsa is not None:
            self.nsa.reset_nsa_parameters()

    def _plain_decode(self) -> bool:
        """Attention à requêtes groupées compatible avec les caches KV fixes et les graphes de pas entier."""
        return (self.causal and self.kv_lora_rank == 0 and not self.differential
                and not self.forgetting and self.nsa is None
                and type(self.rope) is RotaryEmbedding)

    def _decode_project(self, x, positions, *tables, v0=None, q0=None):
        """q, k, v d'un token : projections, normes, RoPE, résidus ResFormer et échelles à ``positions`` (tenseur).

        Mêmes opérations que ``forward`` ; la rotation est lue dans les tables RoPE (``tables`` : entrées fixes
        des graphes) par un indice tenseur plutôt que par une tranche, pour être rejouée à chaque position.
        """
        b = x.size(0)
        q_proj = self.q(x)
        v_first = q_first = None
        if self.qk_residual:
            if self.layer_index == 0:
                q_first = q_proj
            elif q0 is not None and self.q_res_gate is not None:
                lam_q = torch.sigmoid(self.q_res_gate).to(q_proj.dtype)
                q_proj = (1.0 - lam_q) * q_proj + lam_q * q0.to(q_proj.dtype)
        q = q_proj.view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).view(b, 1, 2, self.n_kv_heads, self.head_dim).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        if self.value_residual:
            if self.layer_index == 0:
                v_first = v
            elif v0 is not None and self.v_res_gate is not None:
                lam_v = torch.sigmoid(self.v_res_gate).to(v.dtype)
                v = (1.0 - lam_v) * v + lam_v * v0.to(v.dtype)
        # Positions lues dans les tables par un indice tenseur (une commune [1] ou une par ligne [B]) : mêmes
        # opérations que ``forward`` (produit complexe en FP32, cos/sin en précision réduite).
        q = self.rope(self.q_norm(q), positions=positions)
        if self.qk_log_scale is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                qk_mult = torch.exp(self.qk_log_scale.float().clamp(-2.0, 2.5))
            q = q * qk_mult.to(q.dtype)
        if self.pos_temp_alpha is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                pos = positions.to(torch.float32).view(-1, 1, 1, 1)
                pos_log = torch.log1p(pos / self.pos_temp_base)
                alpha = F.softplus(self.pos_temp_alpha.float()) - math.log(2.0)
                q_scale = (1.0 + alpha * pos_log).clamp(0.25, 4.0)
            q = q * q_scale.to(q.dtype)
        return q, self.rope(self.k_norm(k), positions=positions), v, v_first, q_first

    def _decode_attend(self, q, k, v, valid, cache, offset, use_cache, *, project=True):
        """Suite de ``forward`` pour un token sur le chemin rapide : cache, masque de fenêtre, SDPA, sortie
        (avant projection de sortie si ``project`` est faux : elle est alors rejouée dans le graphe suivant)."""
        b = q.size(0)
        cache_k = torch.cat((cache.key, k), -2)
        cache_v = torch.cat((cache.value, v), -2)
        key_valid = torch.cat((cache.valid, valid), -1)
        seq_k = cache_k.size(-2)
        start_pos = cache.start_pos
        mask = None
        if self.window and offset - start_pos >= self.window:
            key_pos = torch.arange(start_pos, start_pos + seq_k, device=q.device)
            query_pos = torch.arange(offset, offset + 1, device=q.device)
            allowed = (key_pos[None, :] <= query_pos[:, None]) & (key_pos[None, :] > query_pos[:, None] - self.window)
            mask = allowed[None, None, :, :] & key_valid[:, None, None, :]
        y = _sdpa(q, cache_k, cache_v, attn_mask=mask, is_causal=False, dropout_p=0.0,
                  enable_gqa=self.n_heads != self.n_kv_heads, softcap=self.attn_logit_softcap)
        y = y.transpose(1, 2).contiguous().view(b, 1, -1)
        if use_cache and self.window and seq_k > self.window - 1:
            begin = seq_k - (self.window - 1)
            cache_k, cache_v = cache_k[:, :, begin:].clone(), cache_v[:, :, begin:].clone()
            key_valid = key_valid[:, begin:].clone()
        if project:
            y = self.out(y) * valid.unsqueeze(-1)
        return y, (cache_k, cache_v, key_valid, None, None)

    def _decode_attend_static(self, q, k, v, valid, positions, key_buf, value_buf, valid_buf, start):
        """Cœur de l'attention d'un token sur un cache de capacité fixe (rejoué en graphe) : écriture du token à
        l'indice ``positions - start`` (idempotente), puis attention masquée sur toute la capacité."""
        b = q.size(0)
        index = positions - start
        key_buf.index_copy_(2, index, k)
        value_buf.index_copy_(2, index, v)
        valid_buf.index_copy_(1, index, valid)
        if self.sink_k is not None:
            sink_k = self.k_norm(self.sink_k.to(q.dtype)).contiguous()
            sink_v = self.sink_v.to(q.dtype).contiguous()
        else:
            sink_k = sink_v = None
        if decode_attention_ready(q, key_buf, value_buf, valid_buf, sink_k=sink_k, sink_v=sink_v):
            # Un noyau Triton : masque, puits d'attention, écrêtage doux, softmax en ligne en FP32 et lecture
            # des clés et valeurs dans leur type, par tranches combinées pour un long cache (« flash-decoding »).
            return (decode_attention(q, key_buf, value_buf, valid_buf, start, positions, self.window,
                                     softcap=self.attn_logit_softcap, sink_k=sink_k, sink_v=sink_v),)
        key_pos = start + torch.arange(key_buf.size(2), device=q.device)
        visible = key_pos <= positions
        if self.window:
            visible = visible & (key_pos > positions - self.window)
        mask = valid_buf[:, None, None, :] & visible[None, None, None, :]
        # Une requête : produits directs, par tête KV (groupes de requêtes), plutôt qu'un noyau d'attention
        # conçu pour de nombreuses requêtes (44.8 µs pour 319 clés).
        # En FP32, comme les noyaux d'attention en interne, puis au type de q.
        kv_heads = key_buf.size(1)
        keys_f = key_buf.float()
        vals_f = value_buf.float()
        if sink_k is not None:
            keys_f = torch.cat((sink_k.float().expand(b, -1, -1, -1), keys_f), dim=-2)
            vals_f = torch.cat((sink_v.float().expand(b, -1, -1, -1), vals_f), dim=-2)
            sink_mask = torch.ones((b, 1, 1, self.attention_sinks), dtype=torch.bool, device=q.device)
            mask = torch.cat((sink_mask, mask), dim=-1)
        grouped = q.float().reshape(b, kv_heads, -1, q.size(-1))
        scores = torch.matmul(grouped, keys_f.transpose(-2, -1)) * (q.size(-1) ** -0.5)
        if self.attn_logit_softcap > 0.0:
            scores = self.attn_logit_softcap * torch.tanh(scores / self.attn_logit_softcap)
        scores = scores.masked_fill(~mask, -torch.inf)
        y = torch.matmul(torch.softmax(scores, dim=-1), vals_f).to(q.dtype)
        return (y.reshape(b, -1, 1, y.size(-1)).transpose(1, 2).reshape(b, 1, -1),)

    def _flex_plan(self, x, key_valid, t, seq_k, offset, start_pos):
        """Masque par blocs et modification des scores équivalents au masque dense et au biais d'oubli."""
        sinks, window, causal, cap = self.attention_sinks, self.window, self.causal, self.attn_logit_softcap
        # Puits en tête, toujours visibles : indexer la validité par k_index, sans indice négatif
        # (k_index - sinks) que l'abaissement d'Inductor ne sait pas comparer.
        valid_keys = F.pad(key_valid, (sinks, 0), value=True) if sinks else key_valid

        def mask_mod(b, h, q_index, k_index):
            key_pos, query_pos = start_pos + k_index - sinks, offset + q_index
            allowed = valid_keys[b, k_index]
            if causal:
                allowed = allowed & (key_pos <= query_pos)
            if window:
                allowed = allowed & (key_pos > query_pos - window)
            return (allowed | (k_index < sinks)) if sinks else allowed

        global _compiled_block_mask
        try:
            if _compiled_block_mask is None:
                _compiled_block_mask = torch.compile(create_block_mask)
            block_mask = _compiled_block_mask(mask_mod, B=x.size(0), H=None, Q_LEN=t, KV_LEN=seq_k + sinks,
                                              device=x.device)
        except Exception as exc:  # noqa: BLE001 - voir _flex_attend.
            raise _FlexFailure(str(exc)) from exc
        rate = None
        if self.forgetting:
            with torch.autocast(device_type=x.device.type, enabled=False):
                gate = torch.sigmoid(self.forget_proj(x).float()).transpose(1, 2)  # [B, H, T]
                slope = F.softplus(self.forget_slopes.float()).view(1, -1, 1)
                # Produit précalculé : une pente par tête capturée avec gradient recevrait une addition
                # atomique par score (passe arrière 39 au lieu de 8 ms pour 2 048 tokens et 8 têtes).
                rate = (gate * slope).contiguous()
        if cap <= 0.0 and rate is None:
            return _FlexPlan(block_mask, None)

        def score_mod(score, b, h, q_index, k_index):
            if cap > 0.0:
                score = cap * torch.tanh(score / cap)
            if rate is not None:
                distance = ((offset + q_index) - (start_pos + k_index - sinks)).clamp(min=0)
                bias = rate[b, h, q_index] * torch.log1p(distance.to(torch.float32))
                if sinks:
                    bias = torch.where(k_index < sinks, 0.0, bias)
                score = score - bias
            return score

        return _FlexPlan(block_mask, score_mod)

    def _compute_differential_lambda(self, device, dtype):
        with torch.autocast(device_type=device.type, enabled=False):
            dot1 = (self.lambda_q1.float() * self.lambda_k1.float()).sum().clamp(-10.0, 10.0)
            dot2 = (self.lambda_q2.float() * self.lambda_k2.float()).sum().clamp(-10.0, 10.0)
            return (dot1.exp() - dot2.exp() + self.lambda_init).to(dtype)

    def forward(self, *args, **kwargs):
        global USE_FLEX_ATTENTION
        try:
            return self._forward(*args, **kwargs)
        except _FlexFailure as exc:
            # Compilation ou exécution de FlexAttention impossible ici : chemins denses pour la suite.
            USE_FLEX_ATTENTION = False
            warnings.warn(f"FlexAttention indisponible, attention dense utilisée : {exc}", RuntimeWarning)
            return self._forward(*args, **kwargs)

    def _project(self, x, offset, position_shift, v0, q0, positions=None):
        """Projections, normes, RoPE et échelles des requêtes, et entrées du cache pour les pas de ``x`` :
        (q, q1, q2, clés, valeurs, v_first, q_first), q1 et q2 pour l'attention différentielle."""
        b, t, _ = x.shape
        v_first = q_first = None
        q = q1 = q2 = None

        def rope(values, start):
            if positions is None:
                return self.rope(values, start, position_shift)
            return self.rope(values, start, position_shift, positions=positions)

        q_proj = self.q(x)
        if self.qk_residual:
            if self.layer_index == 0:
                q_first = q_proj
            elif q0 is not None and self.q_res_gate is not None:
                lam_q = torch.sigmoid(self.q_res_gate).to(q_proj.dtype)
                q_proj = (1.0 - lam_q) * q_proj + lam_q * q0.to(q_proj.dtype)
        if self.kv_lora_rank > 0:
            c_kv = self.kv_norm(self.kv_down(x)).unsqueeze(1)
            if self.value_residual:
                if self.layer_index == 0:
                    v_first = c_kv
                elif v0 is not None and self.v_res_gate is not None:
                    lam_v = torch.sigmoid(self.v_res_gate).to(c_kv.dtype)
                    c_kv = (1.0 - lam_v) * c_kv + lam_v * v0.to(c_kv.dtype)
            if self.differential:
                sub = self.head_dim // 2
                q1, q2 = q_proj.view(b, t, self.n_heads, 2, sub).unbind(3)
                q1 = self.q_norm(q1.transpose(1, 2))
                q2 = self.q_norm(q2.transpose(1, 2))
                q1 = torch.cat((q1[..., :self.nope_dim], rope(q1[..., self.nope_dim:], offset)), dim=-1)
                q2 = torch.cat((q2[..., :self.nope_dim], rope(q2[..., self.nope_dim:], offset)), dim=-1)
                kr1, kr2 = self.k_rope(x).view(b, t, 2, self.rope_dim).unbind(2)
                kr1 = rope(self.k_rope_norm(kr1.unsqueeze(1)), offset)
                kr2 = rope(self.k_rope_norm(kr2.unsqueeze(1)), offset)
                k_rope = torch.cat((kr1, kr2), dim=-1)
            else:
                q = self.q_norm(q_proj.view(b, t, self.n_heads, self.head_dim).transpose(1, 2))
                q = torch.cat((q[..., :self.nope_dim], rope(q[..., self.nope_dim:], offset)), dim=-1)
                k_rope = rope(self.k_rope_norm(self.k_rope(x).unsqueeze(1)), offset)
            cache_k, cache_v = c_kv, k_rope
        elif self.differential:
            sub = self.head_dim // 2
            q1, q2 = q_proj.view(b, t, self.n_heads, 2, sub).unbind(3)
            q1 = rope(self.q_norm(q1.transpose(1, 2)), offset)
            q2 = rope(self.q_norm(q2.transpose(1, 2)), offset)
            k, v = self.kv(x).view(b, t, 2, self.n_kv_heads, self.head_dim).unbind(2)
            k1, k2 = k.view(b, t, self.n_kv_heads, 2, sub).unbind(3)
            k1 = rope(self.k_norm(k1.transpose(1, 2)), offset)
            k2 = rope(self.k_norm(k2.transpose(1, 2)), offset)
            v_cur = v.transpose(1, 2)
            if self.value_residual:
                if self.layer_index == 0:
                    v_first = v_cur
                elif v0 is not None and self.v_res_gate is not None:
                    lam_v = torch.sigmoid(self.v_res_gate).to(v_cur.dtype)
                    v_cur = (1.0 - lam_v) * v_cur + lam_v * v0.to(v_cur.dtype)
            cache_k, cache_v = torch.cat((k1, k2), dim=-1), v_cur
        else:
            q = q_proj.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            k, v = self.kv(x).view(b, t, 2, self.n_kv_heads, self.head_dim).unbind(2)
            k, v = k.transpose(1, 2), v.transpose(1, 2)
            if self.value_residual:
                if self.layer_index == 0:
                    v_first = v
                elif v0 is not None and self.v_res_gate is not None:
                    lam_v = torch.sigmoid(self.v_res_gate).to(v.dtype)
                    v = (1.0 - lam_v) * v + lam_v * v0.to(v.dtype)
            q = rope(self.q_norm(q), offset)
            cache_k, cache_v = rope(self.k_norm(k), offset), v

        if self.qk_log_scale is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                qk_mult = torch.exp(self.qk_log_scale.float().clamp(-2.0, 2.5))
            if self.differential:
                q1 = q1 * qk_mult.to(q1.dtype)
                q2 = q2 * qk_mult.to(q2.dtype)
            else:
                q = q * qk_mult.to(q.dtype)

        if self.pos_temp_alpha is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                pos = (torch.arange(offset, offset + t, device=x.device, dtype=torch.float32) if positions is None
                       else positions.to(torch.float32))
                if positions is not None:
                    pos = pos.view(-1, 1, t, 1)  # Une position commune ou une par ligne.
                elif position_shift is None:
                    pos = pos.view(1, 1, t, 1)
                else:
                    pos = (pos[None] - position_shift[:, None]).clamp_min(0).view(b, 1, t, 1)
                pos_log = torch.log1p(pos / self.pos_temp_base)
                alpha = F.softplus(self.pos_temp_alpha.float()) - math.log(2.0)
                q_scale = (1.0 + alpha * pos_log).clamp(0.25, 4.0)
            if self.differential:
                q1 = q1 * q_scale.to(q1.dtype)
                q2 = q2 * q_scale.to(q2.dtype)
            else:
                q = q * q_scale.to(q.dtype)

        return q, q1, q2, cache_k, cache_v, v_first, q_first

    def _project_graphed(self, x, positions, v0, q0, *tables):
        """``_project`` d'un pas de décodage, positions lues dans un tenseur (tables RoPE en entrées fixes)."""
        return self._project(x, 0, None, v0, q0, positions=positions)

    def _finish(self, y, x, valid):
        """Portes par tête, mélange des têtes, porte de sortie et projection de sortie."""
        b, t, _ = x.shape
        if self.head_gate_proj is not None:
            h_conf = (2.0 * torch.sigmoid(self.head_gate_proj(x))).transpose(1, 2).unsqueeze(-1)
            y = y * h_conf.to(y.dtype)
        if self.head_mix is not None:
            y = y + self.head_mix(y.transpose(1, 3)).transpose(1, 3)
        y = y.transpose(1, 2).contiguous().view(b, t, -1)
        if self.v_out_down is not None:
            gate = torch.sigmoid(self.v_out_up(F.silu(self.v_out_down(x))))
            y = y * gate.to(y.dtype)
        return (self.out(y) * valid.unsqueeze(-1),)

    def _finish_flat(self, y, x, valid):
        """Comme ``_finish``, depuis ``y`` déjà aplati [B, 1, H·D] (chemin rapide du décodage)."""
        if self.head_gate_proj is not None or self.head_mix is not None:
            b, t, _ = x.shape
            return self._finish(y.view(b, t, self.n_heads, self.head_dim).transpose(1, 2), x, valid)[0]
        if self.v_out_down is not None:
            gate = torch.sigmoid(self.v_out_up(F.silu(self.v_out_down(x))))
            y = y * gate.to(y.dtype)
        return self.out(y) * valid.unsqueeze(-1)

    def _forward(self, x, valid, *, offset=0, cache=None, use_cache=False, v0=None, q0=None, dense=None,
                 position_shift=None, graph_slot=None):
        b, t, _ = x.shape
        graphs = active_graphs()
        if (graphs is not None and cache is not None and t == 1
                and not torch.is_autocast_enabled(x.device.type)):
            # Décodage : projections et sortie, de formes fixes, rejouées en CUDA graphs (positions RoPE lues
            # dans un tenseur) ; cache, masques et attention, de taille variable, exécutés normalement.
            # Tables agrandies par doublement : chaque agrandissement (nouvelle adresse) provoque une nouvelle
            # capture, sans mémoire supplémentaire durable (mémoire commune des graphes). Les dimensionner d'emblée
            # à max_seq_len coûterait des tables entières par couche (titan : environ 640 Mio).
            self.rope._phase_tables(0, offset + 1, x.device, x.dtype)
            positions = torch.full((1,), offset, device=x.device, dtype=torch.long)
            if position_shift is not None:
                # Padding à gauche : positions comptées depuis le premier token valide de chaque ligne.
                positions = (positions - position_shift).clamp_min(0)
            q, q1, q2, cache_k, cache_v, v_first, q_first = graphs.run(
                (id(self), graph_slot, "project"), self._project_graphed, (x, positions, v0, q0),
                self.rope._tables[2:])
        else:
            graphs = None
            q, q1, q2, cache_k, cache_v, v_first, q_first = self._project(x, offset, position_shift, v0, q0)

        if cache is not None:
            cache_k = torch.cat((cache.key, cache_k), -2)
            cache_v = torch.cat((cache.value, cache_v), -2)
            key_valid = torch.cat((cache.valid, valid), -1)
        else:
            key_valid = valid

        seq_k = cache_k.size(-2)
        start_pos = 0 if cache is None else cache.start_pos
        # Les positions RoPE restent absolues après l'éviction des anciennes clés.
        inside_window = not self.window or offset + t - 1 - start_pos < self.window
        mask, is_causal, forget_bias, flex = None, False, None, None
        # dense : indication calculée une fois par passe que toutes les clés sont valides.
        all_valid = bool(key_valid.all()) if dense is None else dense
        plain = (self.attention_sinks == 0 and not self.forgetting and all_valid and inside_window
                 and (not self.causal or t == 1 or offset == 0))
        if ((not plain or self.attn_logit_softcap > 0.0)
                and _flex_ready(x, t, seq_k, self.head_dim // 2 if self.differential else self.head_dim,
                                self.dropout if self.training else 0.0)):
            flex = self._flex_plan(x, key_valid, t, seq_k, offset, start_pos)
        elif plain:
            is_causal = self.causal and t > 1
        else:
            key_pos = torch.arange(start_pos, start_pos + seq_k, device=x.device)
            query_pos = torch.arange(offset, offset + t, device=x.device)
            allowed = torch.ones(t, seq_k, dtype=torch.bool, device=x.device)
            if self.causal:
                allowed = key_pos[None, :] <= query_pos[:, None]
            if self.window:
                allowed = allowed & (key_pos[None, :] > query_pos[:, None] - self.window)
            mask = allowed[None, None, :, :] & key_valid[:, None, None, :]
            if self.attention_sinks > 0:
                sink_mask = torch.ones((b, 1, t, self.attention_sinks), dtype=torch.bool, device=x.device)
                mask = torch.cat((sink_mask, mask), dim=-1)
            if self.forgetting:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    dist_log = torch.log1p((query_pos[:, None] - key_pos[None, :]).clamp_min(0).float())
                    gate = torch.sigmoid(self.forget_proj(x).float()).transpose(1, 2).unsqueeze(-1)
                    slope = F.softplus(self.forget_slopes.float())
                    forget_bias = -(gate * slope * dist_log[None, None, :, :])
                    if self.attention_sinks > 0:
                        forget_bias = F.pad(forget_bias, (self.attention_sinks, 0), value=0.0)

        dropout_p = self.dropout if self.training else 0.0
        sc = self.attn_logit_softcap
        if self.kv_lora_rank > 0:
            latent = cache_k.squeeze(1)
            v_attn = self.v_up(latent).view(b, seq_k, self.n_heads, self.head_dim).transpose(1, 2)
            if self.sink_v is not None:
                v_attn = torch.cat((self.sink_v.to(v_attn.dtype).expand(b, -1, -1, -1), v_attn), dim=-2)
            if self.differential:
                kn1, kn2 = self.k_up(latent).view(b, seq_k, self.n_heads, 2, self.nope_dim).unbind(3)
                kn1 = self.k_norm(kn1.transpose(1, 2))
                kn2 = self.k_norm(kn2.transpose(1, 2))
                kr1_all, kr2_all = cache_v.expand(b, self.n_heads, seq_k, 2 * self.rope_dim).chunk(2, dim=-1)
                k1_all = torch.cat((kn1, kr1_all), dim=-1)
                k2_all = torch.cat((kn2, kr2_all), dim=-1)
                k_nsa_src, v_nsa_src, q_nsa_src = k1_all, v_attn[:, :, self.attention_sinks:] if self.sink_v is not None else v_attn, q1
                if self.sink_k is not None:
                    sk1, sk2 = self.sink_k.to(k1_all.dtype).expand(b, -1, -1, -1).chunk(2, dim=-1)
                    k1_all = torch.cat((sk1, k1_all), dim=-2)
                    k2_all = torch.cat((sk2, k2_all), dim=-2)
                a1 = _sdpa(q1, k1_all, v_attn, attn_mask=mask, is_causal=is_causal, dropout_p=dropout_p, softcap=sc, forget_bias=forget_bias, flex=flex)
                a2 = _sdpa(q2, k2_all, v_attn, attn_mask=mask, is_causal=is_causal, dropout_p=dropout_p, softcap=sc, forget_bias=forget_bias, flex=flex)
                lam = self._compute_differential_lambda(x.device, a1.dtype)
                y = self.sub_norm(a1 - lam * a2) * (1.0 - self.lambda_init)
            else:
                k_nope = self.k_norm(self.k_up(latent).view(b, seq_k, self.n_heads, self.nope_dim).transpose(1, 2))
                k_attn = torch.cat((k_nope, cache_v.expand(b, self.n_heads, seq_k, self.rope_dim)), dim=-1)
                k_nsa_src, v_nsa_src, q_nsa_src = k_attn, v_attn[:, :, self.attention_sinks:] if self.sink_v is not None else v_attn, q
                if self.sink_k is not None:
                    k_attn = torch.cat((self.sink_k.to(k_attn.dtype).expand(b, -1, -1, -1), k_attn), dim=-2)
                y = _sdpa(q, k_attn, v_attn, attn_mask=mask, is_causal=is_causal, dropout_p=dropout_p, softcap=sc, forget_bias=forget_bias, flex=flex)
        else:
            gqa = self.n_heads != self.n_kv_heads
            v_attn = cache_v
            if self.sink_v is not None:
                v_attn = torch.cat((self.sink_v.to(v_attn.dtype).expand(b, -1, -1, -1), v_attn), dim=-2)
            if self.differential:
                k1_all, k2_all = cache_k.chunk(2, dim=-1)
                k_nsa_src, v_nsa_src, q_nsa_src = k1_all, cache_v, q1
                if self.sink_k is not None:
                    sk1, sk2 = self.sink_k.to(k1_all.dtype).expand(b, -1, -1, -1).chunk(2, dim=-1)
                    k1_all = torch.cat((self.k_norm(sk1), k1_all), dim=-2)
                    k2_all = torch.cat((self.k_norm(sk2), k2_all), dim=-2)
                a1 = _sdpa(
                    q1, k1_all, v_attn, attn_mask=mask, is_causal=is_causal,
                    dropout_p=dropout_p, enable_gqa=gqa, softcap=sc, forget_bias=forget_bias, flex=flex,
                )
                a2 = _sdpa(
                    q2, k2_all, v_attn, attn_mask=mask, is_causal=is_causal,
                    dropout_p=dropout_p, enable_gqa=gqa, softcap=sc, forget_bias=forget_bias, flex=flex,
                )
                lam = self._compute_differential_lambda(x.device, a1.dtype)
                y = self.sub_norm(a1 - lam * a2) * (1.0 - self.lambda_init)
            else:
                k_attn = cache_k
                k_nsa_src, v_nsa_src, q_nsa_src = k_attn, cache_v, q
                if self.sink_k is not None:
                    k_attn = torch.cat((self.k_norm(self.sink_k.to(k_attn.dtype).expand(b, -1, -1, -1)), k_attn), dim=-2)
                y = _sdpa(
                    q, k_attn, v_attn, attn_mask=mask, is_causal=is_causal,
                    dropout_p=dropout_p, enable_gqa=gqa, softcap=sc, forget_bias=forget_bias, flex=flex,
                )
        if self.nsa is not None:
            y = y + self.nsa(q_nsa_src, k_nsa_src, v_nsa_src, key_valid, offset=offset, start_pos=start_pos,
                             shift=position_shift)
        if graphs is not None:
            out = graphs.run((id(self), graph_slot, "finish"), self._finish, (y, x, valid), ())[0]
        else:
            out = self._finish(y, x, valid)[0]
        if use_cache and self.window and seq_k > self.window - 1:
            begin = seq_k - (self.window - 1)
            # clone libère réellement le stockage du préremplissage, même avec B=H=1.
            cache_k, cache_v = cache_k[:, :, begin:].clone(), cache_v[:, :, begin:].clone()
            key_valid = key_valid[:, begin:].clone()
        return out, (cache_k, cache_v, key_valid, v_first, q_first)


class CrossAttention(nn.Module):
    def __init__(self, config, *, layer_index=0):
        super().__init__()
        self.heads, self.head_dim = config.n_heads, config.d_model // config.n_heads
        self.differential = config.cross_differential_attention
        self.kv_lora_rank = config.cross_kv_lora_rank
        self.q = nn.Linear(config.d_model, config.d_model, bias=False)
        if self.kv_lora_rank > 0:
            self.kv_down = nn.Linear(config.d_model, self.kv_lora_rank, bias=False)
            self.kv_norm = RMSNorm(self.kv_lora_rank, config.norm_eps)
            self.k_up = nn.Linear(self.kv_lora_rank, config.d_model, bias=False)
            self.v_up = nn.Linear(self.kv_lora_rank, config.d_model, bias=False)
        else:
            self.kv = nn.Linear(config.d_model, 2 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)
        norm_dim = self.head_dim // 2 if self.differential else self.head_dim
        self.q_norm = RMSNorm(norm_dim, config.norm_eps)
        self.k_norm = RMSNorm(norm_dim, config.norm_eps)
        self.qk_log_scale = (
            nn.Parameter(torch.zeros(1, self.heads, 1, 1))
            if config.cross_qk_temperature else None
        )
        self.logit_softcap = float(config.cross_logit_softcap)
        if config.cross_head_gating:
            self.head_gate_proj = nn.Linear(config.d_model, self.heads, bias=True)
            self.head_mix = nn.Linear(self.heads, self.heads, bias=False)
        else:
            self.head_gate_proj = self.head_mix = None
        self.dropout = config.dropout
        if self.differential:
            self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_index)
            self.lambda_q1 = nn.Parameter(torch.empty(norm_dim))
            self.lambda_k1 = nn.Parameter(torch.empty(norm_dim))
            self.lambda_q2 = nn.Parameter(torch.empty(norm_dim))
            self.lambda_k2 = nn.Parameter(torch.empty(norm_dim))
            self.sub_norm = RMSNorm(self.head_dim, config.norm_eps)
            nn.init.normal_(self.lambda_q1, std=0.1)
            nn.init.normal_(self.lambda_k1, std=0.1)
            nn.init.normal_(self.lambda_q2, std=0.1)
            nn.init.normal_(self.lambda_k2, std=0.1)
        self.reset_cross_parameters()

    def reset_cross_parameters(self):
        if self.qk_log_scale is not None:
            with torch.no_grad():
                self.qk_log_scale.zero_()
        if self.head_gate_proj is not None:
            with torch.no_grad():
                self.head_gate_proj.weight.zero_()
                self.head_gate_proj.bias.zero_()
        if self.head_mix is not None:
            with torch.no_grad():
                self.head_mix.weight.zero_()

    def _format_k(self, k: torch.Tensor) -> torch.Tensor:
        if self.differential:
            b = k.size(0)
            sub = self.head_dim // 2
            k1, k2 = k.view(b, -1, self.heads, 2, sub).unbind(3)
            k1 = self.k_norm(k1.transpose(1, 2))
            k2 = self.k_norm(k2.transpose(1, 2))
            return torch.cat((k1, k2), dim=-1)
        return self.k_norm(k.transpose(1, 2))

    def project_context(self, context):
        if self.kv_lora_rank > 0:
            return self.kv_norm(self.kv_down(context)), None
        b = context.size(0)
        k, v = self.kv(context).view(b, -1, 2, self.heads, self.head_dim).unbind(2)
        return self._format_k(k), v.transpose(1, 2)

    def forward(self, queries, context=None, valid=None, *, projected=None):
        b, t, d = queries.shape
        proj = self.project_context(context) if projected is None else projected
        if self.kv_lora_rank > 0:
            c_kv = proj[0]
            k = self._format_k(self.k_up(c_kv).view(b, -1, self.heads, self.head_dim))
            v = self.v_up(c_kv).view(b, -1, self.heads, self.head_dim).transpose(1, 2)
        else:
            k, v = proj
        mask = None if valid is None else valid[:, None, None, :]
        dropout_p = self.dropout if self.training else 0.0
        if self.differential:
            sub = self.head_dim // 2
            q1, q2 = self.q(queries).view(b, t, self.heads, 2, sub).unbind(3)
            q1 = self.q_norm(q1.transpose(1, 2))
            q2 = self.q_norm(q2.transpose(1, 2))
            if self.qk_log_scale is not None:
                with torch.autocast(device_type=queries.device.type, enabled=False):
                    qk_mult = torch.exp(self.qk_log_scale.float().clamp(-2.0, 2.5))
                q1 = q1 * qk_mult.to(q1.dtype)
                q2 = q2 * qk_mult.to(q2.dtype)
            k1, k2 = k.chunk(2, dim=-1)
            a1 = _sdpa(q1, k1, v, attn_mask=mask, dropout_p=dropout_p, softcap=self.logit_softcap)
            a2 = _sdpa(q2, k2, v, attn_mask=mask, dropout_p=dropout_p, softcap=self.logit_softcap)
            with torch.autocast(device_type=queries.device.type, enabled=False):
                dot1 = (self.lambda_q1.float() * self.lambda_k1.float()).sum().clamp(-10.0, 10.0)
                dot2 = (self.lambda_q2.float() * self.lambda_k2.float()).sum().clamp(-10.0, 10.0)
                lam = (dot1.exp() - dot2.exp() + self.lambda_init).to(a1.dtype)
            y = self.sub_norm(a1 - lam * a2) * (1.0 - self.lambda_init)
        else:
            q = self.q_norm(self.q(queries).view(b, t, self.heads, self.head_dim).transpose(1, 2))
            if self.qk_log_scale is not None:
                with torch.autocast(device_type=queries.device.type, enabled=False):
                    qk_mult = torch.exp(self.qk_log_scale.float().clamp(-2.0, 2.5))
                q = q * qk_mult.to(q.dtype)
            y = _sdpa(
                q, k, v, attn_mask=mask, dropout_p=dropout_p, softcap=self.logit_softcap,
            )
        if self.head_gate_proj is not None:
            h_conf = (2.0 * torch.sigmoid(self.head_gate_proj(queries))).transpose(1, 2).unsqueeze(-1)
            y = y * h_conf.to(y.dtype)
        if self.head_mix is not None:
            y = y + self.head_mix(y.transpose(1, 3)).transpose(1, 3)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, d))


class GatedCausalConv(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        self.dim = dim
        self.kernel = kernel
        self.proj = nn.Linear(dim, 2 * dim, bias=False)
        self.conv = nn.Conv1d(dim, dim, kernel, groups=dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.vel_gain: nn.Parameter | None = None
        self.acc_gain: nn.Parameter | None = None

    def enable_diff_branch(self):
        device = self.proj.weight.device
        dtype = self.proj.weight.dtype
        if self.kernel >= 2:
            self.vel_gain = nn.Parameter(torch.zeros(self.dim, device=device, dtype=dtype))
        if self.kernel >= 3:
            self.acc_gain = nn.Parameter(torch.zeros(self.dim, device=device, dtype=dtype))

    def forward(self, x, valid, state=None):
        u, gate = self.proj(x).chunk(2, dim=-1)
        u = (u * valid.unsqueeze(-1)).transpose(1, 2)
        if state is None:
            state = u.new_zeros(u.size(0), u.size(1), self.kernel - 1)
        joined = torch.cat((state, u), -1)
        if joined.size(-1) == self.kernel and not joined.is_cuda:
            # Un token sur CPU : la convolution en profondeur se réduit à une somme pondérée de la fenêtre,
            # sans l'appel oneDNN (environ 50 µs par couche au décodage).
            y = (joined * self.conv.weight[:, 0].to(joined.dtype)).sum(-1, keepdim=True).transpose(1, 2)
        else:
            y = self.conv(joined).transpose(1, 2)
        if self.vel_gain is not None and self.kernel >= 2:
            u_cur = joined[..., (self.kernel - 1):]
            u_prev1 = joined[..., (self.kernel - 2):-1]
            d1 = (u_cur - u_prev1).transpose(1, 2)
            y = y + self.vel_gain.to(y.dtype) * d1
            if self.acc_gain is not None and self.kernel >= 3:
                u_prev2 = joined[..., (self.kernel - 3):-2]
                d2 = (u_cur - 2.0 * u_prev1 + u_prev2).transpose(1, 2)
                y = y + self.acc_gain.to(y.dtype) * d2
        next_state = joined[..., -(self.kernel - 1):] if self.kernel > 1 else joined[..., :0]
        return self.out(F.silu(y) * torch.sigmoid(gate)), next_state


class _GroupedLinear(torch.autograd.Function):
    """y = x @ W_e^T par groupes de lignes, sans conserver les poids empilés pour l'arrière.

    Empiler les poids des experts dans le graphe en garderait une copie complète
    jusqu'à la passe arrière (environ 13 % de mémoire de pointe en plus sur le preset
    small) ; ici seules les références aux poids sont sauvegardées, et l'empilement est
    refait, temporairement, dans la passe arrière.
    """

    @staticmethod
    def forward(ctx, x, offsets, *weights):
        ctx.save_for_backward(x, offsets, *weights)
        stacked = torch.stack([weight.to(x.dtype) for weight in weights])  # [E, sortie, entrée]
        return torch._grouped_mm(x, stacked.transpose(1, 2), offs=offsets)

    @staticmethod
    def backward(ctx, grad):
        x, offsets, *weights = ctx.saved_tensors
        grad = grad.contiguous().to(x.dtype)
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = torch._grouped_mm(grad, torch.stack([weight.to(x.dtype) for weight in weights]), offs=offsets)
        weight_grads = [None] * len(weights)
        if any(ctx.needs_input_grad[2:]):
            per_group = torch._grouped_mm(grad.t(), x, offs=offsets)  # [E, sortie, entrée]
            # Comme la boucle par expert : un expert sans jeton n'a pas de gradient (None),
            # que l'optimiseur ignore (ni inertie ni weight decay), au lieu d'un gradient nul.
            sizes = torch.diff(offsets, prepend=offsets.new_zeros(1)).tolist()
            weight_grads = [per_group[index].to(weight.dtype).clone()
                            if ctx.needs_input_grad[2 + index] and sizes[index] else None
                            for index, weight in enumerate(weights)]
        return (grad_x, None, *weight_grads)


class SparseMoE(nn.Module):
    """Top-k sans abandon de tokens, experts partagés, experts nuls zéro-calcul, équilibrage et z-loss."""

    def __init__(self, config):
        super().__init__()
        self.n_experts, self.top_k = config.n_experts, config.top_k
        self.n_null = config.moe_null_experts
        self.total_slots = self.n_experts + self.n_null
        self.top1_gate = config.top1_gate
        self.router_geometry = config.moe_router_geometry
        self.router_curvature = float(config.alignment_curvature)
        self.router_bias_update_rate = config.router_bias_update_rate
        self.router = nn.Linear(config.d_model, self.total_slots, bias=False)
        self.experts = nn.ModuleList([
            SwiGLU(config.d_model, config.hidden_dim) for _ in range(config.n_experts)
        ])
        self.shared = SwiGLU(config.d_model, config.hidden_dim * config.shared_experts)
        self.shared_gate = nn.Linear(config.d_model, 1, bias=False) if config.shared_expert_gate else None
        self.shared_latent_dim = config.moe_shared_latent_dim
        if self.shared_latent_dim > 0:
            self.latent_down = nn.Linear(config.d_model, self.shared_latent_dim, bias=False)
            self.latent_expert_mod = nn.Parameter(torch.ones(config.n_experts, self.shared_latent_dim))
            self.latent_up = nn.Linear(self.shared_latent_dim, config.d_model, bias=False)
        else:
            self.latent_down = self.latent_expert_mod = self.latent_up = None
        if config.router_bias_update_rate > 0:
            self.register_buffer("expert_bias", torch.zeros(config.n_experts, dtype=torch.float32))
        else:
            self.expert_bias = None
        self.router_log_temp = nn.Parameter(torch.zeros(())) if config.moe_router_temperature else None
        self.routed_scaling_factor = float(config.moe_routed_scaling_factor)
        self.routed_log_scale = nn.Parameter(torch.zeros(())) if config.moe_learnable_scaling else None
        self._null_fraction: torch.Tensor | None = None

    @property
    def last_null_fraction(self) -> float:
        """Part des créneaux routés vers les experts nuls lors de la dernière passe."""
        return 0.0 if self._null_fraction is None else float(self._null_fraction)

    def reset_moe_parameters(self, n_layers: int):
        if self.latent_expert_mod is not None:
            with torch.no_grad():
                nn.init.normal_(self.latent_expert_mod, mean=1.0, std=0.02)
                nn.init.normal_(self.latent_up.weight, std=0.02 / math.sqrt(2 * n_layers))
        if self.router_log_temp is not None:
            with torch.no_grad():
                self.router_log_temp.zero_()
        if self.routed_log_scale is not None:
            with torch.no_grad():
                self.routed_log_scale.zero_()

    def _decode_kernel_ready(self, x) -> bool:
        """Le décodage de ``x`` [B, 1, ...] passera par le noyau Triton des experts, sans synchronisation."""
        rows = x.size(0) * x.size(1)
        return moe_triton_ready(x.detach(), rows * self.top_k) and self._kernel_experts()

    def _kernel_experts(self) -> bool:
        """Experts lisibles par le noyau Triton de décodage : flottants (``_plain_experts``) ou quantifiés."""
        return self._plain_experts() or self._quantized_experts()

    def _quantized_experts(self) -> bool:
        """Experts SwiGLU sans KAN dont les deux projections sont des ``Int8Linear`` (ou ``Int4Linear`` d'un même
        groupe) sans biais, aux tampons contigus."""
        first = self.experts[0]
        kind = type(first.up_gate)
        if kind not in (Int8Linear, Int4Linear):
            return False
        fields = ("weight_packed", "weight_scale") if kind is Int4Linear else ("weight_int8", "weight_scale")
        group = getattr(first.up_gate, "group_size", None)
        return all(type(expert) is SwiGLU and expert.kan_coeffs is None
                   and all(type(layer) is kind and layer.bias is None and getattr(layer, "group_size", None) == group
                           and all(getattr(layer, name).is_contiguous() for name in fields)
                           for layer in (expert.up_gate, expert.down))
                   for expert in self.experts)

    def _plain_experts(self) -> bool:
        """Experts SwiGLU (KAN de même degré admis) sans DoRA ni quantification, tenseurs contigus d'un même type."""
        # Types vérifiés d'abord : une projection quantifiée (Int8Linear, Int4Linear) n'a pas d'attribut weight.
        if not all(type(expert) is SwiGLU and type(expert.up_gate) is nn.Linear and type(expert.down) is nn.Linear
                   for expert in self.experts):
            return False
        first = self.experts[0]
        dtype, degree = first.up_gate.weight.dtype, first.kan_degree if first.kan_coeffs is not None else 0
        return all((expert.kan_coeffs is None if not degree else
                    expert.kan_degree == degree and expert.kan_coeffs.dtype == dtype
                    and expert.kan_coeffs.is_contiguous())
                   and expert.up_gate.weight.dtype == dtype and expert.down.weight.dtype == dtype
                   and expert.up_gate.weight.is_contiguous() and expert.down.weight.is_contiguous()
                   for expert in self.experts)

    def _grouped_gemm_ready(self, tokens) -> bool:
        """Multiplications groupées natives (CUDA) pour des experts SwiGLU standards."""
        # En dessous d'environ 64 jetons (décodage), empiler les poids des experts coûte plus
        # que la boucle sur les quelques experts choisis.
        if not (tokens.is_cuda and tokens.size(0) >= 64 and hasattr(torch, "_grouped_mm")):
            return False
        hidden = self.experts[0].down.in_features
        # Experts KAN exclus : leurs coefficients recevraient un gradient nul au lieu de None
        # pour les experts sans jeton, ce qui changerait le comportement de l'optimiseur.
        return (tokens.size(-1) % 8 == 0 and hidden % 8 == 0
                and all(type(expert) is SwiGLU and expert.kan_coeffs is None
                        and type(expert.up_gate) is nn.Linear and type(expert.down) is nn.Linear
                        for expert in self.experts))

    def _grouped_gemm_experts(self, tokens, mixed, order, slot_counts, weights, flat_selected):
        """Tous les experts en deux multiplications groupées, sans synchronisation de l'hôte.

        Chaque ligne doit appartenir à un groupe : _grouped_mm ne calcule pas les lignes
        hors groupes, y compris leur gradient d'entrée, laissé non initialisé. Les experts
        nuls forment donc des groupes à poids nuls (constants), et leurs contributions sont
        écartées, comme dans la boucle qui ne les calcule pas. Les experts KAN restent sur
        la boucle (voir ``_grouped_gemm_ready``).
        """
        rows = order // self.top_k  # Créneaux triés par expert (tri stable).
        offsets = slot_counts.cumsum(0).to(torch.int32)  # Experts réels puis nuls : toutes les lignes.
        dtype = (torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else tokens.dtype)
        up_gate = [expert.up_gate.weight for expert in self.experts]
        down = [expert.down.weight for expert in self.experts]
        if self.n_null:
            up_gate += [up_gate[0].new_zeros(up_gate[0].shape)] * self.n_null
            down += [down[0].new_zeros(down[0].shape)] * self.n_null
        gate_up = _GroupedLinear.apply(tokens[rows].to(dtype), offsets, *up_gate)
        if _fused_swiglu(gate_up, 0):
            activation = swiglu(gate_up)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            activation = F.silu(gate) * up
        outputs = _GroupedLinear.apply(activation, offsets, *down)
        contributions = outputs * weights.reshape(-1)[order, None].to(outputs.dtype)
        if self.n_null:
            routed = (flat_selected[order] < self.n_experts).unsqueeze(-1)
            contributions = torch.where(routed, contributions, torch.zeros_like(contributions))
        return mixed.index_add(0, rows, contributions.to(mixed.dtype))

    def _finish(self, x, flat, indices, mixed, slot_counts, flat_selected, probs, scores, entropy, auxiliary):
        mixed = mixed.to(flat.dtype)
        result = (mixed if indices is None else torch.zeros_like(flat).index_copy(0, indices, mixed)).view_as(x)
        full_fraction = slot_counts.float() / flat_selected.numel()
        # Conservée détachée : la lecture seule (propriété) synchronise le GPU.
        self._null_fraction = full_fraction[self.n_experts:].sum().detach() if self.n_null > 0 else None
        balance = self.total_slots * (probs.mean(0) * full_fraction).sum() if auxiliary else None
        z_loss = scores.logsumexp(-1).square().mean() if auxiliary else None
        return result, balance, z_loss, full_fraction[:self.n_experts].detach(), entropy

    @torch.no_grad()
    def update_expert_bias(self, usage: torch.Tensor):
        """Mise à jour sans gradient du biais d'équilibrage (DeepSeek-V3)."""
        if self.expert_bias is None or self.router_bias_update_rate <= 0:
            return
        target = 1.0 / self.n_experts
        error = target - usage.to(device=self.expert_bias.device, dtype=self.expert_bias.dtype)
        self.expert_bias.add_(self.router_bias_update_rate * torch.sign(error))
        self.expert_bias.sub_(self.expert_bias.mean())

    def forward(self, x, valid, *, dense=None, auxiliary=True):
        """auxiliary=False (génération avec cache) : ni entropie, ni équilibrage, ni z-loss (None)."""
        flat = x.reshape(-1, x.size(-1))
        # dense : toutes les positions sont valides, sans synchronisation par nonzero.
        indices = None if dense else valid.reshape(-1).nonzero(as_tuple=True)[0]
        tokens = flat if indices is None else flat[indices]
        if tokens.size(0) == 0:
            zero = x.sum() * 0 if auxiliary else None
            self._null_fraction = None
            return torch.zeros_like(x), zero, zero, x.new_zeros(self.n_experts), zero
        # Router en fp32 pour éviter la saturation en bf16/fp16.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            if self.router_geometry == "hyperbolic":
                inv_sqrt_d = 1.0 / math.sqrt(tokens.size(-1))
                tok_h = poincare_exp0(tokens.float() * inv_sqrt_d, self.router_curvature)
                exp_h = poincare_exp0(self.router.weight.float() * inv_sqrt_d, self.router_curvature)
                scores = -poincare_pairwise_distance(tok_h, exp_h, self.router_curvature)
            else:
                scores = F.linear(tokens.float(), self.router.weight.float())
            if self.router_log_temp is not None:
                inv_temp = torch.exp(-self.router_log_temp.float().clamp(-2.0, 2.0))
                scores = scores * inv_temp
            probs = scores.softmax(-1)
            entropy = None
            if auxiliary:
                entropy = -(probs * scores.log_softmax(-1)).sum(-1).mean() / math.log(max(self.total_slots, 2))
            if self.expert_bias is not None:
                bias = (F.pad(self.expert_bias.float(), (0, self.n_null))
                        if self.n_null > 0 else self.expert_bias.float())
                _, selected = (probs + bias).topk(self.top_k, dim=-1)
                weights = probs.gather(-1, selected)
            else:
                weights, selected = probs.topk(self.top_k, dim=-1)
        if self.top_k != 1 or self.top1_gate == "normalized":
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        if self.routed_log_scale is not None:
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                r_mult = self.routed_scaling_factor * torch.exp(self.routed_log_scale.float().clamp(-2.0, 2.0))
            weights = weights * r_mult.to(weights.dtype)
        elif self.routed_scaling_factor != 1.0:
            weights = weights * self.routed_scaling_factor
        mixed = self.shared(tokens)
        if self.shared_gate is not None:
            mixed = mixed * torch.sigmoid(self.shared_gate(tokens)).to(mixed.dtype)
        if self.latent_down is not None:
            h_lat = F.silu(self.latent_down(tokens))
            expert_mods = (
                F.pad(self.latent_expert_mod, (0, 0, 0, self.n_null))
                if self.n_null > 0 else self.latent_expert_mod
            )
            token_mod = (
                expert_mods[selected].to(h_lat.dtype) * weights.to(h_lat.dtype).unsqueeze(-1)
            ).sum(dim=1)
            mixed = mixed + self.latent_up(h_lat * token_mod)
        # Regrouper les créneaux par expert (tri stable : ordre des lignes conservé)
        # avec une seule synchronisation pour toutes les tailles de groupes.
        flat_selected = selected.reshape(-1)
        # scatter_add plutôt que bincount, qui synchronise pour lire le maximum.
        slot_counts = flat_selected.new_zeros(self.total_slots).scatter_add_(
            0, flat_selected, torch.ones_like(flat_selected))
        if moe_triton_ready(tokens, flat_selected.numel()) and self._kernel_experts():
            # Décodage sur CUDA : chaque créneau lit les poids de son expert, sans synchronisation.
            routed = routed_experts(tokens, self.experts, selected, weights, self.n_experts)
            return self._finish(x, flat, indices, mixed + routed.to(mixed.dtype), slot_counts, flat_selected,
                                probs, scores, entropy, auxiliary)
        order = flat_selected.argsort(stable=True)
        flat_weights = weights.reshape(-1)
        if self._grouped_gemm_ready(tokens):
            mixed = self._grouped_gemm_experts(tokens, mixed, order, slot_counts, weights, flat_selected)
            return self._finish(x, flat, indices, mixed, slot_counts, flat_selected, probs, scores, entropy, auxiliary)
        rows_all, contributions = [], []
        start = 0
        for expert, count in zip(self.experts, slot_counts[:self.n_experts].tolist()):
            # Un expert vide reste un graphe valide, sans traitement de tokens inutiles.
            if count:
                positions = order[start:start + count]
                rows = positions // self.top_k
                expert_output = expert(tokens[rows])
                contributions.append(expert_output * flat_weights[positions, None].to(expert_output.dtype))
                rows_all.append(rows)
            start += count
        if contributions:
            mixed = mixed.index_add(0, torch.cat(rows_all), torch.cat(contributions).to(mixed.dtype))
        return self._finish(x, flat, indices, mixed, slot_counts, flat_selected, probs, scores, entropy, auxiliary)


class EncoderBlock(nn.Module):
    def __init__(self, config, layer_index=0, *, grid_size=None):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.d_model), RMSNorm(config.d_model)
        self.attn = GroupedQueryAttention(config, causal=False, layer_index=layer_index, grid_size=grid_size)
        self.ffn = SwiGLU(config.d_model, config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, valid, *, dense=None):
        # dense : indication, connue de l'appelant, que toutes les positions sont valides.
        x = x + self.dropout(self.attn(self.norm1(x), valid, dense=dense)[0])
        return (x + self.dropout(self.ffn(self.norm2(x)))) * valid.unsqueeze(-1)


class VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.stem = nn.Conv2d(config.image_channels, d // 2, 3, padding=1)
        self.local3 = nn.Conv2d(d // 2, d // 2, 3, padding=1, groups=d // 2)
        self.local5 = nn.Conv2d(d // 2, d // 2, 5, padding=2, groups=d // 2)
        self.patch = nn.Conv2d(d // 2, d, config.patch_size, stride=config.patch_size)
        grid = config.image_size // config.patch_size
        self.position = nn.Parameter(torch.empty(1, grid * grid, d))
        rope_grid = grid if config.vision_rope_2d else None
        self.blocks = nn.ModuleList([EncoderBlock(config, i, grid_size=rope_grid) for i in range(config.vision_layers)])
        self.norm = RMSNorm(d, config.norm_eps)

    def forward(self, images):
        # Format channels_last : convolutions oneDNN/cuDNN nettement plus rapides
        # (rétropropagation des convolutions en profondeur en particulier).
        x = images.to(self.stem.weight.dtype).contiguous(memory_format=torch.channels_last)
        x = F.silu(self.stem(x))
        x = x + F.silu(self.local3(x)) + F.silu(self.local5(x))
        x = self.patch(x).flatten(2).transpose(1, 2) + self.position
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        for block in self.blocks:
            x = block(x, valid, dense=True)
        return self.norm(x), valid


class TemporalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Linear(2 * config.series_features, config.d_model)
        self.conv = GatedCausalConv(config.d_model, config.conv_kernel)
        self.spectral = (SpectralTemporalMixer(config.d_model, norm_cls=RMSNorm, norm_eps=config.norm_eps)
                         if config.temporal_spectral_mixing else None)
        self.wavelet = (HaarWaveletMixer(config.d_model, norm_cls=RMSNorm, norm_eps=config.norm_eps)
                        if config.temporal_wavelet_mixing else None)
        self.freq_wavelet_gate = (
            nn.Parameter(torch.zeros(config.d_model))
            if (self.spectral is not None and self.wavelet is not None) else None
        )
        self.blocks = nn.ModuleList([EncoderBlock(config, i) for i in range(config.temporal_layers)])
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.forecast_context = config.forecast_context
        self.statistics_relative = config.temporal_statistics_relative
        self.forecast_skip = nn.Linear(config.forecast_context, config.forecast_horizon, bias=False)
        self.statistics_proj = (nn.Linear(6 * config.series_features + 1, config.d_model, bias=False)
                                if config.temporal_statistics else None)

    def forward(self, series, valid):
        series = series.to(dtype=temporal_work_dtype(series, valid))
        observed = torch.isfinite(series) & valid.unsqueeze(-1)
        clean = torch.where(observed, series, 0.0)
        observed_count = observed.sum(1, keepdim=True)
        count = observed_count.clamp_min(1)
        mean = clean.sum(1, keepdim=True) / count
        centered = torch.where(observed, clean - mean, 0.0)
        scale = (centered.square().sum(1, keepdim=True) / count + 1e-5).sqrt()
        scale = torch.where(observed_count > 0, scale, torch.ones_like(scale))
        positions = torch.arange(series.size(1), device=series.device)[None, :, None]
        last_index = positions.expand_as(series).masked_fill(~observed, -1).max(1).values
        anchor = clean.gather(1, last_index.clamp_min(0).unsqueeze(1)).squeeze(1)
        anchor = torch.where(last_index >= 0, anchor, mean.squeeze(1))
        # Les valeurs manquantes sont représentées explicitement et ne polluent pas RevIN.
        features = torch.cat((centered / scale, observed.to(series.dtype)), dim=-1)
        x = self.proj(features.to(self.proj.weight.dtype))
        if self.statistics_proj is not None:
            length = valid.sum(1, keepdim=True).float().clamp_min(1)
            # Les âges comptent les positions valides après la dernière observation,
            # afin de rester invariants au padding ou aux positions exclues.
            age = (valid.unsqueeze(-1) & (positions > last_index[:, None])).sum(1) / length
            if self.statistics_relative:
                first_index = positions.expand_as(series).masked_fill(~observed, series.size(1)).min(1).values
                first = clean.gather(1, first_index.clamp_max(series.size(1) - 1).unsqueeze(1)).squeeze(1)
                first = torch.where(observed_count.squeeze(1) > 0, first, mean.squeeze(1))
                low = clean.masked_fill(~observed, float("inf")).min(1).values
                high = clean.masked_fill(~observed, float("-inf")).max(1).values
                low = torch.where(observed_count.squeeze(1) > 0, low, mean.squeeze(1))
                high = torch.where(observed_count.squeeze(1) > 0, high, mean.squeeze(1))
                normalized = centered / scale
                previous = positions[..., 0].expand_as(valid).masked_fill(~valid, -1).cummax(1).values
                previous = F.pad(previous[:, :-1], (1, 0), value=-1)
                indices = previous.clamp_min(0).unsqueeze(-1).expand_as(series)
                adjacent = observed & observed.gather(1, indices) & (previous >= 0).unsqueeze(-1)
                energy = ((normalized - normalized.gather(1, indices)).square() * adjacent).sum(1)
                energy = energy / adjacent.sum(1).clamp_min(1)
                summary = ((first - mean.squeeze(1)) / scale.squeeze(1),
                           (high - low) / scale.squeeze(1), energy)
            else:
                summary = (mean.squeeze(1).asinh(), scale.squeeze(1).log(), anchor.asinh())
            statistics = torch.cat((*summary, (anchor - mean.squeeze(1)) / scale.squeeze(1),
                                    observed_count.squeeze(1) / length, age,
                                    (length / self.forecast_context).log()), dim=-1)
            x = x + self.statistics_proj(statistics.to(self.statistics_proj.weight.dtype))[:, None]
        x = x * valid.unsqueeze(-1)
        x = x + self.conv(x, valid)[0]
        if self.spectral is not None and self.wavelet is not None:
            g = torch.sigmoid(self.freq_wavelet_gate).to(x.dtype)
            x = x + 2.0 * (g * self.spectral(x, valid) + (1.0 - g) * self.wavelet(x, valid))
        else:
            if self.spectral is not None:
                x = x + self.spectral(x, valid)
            if self.wavelet is not None:
                x = x + self.wavelet(x, valid)
        dense = bool(valid.all()) if self.blocks else None
        for block in self.blocks:
            x = block(x, valid, dense=dense)
        # Connexion temporelle directe : partir de la persistance puis apprendre
        # une correction multihorizon sur l'historique centré à la dernière observation.
        centered_last = torch.where(observed, (clean - anchor[:, None]) / scale, 0.0)
        history = map_valid_rows(
            centered_last, valid,
            lambda rows: F.adaptive_avg_pool1d(rows.transpose(1, 2), self.forecast_context),
        )
        correction = self.forecast_skip(history.to(self.forecast_skip.weight.dtype)).transpose(1, 2)
        baseline = anchor[:, None] + correction * scale
        return self.norm(x), valid, mean.squeeze(1), scale.squeeze(1), baseline


class CrossModalFusionBlock(nn.Module):
    """Bloc d'interaction inter-modalités pré-resampler invariant par permutation et au padding."""

    def __init__(self, config, layer_index: int = 0):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, config.norm_eps)
        self.norm2 = RMSNorm(config.d_model, config.norm_eps)
        self.attn = CrossAttention(config, layer_index=layer_index)
        self.ffn = SwiGLU(config.d_model, config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = (x + self.dropout(self.attn(h, h, valid))) * valid.unsqueeze(-1)
        return (x + self.dropout(self.ffn(self.norm2(x)))) * valid.unsqueeze(-1)


class LatentResampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_latents = config.n_latents
        self.n_registers = config.register_latents
        self.hierarchical = config.hierarchical_resampler
        self.latents = nn.Parameter(torch.empty(1, config.n_latents, config.d_model))
        self.registers = (nn.Parameter(torch.empty(1, self.n_registers, config.d_model))
                          if self.n_registers > 0 else None)
        self.null_context = nn.Parameter(torch.empty(1, 1, config.d_model))
        self.fusion_blocks = nn.ModuleList([
            CrossModalFusionBlock(config, i) for i in range(config.cross_modal_fusion_layers)
        ])
        if self.hierarchical:
            local_count = max(4, config.n_latents // 2)
            self.local_latents = nn.Parameter(torch.empty(1, local_count, config.d_model))
            self.local_norm = RMSNorm(config.d_model, config.norm_eps)
            self.local_cross = CrossAttention(config)
            self.local_block = EncoderBlock(config, 0)
        else:
            self.local_latents = self.local_norm = self.local_cross = self.local_block = None
        self.norms = nn.ModuleList([RMSNorm(config.d_model) for _ in range(config.resampler_layers)])
        self.cross = nn.ModuleList([CrossAttention(config, layer_index=i) for i in range(config.resampler_layers)])
        self.blocks = nn.ModuleList([EncoderBlock(config, i) for i in range(config.resampler_layers)])
        self.fsq = (FiniteScalarQuantizer(config.d_model, config.latent_fsq_levels,
                                          norm_cls=RMSNorm, norm_eps=config.norm_eps)
                    if config.latent_fsq_levels else None)
        self.last_codes: torch.Tensor | None = None

    def forward(self, contexts, masks, batch_size):
        null = self.null_context.expand(batch_size, -1, -1)
        if len(self.fusion_blocks) > 0 and contexts:
            lengths = [ctx.size(1) for ctx in contexts]
            joint = torch.cat(contexts, dim=1)
            joint_valid = torch.cat(masks, dim=1)
            for fusion_block in self.fusion_blocks:
                joint = fusion_block(joint, joint_valid)
            contexts = list(torch.split(joint, lengths, dim=1))
        if self.hierarchical and contexts:
            stage1_contexts, stage1_masks = [], []
            local_queries = self.local_latents.expand(batch_size, -1, -1)
            local_valid = torch.ones(local_queries.shape[:2], dtype=torch.bool, device=null.device)
            for ctx, mask in zip(contexts, masks):
                # Niveau 1 : chaque modalité est distillée vers un budget équilibré de latents locaux.
                q = local_queries + self.local_cross(self.local_norm(local_queries), ctx, mask)
                q = self.local_block(q, local_valid, dense=True)
                stage1_contexts.append(q)
                stage1_masks.append(local_valid)
            contexts, masks = stage1_contexts, stage1_masks
        context = torch.cat([null, *contexts], 1)
        valid = torch.cat([
            torch.ones(batch_size, 1, dtype=torch.bool, device=null.device), *masks
        ], 1)
        x = self.latents.expand(batch_size, -1, -1)
        if self.registers is not None:
            x = torch.cat((x, self.registers.expand(batch_size, -1, -1)), dim=1)
        latent_valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        for norm, cross, block in zip(self.norms, self.cross, self.blocks):
            x = x + cross(norm(x), context, valid)
            x = block(x, latent_valid, dense=True)
        if self.registers is not None:
            x = x[:, :self.n_latents]
        if self.fsq is not None:
            x, self.last_codes = self.fsq(x)
        else:
            self.last_codes = None
        return x


# Types des blocs servis par le chemin rapide du décodage (projection, attention, mélange, experts rejoués).
_DECODE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


class DecoderBlockOutput(NamedTuple):
    """Sorties d'un bloc ; rien n'est conservé dans les modules entre deux passes."""

    hidden: torch.Tensor
    balance: torch.Tensor
    z_loss: torch.Tensor
    usage: torch.Tensor
    cache: LayerCache | None
    depth_loss: torch.Tensor | None
    v_first: torch.Tensor | None
    q_first: torch.Tensor | None
    router_entropy: torch.Tensor


class DecoderBlock(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, config.norm_eps)
        self.norm2 = RMSNorm(config.d_model, config.norm_eps)
        self.norm3 = RMSNorm(config.d_model, config.norm_eps)
        window = 0 if (index + 1) % config.global_every == 0 else config.sliding_window
        self.attn = GroupedQueryAttention(config, window=window, layer_index=index)
        self.conv = GatedCausalConv(config.d_model, config.conv_kernel)
        self.mix_gate = nn.Parameter(torch.zeros(config.d_model))
        if config.ssm_state_dim > 0 and index % config.ssm_every == 0:
            ssm_heads = config.n_heads if config.ssm_heads is None else config.ssm_heads
            self.ssm = GatedDeltaNet(config.d_model, config.ssm_state_dim, ssm_heads,
                                     norm_cls=RMSNorm, norm_eps=config.norm_eps,
                                     chunk_size=config.ssm_chunk_size,
                                     d_skip=config.ssm_d_skip)
            self.ssm_gate = nn.Parameter(torch.full((config.d_model,), -1.0))
        else:
            self.ssm = None
            self.ssm_gate = None
        if config.ttt_state_dim > 0 and index % config.ttt_every == 0:
            ttt_heads = config.n_heads if config.ttt_heads is None else config.ttt_heads
            self.ttt = TTTLinear(config.d_model, config.ttt_state_dim, ttt_heads,
                                 norm_cls=RMSNorm, norm_eps=config.norm_eps,
                                 base_lr=config.ttt_base_lr,
                                 weight_decay=config.ttt_weight_decay)
            self.ttt_gate = nn.Parameter(torch.full((config.d_model,), -1.0))
        else:
            self.ttt = None
            self.ttt_gate = None
        self.cross = CrossAttention(config, layer_index=index)
        self.cross_gate = nn.Parameter(torch.full((config.d_model,), -1.0))
        self.moe = SparseMoE(config)
        self.depth_capacity = config.depth_routing_capacity
        self.depth_router = nn.Linear(config.d_model, 1, bias=True) if config.depth_routing_capacity < 1.0 else None
        self.adaln_mod = nn.Linear(config.d_model, 3 * config.d_model, bias=True) if config.multimodal_adaln else None
        self.mixer_router = nn.Linear(config.d_model, 4, bias=True) if config.dynamic_mixer_router else None
        self.moe_pre_gate = (
            nn.Parameter(torch.full((config.d_model,), -3.0))
            if config.moe_input_residual_gate else None
        )
        self.ls_init = float(config.layer_scale_init)
        if self.ls_init > 0.0:
            self.ls_attn = nn.Parameter(torch.full((config.d_model,), self.ls_init))
            self.ls_cross = nn.Parameter(torch.full((config.d_model,), self.ls_init))
            self.ls_moe = nn.Parameter(torch.full((config.d_model,), self.ls_init))
        else:
            self.ls_attn = self.ls_cross = self.ls_moe = None
        self.reset_depth_router()
        self.dropout = nn.Dropout(config.dropout)
        self.residual_streams = config.residual_streams
        if config.residual_streams > 1:
            self.hc_attn = ManifoldHyperConnection(config.d_model, config.residual_streams,
                                                   norm_cls=RMSNorm, norm_eps=config.norm_eps)
            self.hc_cross = ManifoldHyperConnection(config.d_model, config.residual_streams,
                                                    norm_cls=RMSNorm, norm_eps=config.norm_eps)
            self.hc_moe = ManifoldHyperConnection(config.d_model, config.residual_streams,
                                                  norm_cls=RMSNorm, norm_eps=config.norm_eps)
        else:
            self.hc_attn = self.hc_cross = self.hc_moe = None

    def reset_depth_router(self):
        if self.depth_router is not None:
            with torch.no_grad():
                p = min(max(self.depth_capacity, 1e-4), 1.0 - 1e-4)
                self.depth_router.bias.fill_(math.log(p / (1.0 - p)))
        if self.adaln_mod is not None:
            with torch.no_grad():
                self.adaln_mod.weight.zero_()
                self.adaln_mod.bias.zero_()
        if self.mixer_router is not None:
            with torch.no_grad():
                self.mixer_router.bias.zero_()
        if self.moe_pre_gate is not None:
            with torch.no_grad():
                self.moe_pre_gate.fill_(-3.0)
        if self.ls_attn is not None:
            with torch.no_grad():
                self.ls_attn.fill_(self.ls_init)
                self.ls_cross.fill_(self.ls_init)
                self.ls_moe.fill_(self.ls_init)

    def forward(self, x, valid, context, *, offset=0, cache=None, use_cache=False, v0=None, q0=None, dense=None,
                position_shift=None, auxiliary=True, graph_slot=None, inputs_dense=None):
        """graph_slot : emplacement de cache du passage (itérations latentes), qui distingue ses graphes de décodage ;
        inputs_dense : toutes les positions de ``x`` sont valides (``dense`` exige aussi celles du cache)."""
        h_post_res = None
        project_attention = False  # Projection de sortie de l'attention laissée au graphe du mélange.
        # Segments rejoués en graphes : seules les positions de la passe doivent être valides (celles du cache le
        # sont aussi pour ``dense``) ; les clés invalides du cache restent masquées par l'attention.
        step_dense = dense is True or inputs_dense is True
        graphs = active_graphs()
        if (graphs is not None and graphs.static_kv and use_cache and cache is not None and x.size(1) == 1
                and (dense is True or inputs_dense is True) and not auxiliary and self._static_ready(x)):
            # Clés invalides du cache (padding à gauche d'un lot) masquées par la validité des tampons KV ;
            # positions RoPE décalées ligne par ligne dans le graphe.
            return self._decode_static(graphs, graph_slot, x, valid, context, cache, offset, position_shift,
                                       v0=v0, q0=q0)
        if (graphs is not None and cache is not None and x.size(1) == 1 and dense is True and position_shift is None
                and self.hc_attn is None and x.dtype in _DECODE_DTYPES and not torch.is_autocast_enabled(x.device.type)
                and self.attn._plain_decode() and self.attn.attention_sinks == 0
                and not self.attn.value_residual and not self.attn.qk_residual):
            # Décodage : norme d'entrée, projections et RoPE rejouées en graphe ; cache et SDPA, de taille
            # variable, exécutés normalement.
            rope = self.attn.rope
            rope._phase_tables(0, offset + 1, x.device, x.dtype)
            positions = torch.full((1,), offset, device=x.device, dtype=torch.long)
            h, q, k, v = graphs.run((id(self), graph_slot, "attention_inputs"), self._decode_attention_inputs,
                                    (x, positions), tuple(rope._tables[2:]))
            attention, (k, v, key_valid, v_first, q_first) = self.attn._decode_attend(
                q, k, v, valid, cache, offset, use_cache, project=False)
            project_attention = True
        else:
            if self.hc_attn is not None:
                if graphs is not None and cache is not None and x.size(1) == 1 and step_dense:
                    # Décodage : routage des flux (Sinkhorn), combinaison et norme d'entrée rejoués en graphe.
                    h, h_post, h_res = graphs.run((id(self), graph_slot, "streams_in"), self._streams_input, (x,), ())
                else:
                    h, h_post, h_res = self._streams_input(x)
                h_post_res = h_post, h_res
            else:
                h = self.norm1(x)
            attention, (k, v, key_valid, v_first, q_first) = self.attn(
                h, valid, offset=offset, cache=cache, use_cache=use_cache, v0=v0, q0=q0, dense=dense,
                position_shift=position_shift, graph_slot=graph_slot,
            )
        conv_prev, ssm_prev, ttt_prev = (None, None, None) if cache is None else (
            cache.conv_state, cache.ssm_state, cache.ttt_state)
        graphs = active_graphs()
        h_post = h_res = None
        if self.hc_attn is not None:
            h_post, h_res = h_post_res
        if graphs is not None and cache is not None and x.size(1) == 1 and step_dense:
            x, conv_state, ssm_state, ttt_state = graphs.run(
                (id(self), graph_slot, "mix", project_attention), self._mix,
                (x, h, attention, valid, conv_prev, ssm_prev, ttt_prev, h_post, h_res),
                (), keep=(1, 2, 3), dense=True, project_attention=project_attention)
        else:
            x, conv_state, ssm_state, ttt_state = self._mix(
                x, h, attention, valid, conv_prev, ssm_prev, ttt_prev, h_post, h_res, dense=dense,
                project_attention=project_attention)
        if cache is not None and cache.context_key is not None:
            context_kv = cache.context_key, cache.context_value
        else:
            context_kv = self.cross.project_context(context)
        graphs = active_graphs()
        if (graphs is not None and use_cache and x.size(1) == 1 and step_dense and not auxiliary
                and self.moe._decode_kernel_ready(x)):
            x, balance, z_loss, usage, depth_loss, entropy = graphs.run(
                (id(self), graph_slot, "experts"), self._cross_and_experts_flat, (x, h, valid, context, *context_kv), ())
        else:
            x, balance, z_loss, usage, depth_loss, entropy = self._cross_and_experts(
                x, h, valid, context, context_kv, dense, auxiliary)
        next_cache = (LayerCache(k, v, key_valid, conv_state, offset + x.size(1) - k.size(-2),
                                 *context_kv, ssm_state=ssm_state, ttt_state=ttt_state)
                      if use_cache else None)
        return DecoderBlockOutput(x, balance, z_loss, usage, next_cache, depth_loss,
                                  v_first, q_first, entropy)

    def _static_ready(self, x):
        """Bloc servi par le décodage sur caches KV de capacité fixe (bloc rejoué en un graphe)."""
        return (x.dtype in _DECODE_DTYPES and not torch.is_autocast_enabled(x.device.type)
                and self.attn._plain_decode() and self.moe._decode_kernel_ready(x))

    def _static_prepare(self, graphs, graph_slot, x, context, cache, offset, position_shift):
        """Préparer un pas sur caches KV fixes (hors graphe) : tables RoPE, tampons prêts à recevoir le token,
        entrées fixes du graphe. Renvoie (indice du tampon, tampon, clés et valeurs du contexte, entrées fixes)."""
        rope = self.attn.rope
        rope._phase_tables(0, offset + 1, x.device, x.dtype)
        positions, ones = graphs.step_tensors(offset, x.size(0), x.device)
        if cache.context_key is not None:
            context_kv = cache.context_key, cache.context_value
        else:
            context_kv = self.cross.project_context(context)
        index, buffer = graphs.kv_buffer((id(self.attn), graph_slot), cache, self.attn.window,
                                         (context, *context_kv, position_shift))
        fixed = (*rope._tables[2:], buffer.key, buffer.value, buffer.valid, buffer.start, positions, ones,
                 *buffer.context)
        return index, buffer, context_kv, fixed

    @staticmethod
    def _static_cache(buffer, context_kv, states, offset):
        """Cache du bloc après un pas sur tampons fixes : vues chronologiques des tampons, états suivants."""
        buffer.length += 1
        k, v, key_valid, _, _ = buffer.view()
        conv_state, ssm_state, ttt_state = states
        return LayerCache(k, v, key_valid, conv_state, offset + 1 - k.size(-2), *context_kv,
                          ssm_state=ssm_state, ttt_state=ttt_state)

    def _decode_static(self, graphs, graph_slot, x, valid, context, cache, offset, position_shift=None, *,
                       v0=None, q0=None):
        """Un token sur caches KV de capacité fixe : tout le bloc (norme, q/k/v, attention, mélange, attention
        croisée, experts) rejoué en un seul graphe."""
        index, buffer, context_kv, fixed = self._static_prepare(graphs, graph_slot, x, context, cache, offset,
                                                                position_shift)
        out = graphs.run((id(self), graph_slot, "block", index), self._decode_block_static,
                         (x, cache.conv_state, cache.ssm_state, cache.ttt_state, v0, q0), fixed, keep=(1, 2, 3))
        x, conv_state, ssm_state, ttt_state, v_first, q_first, balance, z_loss, usage, depth_loss, entropy = out
        next_cache = self._static_cache(buffer, context_kv, (conv_state, ssm_state, ttt_state), offset)
        return DecoderBlockOutput(x, balance, z_loss, usage, next_cache, depth_loss, v_first, q_first, entropy)

    def _decode_block_static(self, x, conv_prev, ssm_prev, ttt_prev, v0, q0, cos_table, sin_table, rotation, key_buf,
                             value_buf, valid_buf, start, positions, valid, context, context_k, context_v, shift):
        # Positions RoPE comptées depuis le premier token valide de chaque ligne (padding à gauche).
        rope_positions = positions if shift is None else (positions - shift).clamp_min(0)
        tables = (cos_table, sin_table, rotation)
        if self.hc_attn is not None:
            # Hyper-connexions : routage des flux, entrée combinée et normalisée, puis q, k, v.
            h, h_post, h_res = self._streams_input(x)
            q, k, v, v_first, q_first = self.attn._decode_project(h, rope_positions, *tables, v0=v0, q0=q0)
        else:
            h = self.norm1(x)
            q, k, v, v_first, q_first = self.attn._decode_project(h, rope_positions, *tables, v0=v0, q0=q0)
            h_post = h_res = None
        attention, = self.attn._decode_attend_static(q, k, v, valid, positions, key_buf, value_buf, valid_buf, start)
        x, conv_state, ssm_state, ttt_state = self._mix(x, h, attention, valid, conv_prev, ssm_prev, ttt_prev, h_post,
                                                        h_res, dense=True, project_attention=True)
        x, *losses = self._cross_and_experts(x, h, valid, context, (context_k, context_v), True, False)
        return (x, conv_state, ssm_state, ttt_state, v_first, q_first, *losses)

    def _streams_input(self, x):
        """Hyper-connexions : poids de routage des flux, entrée combinée et normalisée de l'attention."""
        h_pre, h_post, h_res = self.hc_attn.routing_weights(x)
        return self.norm1(self.hc_attn.combine_input(x, h_pre)), h_post, h_res

    def _mix(self, x, h, attention, valid, conv_prev, ssm_prev, ttt_prev, h_post, h_res, *, dense=None,
             project_attention=False):
        """Convolution, branches récurrentes et résidu de la première moitié du bloc (``project_attention`` :
        ``attention`` est encore la sortie des têtes, avant la projection de sortie)."""
        if project_attention:
            attention = self.attn._finish_flat(attention, h, valid)
        local, conv_state = self.conv(h, valid, conv_prev)
        if self.mixer_router is not None:
            m_attn, m_conv, m_ssm, m_ttt = (2.0 * torch.sigmoid(self.mixer_router(h))).to(attention.dtype).chunk(4, dim=-1)
        else:
            m_attn = m_conv = m_ssm = m_ttt = 1.0
        mixed = m_attn * attention + m_conv * (torch.sigmoid(self.mix_gate) * local)
        ssm_state = None
        if self.ssm is not None:
            recurrent, ssm_state = self.ssm(h, valid, ssm_prev)
            mixed = mixed + m_ssm * (torch.sigmoid(self.ssm_gate) * recurrent)
        ttt_state = None
        if self.ttt is not None:
            fast_weight_out, ttt_state = self.ttt(h, valid, ttt_prev, dense=dense)
            mixed = mixed + m_ttt * (torch.sigmoid(self.ttt_gate) * fast_weight_out)
        if self.ls_attn is not None:
            mixed = mixed * self.ls_attn.to(mixed.dtype)
        if self.hc_attn is not None:
            x = self.hc_attn.update_streams(x, self.dropout(mixed), h_post, h_res)
        else:
            x = x + self.dropout(mixed)
        return x, conv_state, ssm_state, ttt_state

    def _decode_attention_inputs(self, x, positions, *tables):
        """Norme d'entrée puis q, k, v d'un token (chemin rapide de l'attention)."""
        h = self.norm1(x)
        q, k, v, _, _ = self.attn._decode_project(h, positions, *tables)
        return (h, q, k, v)

    def _cross_and_experts_flat(self, x, h, valid, context, *context_kv):
        """Décodage capturé : entrées fixes à plat (contexte, puis clés et valeurs projetées du contexte)."""
        return self._cross_and_experts(x, h, valid, context, context_kv, True, False)

    def _cross_and_experts(self, x, h, valid, context, context_kv, dense, auxiliary):
        """Attention croisée puis experts : seconde moitié du bloc, de formes fixes au décodage."""
        if self.hc_cross is not None:
            c_pre, c_post, c_res = self.hc_cross.routing_weights(x)
            cross_in = self.norm2(self.hc_cross.combine_input(x, c_pre))
            cross_raw = torch.sigmoid(self.cross_gate) * self.cross(cross_in, projected=context_kv)
            if self.ls_cross is not None:
                cross_raw = cross_raw * self.ls_cross.to(cross_raw.dtype)
            cross_out = self.dropout(cross_raw)
            x = self.hc_cross.update_streams(x, cross_out, c_post, c_res)
        else:
            cross_raw = torch.sigmoid(self.cross_gate) * self.cross(self.norm2(x), projected=context_kv)
            if self.ls_cross is not None:
                cross_raw = cross_raw * self.ls_cross.to(cross_raw.dtype)
            x = x + self.dropout(cross_raw)
        if self.hc_moe is not None:
            m_pre, m_post, m_res = self.hc_moe.routing_weights(x)
            moe_in = self.norm3(self.hc_moe.combine_input(x, m_pre))
        else:
            moe_in = self.norm3(x)
        if self.moe_pre_gate is not None:
            moe_in = moe_in + torch.sigmoid(self.moe_pre_gate).to(moe_in.dtype) * h
        adaln_gate = None
        if self.adaln_mod is not None:
            shift, scale, adaln_gate = self.adaln_mod(F.silu(context.mean(dim=1))).unsqueeze(1).chunk(3, dim=-1)
            moe_in = moe_in * (1.0 + scale.to(moe_in.dtype)) + shift.to(moe_in.dtype)
        depth_loss = None
        if self.depth_router is not None:
            with torch.autocast(device_type=moe_in.device.type, enabled=False):
                logits = F.linear(moe_in.float(), self.depth_router.weight.float(),
                                  self.depth_router.bias.float()).squeeze(-1)
                depth_prob = torch.sigmoid(logits)
                mean_prob = (depth_prob * valid.float()).sum() / valid.sum().clamp_min(1)
                depth_loss = (mean_prob - self.depth_capacity).square()
            selected = valid & (depth_prob >= 0.5)
            if auxiliary:
                update, balance, z_loss, usage, entropy = self.moe(moe_in, selected, auxiliary=auxiliary)
            else:
                # Génération : tous les tokens valides passent par les experts, sans la synchronisation de
                # nonzero, puis les non sélectionnés sont annulés (mêmes états ; l'usage les compte aussi).
                update, balance, z_loss, usage, entropy = self.moe(moe_in, valid, dense=dense, auxiliary=False)
                update = torch.where(selected.unsqueeze(-1), update, torch.zeros_like(update))
            update = update * depth_prob.to(update.dtype).unsqueeze(-1)
        else:
            update, balance, z_loss, usage, entropy = self.moe(moe_in, valid, dense=dense, auxiliary=auxiliary)
        if adaln_gate is not None:
            update = update * (1.0 + adaln_gate.to(update.dtype))
        if self.ls_moe is not None:
            update = update * self.ls_moe.to(update.dtype)
        if self.hc_moe is not None:
            x = self.hc_moe.update_streams(x, self.dropout(update), m_post, m_res) * valid[:, :, None, None]
        else:
            x = (x + self.dropout(update)) * valid.unsqueeze(-1)
        return x, balance, z_loss, usage, depth_loss, entropy


class SourceGatedFusion(nn.Module):
    """Routage par log-sum-exp par token et softmax sur les sources présentes, découplé de la prévision.

    Chaque source non textuelle présente est résumée par la concaténation de sa moyenne
    et de son maximum masqués (invariants au padding, aux permutations de graphe et à SE(3)),
    puis transformée non linéairement avant routage. Chaque position valide ``t`` du décodeur
    score directement chaque source ``m`` via QK-Norm et écrêtage doux ``±8`` ; l'agrégation
    par ``logsumexp`` en flux sur ``t`` (exacte sous cache incrémental, indépendante de la
    position du mot-clé dans la consigne) produit les poids softmax sur les seules sources
    présentes. Le résidu est ajouté après ``self.fusion`` (zéro à l'initialisation), ce qui
    laisse intact le tronc partagé avec la tête de prévision.
    """

    NUM_SOURCES = 7

    def __init__(self, config: BlueConfig):
        super().__init__()
        d = config.d_model
        self.d_model = d
        self.query_norm = RMSNorm(d, config.norm_eps)
        self.source_norm = RMSNorm(2 * d, config.norm_eps)
        self.source_proj = nn.Linear(2 * d, d, bias=False)
        self.val_norm = RMSNorm(d, config.norm_eps)
        self.query_proj = nn.Linear(d, d, bias=False)
        self.key_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(d, config.norm_eps)
        self.k_norm = RMSNorm(d, config.norm_eps)
        # Identité apprise de chacune des 7 sources non textuelles.
        self.source_key_embed = nn.Parameter(torch.empty(self.NUM_SOURCES, d))
        self.source_val_embed = nn.Parameter(torch.empty(self.NUM_SOURCES, d))
        self.source_key_norm = RMSNorm(d, config.norm_eps)
        # Projection résiduelle initialisée à zéro (contribution strictement neutre).
        self.out_proj = nn.Linear(d, d, bias=False)
        self.reset_source_fusion_parameters()

    def reset_source_fusion_parameters(self):
        with torch.no_grad():
            nn.init.normal_(self.source_key_embed, std=0.02)
            nn.init.normal_(self.source_val_embed, std=0.02)
            self.out_proj.weight.zero_()

    def forward(
        self,
        hidden: torch.Tensor,
        valid: torch.Tensor,
        source_pooled: torch.Tensor,
        source_present: torch.Tensor,
        prev_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        return_weights: bool = False,
    ):
        """Calculer le résidu de classification routé et le nouvel état ``logsumexp`` en flux.

        ``hidden`` : ``[B, T, D]`` (ou ``[B, D]`` sans texte), ``valid`` : ``[B, T]`` booléen.
        """
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(1)
            valid = torch.ones((hidden.size(0), 1), dtype=torch.bool, device=hidden.device)
        _, n_src, _ = source_pooled.shape
        d = self.d_model
        q = self.q_norm(self.query_proj(self.query_norm(hidden)))  # [B, T, D]

        present_f = source_present.to(source_pooled.dtype).unsqueeze(-1)
        h_src = F.silu(
            self.source_proj(self.source_norm(source_pooled))
            + self.source_val_embed[:n_src].to(source_pooled.dtype).unsqueeze(0)
        ) * present_f
        normed_src = self.val_norm(h_src) * present_f
        id_keys = self.source_key_norm(self.source_key_embed[:n_src]).to(normed_src.dtype)
        keys = self.k_norm(self.key_proj(normed_src) + id_keys.unsqueeze(0))  # [B, 7, D]

        with torch.autocast(device_type=q.device.type, enabled=False):
            token_scores = torch.matmul(q.float(), keys.float().transpose(-2, -1)) * (d ** -0.5)
            # Écrêtage doux (±8) par token, puis logsumexp en flux sur les positions valides.
            token_scores = 8.0 * torch.tanh(token_scores / 8.0)  # [B, T, 7]
            valid_3d = valid.unsqueeze(-1)
            masked_scores = token_scores.masked_fill(~valid_3d, -float("inf"))
            chunk_max = masked_scores.amax(dim=1)  # [B, 7]
            if prev_state is None:
                new_max = chunk_max
                safe_new_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
                cur_diff = torch.where(
                    valid_3d, token_scores - safe_new_max.unsqueeze(1), torch.zeros_like(token_scores),
                )
                new_sum = torch.where(valid_3d, torch.exp(cur_diff), torch.zeros_like(token_scores)).sum(dim=1)
            else:
                prev_max, prev_sum = prev_state
                new_max = torch.maximum(prev_max, chunk_max)
                safe_new_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
                prev_finite = torch.isfinite(prev_max)
                prev_diff = torch.where(prev_finite, prev_max - safe_new_max, torch.zeros_like(prev_max))
                prev_scale = torch.where(prev_finite, torch.exp(prev_diff), torch.zeros_like(prev_max))
                cur_diff = torch.where(
                    valid_3d, token_scores - safe_new_max.unsqueeze(1), torch.zeros_like(token_scores),
                )
                chunk_sum = torch.where(valid_3d, torch.exp(cur_diff), torch.zeros_like(token_scores)).sum(dim=1)
                new_sum = prev_sum * prev_scale + chunk_sum
            source_scores = safe_new_max + torch.log(new_sum.clamp_min(1e-12))  # [B, 7]
            any_present = source_present.any(dim=-1, keepdim=True)
            safe_mask = torch.where(any_present, source_present, torch.ones_like(source_present))
            source_scores = source_scores.masked_fill(~safe_mask, -float("inf"))
            weights = torch.softmax(source_scores, dim=-1) * any_present.float()  # [B, 7]
        routed = torch.matmul(weights.unsqueeze(1).to(normed_src.dtype), normed_src).squeeze(1)  # [B, D]
        delta = self.out_proj(routed)
        next_state = (new_max, new_sum)
        if return_weights:
            return delta, next_state, weights
        return delta, next_state


class QuantileForecastHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.horizon, self.features = config.forecast_horizon, config.series_features
        self.quantiles = config.quantiles
        self.proj = nn.Sequential(
            RMSNorm(config.d_model), nn.Linear(config.d_model, config.hidden_dim),
            nn.SiLU(), nn.Linear(config.hidden_dim, self.horizon * self.features * len(self.quantiles)),
        )
        self.tail_log_scale = (
            nn.Parameter(torch.zeros(1, 1, self.features, len(self.quantiles) - 1))
            if config.forecast_tail_power else None
        )

    def reset_tail_parameters(self):
        if self.tail_log_scale is not None:
            with torch.no_grad():
                self.tail_log_scale.zero_()

    def forward(self, pooled, mean=None, scale=None, baseline=None):
        raw = self.proj(pooled).view(-1, self.horizon, self.features, len(self.quantiles))
        # Centre médian libre et incréments positifs : aucun croisement de quantiles.
        center_index = self.quantiles.index(0.5)
        increments = F.softplus(raw[..., 1:])
        if self.tail_log_scale is not None:
            tail_mult = torch.exp(self.tail_log_scale.float().clamp(-3.0, 3.0)).to(increments.dtype)
            increments = increments * tail_mult
        offsets = torch.cat((torch.zeros_like(raw[..., :1]), increments.cumsum(-1)), -1)
        result = raw[..., :1] + offsets - offsets[..., center_index:center_index + 1]
        if mean is not None:
            result = result * scale[:, None, :, None]
            result = result + (baseline.unsqueeze(-1) if baseline is not None else mean[:, None, :, None])
        return result
