"""Optimiseur hybride Muon (Newton-Schulz) + AdamW compatible reprise exacte."""

import math
import torch
from torch.optim import Optimizer

from .lora import DoRALinear

# beta2 = 0.95 (usage des grands modèles de langage) plutôt que 0.999 : moyenne des carrés des gradients
# adaptée plus vite. A/B sur le preset tiny, 1 500 pas, 3 graines, perte de validation : AdamW
# 0.1222/0.1198/0.1120 -> 0.0973/0.0947/0.0895, Muon 0.4717/0.4701/0.4484 -> 0.4014/0.3828/0.3721 ;
# à 4 000 pas, même perte totale (0.0662 contre 0.0656) mais perte de texte 0.0022 -> 0.0002.
# Un checkpoint repris garde les bêtas enregistrés dans l'état de son optimiseur.
ADAM_BETAS = (0.9, 0.95)


def newton_schulz_orthogonalize(matrix: torch.Tensor, *, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approcher le facteur polaire U V^T d'une matrice 2D par itération quintique.

    Coefficients quintiques (Jordan et al., 2024) garantissant la convergence rapide
    des valeurs singulières vers 1 en FP32, quel que soit le ratio m/n.
    """
    if matrix.ndim != 2:
        raise ValueError("newton_schulz_orthogonalize attend une matrice 2D")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = matrix.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    norm = x.norm()
    if norm <= eps:
        return torch.zeros_like(matrix)
    x = x / (norm + eps)
    for _ in range(steps):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    if transposed:
        x = x.T
    return x.to(matrix.dtype)


def newton_schulz_orthogonalize_batch(matrices: torch.Tensor, *, steps: int = 5, eps: float = 1e-7,
                                      dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``newton_schulz_orthogonalize`` appliquée à un lot [N, m, n] de matrices de même forme.

    ``dtype`` fixe la précision des itérations (la normalisation initiale reste en FP32) : en
    BF16, comme dans le Muon d'origine (Jordan et al., 2024), l'itération quintique n'approche
    de toute façon le facteur polaire qu'à quelques pour cent près.
    """
    if matrices.ndim != 3:
        raise ValueError("newton_schulz_orthogonalize_batch attend un lot [N, m, n]")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = matrices.float()
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(1, 2)
    norm = x.flatten(1).norm(dim=1)[:, None, None]
    x = (x / (norm + eps)).to(dtype)
    for _ in range(steps):
        # Coefficients portés par les produits (beta, alpha) : pas de noyaux élément par élément séparés.
        gram = torch.bmm(x, x.transpose(1, 2))
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    x = x.float()
    if transposed:
        x = x.transpose(1, 2)
    # Comme la version par matrice : une matrice de norme négligeable donne une mise à jour nulle.
    return torch.where(norm <= eps, torch.zeros_like(x), x).to(matrices.dtype)


def _ns_dtype(device: torch.device) -> torch.dtype:
    """Itérations en BF16 sur les GPU qui le calculent nativement (Ampere et suivants) : pas Muon
    du preset small 61 -> 38 ms, pertes de validation identiques au bruit près (3 graines × 150 pas)."""
    return torch.bfloat16 if torch.cuda.get_device_capability(device) >= (8, 0) else torch.float32


class MuonAdamW(Optimizer):
    """Muon pour les matrices cachées 2D et AdamW découplé pour les autres paramètres.

    Chaque groupe indique ``use_muon=True`` ou ``False`` ainsi que ``lr_scale``.
    L'interface standard ``Optimizer`` garantit la compatibilité avec ``GradScaler``
    et la sérialisation exacte des checkpoints.
    """

    def __init__(self, param_groups, *, lr: float = 3e-4, weight_decay: float = 0.01,
                 momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 betas: tuple[float, float] = ADAM_BETAS, eps: float = 1e-8):
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr doit être fini et > 0")
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight_decay doit être fini et >= 0")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum doit appartenir à [0, 1[")
        if type(ns_steps) is not int or ns_steps < 1:
            raise ValueError("ns_steps doit être un entier >= 1")
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, betas=betas, eps=eps, use_muon=False, lr_scale=1.0,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not any(p.is_cuda for p in params):
                # CPU : boucle par paramètre ; les opérations groupées y sont plus lentes (648 contre 583 ms).
                self._step_loop(group)
            elif group["use_muon"]:
                self._muon_step(group, params)
            else:
                self._adamw_step(group, params)
        return loss

    def _step_loop(self, group):
        """Boucle par paramètre : chemin CPU et référence des versions groupées de CUDA."""
        lr = group["lr"]
        wd = group["weight_decay"]
        use_muon = group["use_muon"]
        if use_muon:
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if p.ndim != 2:
                    raise ValueError("Les groupes Muon ne doivent contenir que des matrices 2D")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["step"] = 0
                    state["momentum_buffer"] = torch.zeros_like(p)
                state["step"] += 1
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                update = grad.add(buf, alpha=momentum) if nesterov else buf
                ortho = newton_schulz_orthogonalize(update, steps=ns_steps)
                # Mise à l'échelle RMS spectrale (Moonlight / Kimi-K2) pour aligner la norme avec AdamW.
                rms_scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * rms_scale)
        else:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "exp_avg" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                step = state["step"]
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias_c1 = 1.0 - beta1 ** step
                bias_c2 = 1.0 - beta2 ** step
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.addcdiv_(exp_avg, denom, value=-lr / bias_c1)

    def _muon_step(self, group, params):
        """CUDA : matrices de même forme traitées ensemble, un Newton-Schulz par lot au lieu d'un par matrice."""
        lr, wd, momentum = group["lr"], group["weight_decay"], group["momentum"]
        batches = {}
        for p in params:
            if p.ndim != 2:
                raise ValueError("Les groupes Muon ne doivent contenir que des matrices 2D")
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["step"] = 0
                state["momentum_buffer"] = torch.zeros_like(p)
            state["step"] += 1
            batches.setdefault((p.shape, p.dtype, p.device), []).append(p)
        for (shape, _, _), members in batches.items():
            grads = [p.grad for p in members]
            buffers = [self.state[p]["momentum_buffer"] for p in members]
            torch._foreach_mul_(buffers, momentum)
            torch._foreach_add_(buffers, grads)
            updates = torch._foreach_add(grads, buffers, alpha=momentum) if group["nesterov"] else buffers
            orthos = newton_schulz_orthogonalize_batch(torch.stack(updates), steps=group["ns_steps"],
                                                       dtype=_ns_dtype(members[0].device)).unbind(0)
            # Mise à l'échelle RMS spectrale (Moonlight / Kimi-K2) pour aligner la norme avec AdamW.
            rms_scale = 0.2 * math.sqrt(max(shape))
            if wd:
                torch._foreach_mul_(members, 1.0 - lr * wd)
            torch._foreach_add_(members, orthos, alpha=-lr * rms_scale)

    def _adamw_step(self, group, params):
        """AdamW découplé, en opérations groupées par appareil, type et nombre de pas."""
        lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
        beta1, beta2 = group["betas"]
        batches = {}
        for p in params:
            state = self.state[p]
            if "exp_avg" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            batches.setdefault((p.device, p.dtype, state["step"]), []).append(p)
        for (_, _, step), members in batches.items():
            grads = [p.grad for p in members]
            exp_avgs = [self.state[p]["exp_avg"] for p in members]
            exp_avg_sqs = [self.state[p]["exp_avg_sq"] for p in members]
            torch._foreach_mul_(exp_avgs, beta1)
            torch._foreach_add_(exp_avgs, grads, alpha=1.0 - beta1)
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - beta2)
            bias_c1 = 1.0 - beta1 ** step
            bias_c2 = 1.0 - beta2 ** step
            denom = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denom, math.sqrt(bias_c2))
            torch._foreach_add_(denom, eps)
            if wd:
                torch._foreach_mul_(members, 1.0 - lr * wd)
            torch._foreach_addcdiv_(members, exp_avgs, denom, value=-lr / bias_c1)


def _split_decay(groups, model, decay_all):
    """Séparer de chaque groupe les paramètres sans weight decay : gains, biais et autres vecteurs, et
    l'embedding des tokens (lié à la tête de sortie). Tirer un gain de normalisation vers zéro n'a pas de
    sens ; A/B sur le preset tiny (1 500 pas, 3 graines) : perte de validation 0.1191 -> 0.1184 avec
    weight_decay=0.01 et 0.1255 -> 0.1204 avec 0.1, meilleure pour chaque graine. ``decay_all`` garde
    l'ancienne règle (reprise d'un checkpoint antérieur)."""
    if decay_all:
        return groups
    exempt = {id(model.embedding.weight)}
    split = []
    for group in groups:
        decayed = [p for p in group["params"] if p.ndim >= 2 and id(p) not in exempt]
        kept = [p for p in group["params"] if not (p.ndim >= 2 and id(p) not in exempt)]
        split.append({**group, "params": decayed})
        if kept:
            split.append({**group, "params": kept, "weight_decay": 0.0})
    return split


def build_optimizer(model, *, name: str = "adamw", lr: float, weight_decay: float, decay_all: bool = False):
    """Construire AdamW ou MuonAdamW en préservant lr_scale=10 pour les projections temporelles."""
    if name not in ("adamw", "muon"):
        raise ValueError("optimizer doit être adamw ou muon")
    temporal_parameters = [p for p in model.temporal.forecast_skip.parameters() if p.requires_grad]
    if model.temporal.statistics_proj is not None:
        temporal_parameters.extend(p for p in model.temporal.statistics_proj.parameters() if p.requires_grad)
    temporal_ids = {id(p) for p in temporal_parameters}
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Aucun paramètre entraînable dans le modèle")
    if name == "adamw":
        groups = _split_decay([
            {"params": [p for p in trainable if id(p) not in temporal_ids], "lr_scale": 1.0},
            {"params": temporal_parameters, "lr_scale": 10.0},
        ], model, decay_all)
        # Version fusionnée (un noyau pour tous les paramètres) : pas d'optimiseur du preset small
        # 10.9 -> 4.1 ms sur GPU, 103 -> 29 ms sur CPU. Un checkpoint restaure ses propres réglages.
        fused = all(p.is_floating_point() and p.device.type in ("cpu", "cuda") for p in trainable)
        return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, weight_decay=weight_decay,
                                 betas=ADAM_BETAS, fused=fused or None)
    # Muon orthogonalise des matrices de projection. Les gains, biais, embeddings,
    # positions, coefficients et autres tableaux 2D qui ne sont pas des poids
    # linéaires suivent AdamW : une mise à jour orthogonale de RMS fixe n'y a pas de sens.
    matrix_ids = set()
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            matrix_ids.add(id(module.weight))
        elif isinstance(module, DoRALinear):
            matrix_ids.update((id(module.lora_a), id(module.lora_b)))
    # Poids lié à l'embedding : une table de correspondance, pas une projection.
    matrix_ids.discard(id(model.lm_head.weight))
    matrix_ids.discard(id(model.embedding.weight))
    muon_params, adamw_params = [], []
    for p in trainable:
        if id(p) in temporal_ids:
            continue
        if p.ndim == 2 and id(p) in matrix_ids:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    groups = _split_decay([
        {"params": muon_params, "lr_scale": 1.0, "use_muon": True},
        {"params": adamw_params, "lr_scale": 1.0, "use_muon": False},
        {"params": temporal_parameters, "lr_scale": 10.0, "use_muon": False},
    ], model, decay_all)
    return MuonAdamW([g for g in groups if g["params"]], lr=lr, weight_decay=weight_decay)
