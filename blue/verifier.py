"""Vérificateur automatique d'invariances mathématiques et d'intégrité des gradients (blue verify)."""

import torch

from .config import BlueConfig
from .data import synthetic_batch
from .model import Blue


def verify_architecture(config: BlueConfig, *, seed: int = 0, device: str = "cpu") -> dict:
    """Auditer causalité, équivalence du cache, invariances de padding/géométrie et finitude des gradients.

    Les générateurs aléatoires de l'appelant sont restaurés après l'audit.
    """
    dev = torch.device(device)
    devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return _verify(config, seed=seed, dev=dev, device=device)


def _verify(config, *, seed, dev, device):
    model = Blue(config).to(dev).eval()
    checks = {}

    # 1. Causalité stricte sur les logits texte.
    ids = torch.randint(4, config.vocab_size, (2, min(16, config.max_seq_len)), device=dev)
    split_pos = ids.size(1) // 2
    changed = ids.clone()
    changed[:, split_pos:] = (changed[:, split_pos:] + 7) % (config.vocab_size - 4) + 4
    with torch.no_grad():
        l1 = model(ids).logits
        l2 = model(changed).logits
    causality_diff = (l1[:, :split_pos] - l2[:, :split_pos]).abs().max().item()
    checks["causality_max_abs_diff"] = round(causality_diff, 8)
    checks["causality_passed"] = causality_diff <= 1e-4

    # 2. Équivalence exacte du cache incrémental (KV + Conv + SSM + TTT + Mémoire + Byte-NGrams).
    with torch.no_grad():
        p1 = model(ids[:, :split_pos], use_cache=True)
        p2 = model(ids[:, split_pos:], cache=p1.cache, use_cache=True)
    cache_diff = (torch.cat((p1.logits, p2.logits), dim=1) - l1).abs().max().item()
    checks["cache_max_abs_diff"] = round(cache_diff, 8)
    checks["cache_passed"] = cache_diff <= 2e-4

    # 3. Invariance au padding temporel et monotonie stricte des quantiles.
    s_len = min(12, config.max_series_len // 2)
    series = torch.randn(2, s_len, config.series_features, device=dev)
    s_mask = torch.ones(2, s_len, dtype=torch.bool, device=dev)
    s_pad = torch.cat((series, torch.randn(2, 3, config.series_features, device=dev) * 25.0), dim=1)
    m_pad = torch.cat((s_mask, torch.zeros(2, 3, dtype=torch.bool, device=dev)), dim=1)
    with torch.no_grad():
        o_s = model(series=series, series_mask=s_mask)
        o_p = model(series=s_pad, series_mask=m_pad)
    series_pad_diff = (o_s.forecast - o_p.forecast).abs().max().item()
    checks["series_padding_max_abs_diff"] = round(series_pad_diff, 8)
    checks["series_padding_passed"] = series_pad_diff <= 1e-4

    # 3 bis. Invariance au padding texte à droite (positions valides, classification, prévision).
    pad = torch.zeros(2, 3, dtype=torch.long, device=dev)
    if ids.size(1) + 3 <= config.max_seq_len:
        padded = torch.cat((ids, pad), dim=1)
        mask = torch.cat((torch.ones_like(ids, dtype=torch.bool), pad.bool()), dim=1)
        with torch.no_grad():
            o_t = model(ids, series=series)
            o_tp = model(padded, attention_mask=mask, series=series)
        text_pad_diff = max((o_t.logits - o_tp.logits[:, :ids.size(1)]).abs().max().item(),
                            (o_t.classification_logits - o_tp.classification_logits).abs().max().item(),
                            (o_t.forecast - o_tp.forecast).abs().max().item())
        checks["text_padding_max_abs_diff"] = round(text_pad_diff, 8)
        checks["text_padding_passed"] = text_pad_diff <= 1e-4

    min_inc = (o_s.forecast[..., 1:] - o_s.forecast[..., :-1]).min().item()
    checks["quantile_min_increment"] = round(min_inc, 8)
    checks["quantile_monotonic_passed"] = min_inc >= -1e-7

    # 4. Invariance par permutation de graphe (si activé).
    if config.graph_enabled:
        n_g = min(6, config.max_graph_nodes)
        nodes = torch.randn(2, n_g, config.graph_node_features, device=dev)
        edges = torch.randn(2, n_g, n_g, config.graph_edge_features, device=dev)
        perm = torch.randperm(n_g, device=dev)
        with torch.no_grad():
            g1 = model(graph_nodes=nodes, graph_edges=edges).classification_logits
            g2 = model(graph_nodes=nodes[:, perm], graph_edges=edges[:, perm][:, :, perm]).classification_logits
        g_diff = (g1 - g2).abs().max().item()
        checks["graph_permutation_max_abs_diff"] = round(g_diff, 8)
        checks["graph_permutation_passed"] = g_diff <= 1e-4

    # 5. Invariance géométrique rigide SE(3) sur nuages de points 3D (si activé).
    if config.pointcloud_enabled:
        n_p = min(8, config.max_pointcloud_points)
        pts = torch.randn(2, n_p, 3, device=dev)
        pf = (torch.randn(2, n_p, config.pointcloud_features, device=dev)
              if config.pointcloud_features > 0 else None)
        q_mat, _ = torch.linalg.qr(torch.randn(3, 3, device=dev))
        if torch.linalg.det(q_mat) < 0:
            q_mat[:, 0] = -q_mat[:, 0]
        trans = torch.tensor([3.5, -2.0, 1.25], device=dev)
        pts_se3 = pts @ q_mat.T + trans
        with torch.no_grad():
            pc1 = model(points=pts, point_features=pf).classification_logits
            pc2 = model(points=pts_se3, point_features=pf).classification_logits
        se3_diff = (pc1 - pc2).abs().max().item()
        checks["pointcloud_se3_max_abs_diff"] = round(se3_diff, 8)
        checks["pointcloud_se3_passed"] = se3_diff <= 1e-4

    # 6. Finitude de la perte et des gradients sur toutes les modalités actives.
    model.train()
    batch = synthetic_batch(config, batch_size=2, seed=seed + 1, device=device)
    out = model(**batch)
    loss_finite = bool(torch.isfinite(out.loss).item())
    out.loss.backward()
    grads_with_val = [p.grad for p in model.parameters() if p.grad is not None]
    grads_finite = bool(grads_with_val) and all(bool(torch.isfinite(g).all().item()) for g in grads_with_val)
    checks["loss_finite"] = loss_finite
    checks["gradients_finite"] = grads_finite
    checks["parameters_with_gradient"] = len(grads_with_val)

    # 7. Le recalcul par gradient checkpointing reproduit exactement perte et gradients.
    # Même modèle, option basculée sur place : aucune copie des poids, seules des
    # empreintes (somme et norme par paramètre) des gradients sont conservées.
    def gradient_fingerprint():
        torch.manual_seed(seed + 2)
        model.zero_grad(set_to_none=True)
        run = model(**batch)
        run.loss.backward()
        return run.loss.item(), {name: (p.grad.double().sum().item(), p.grad.double().norm().item())
                                 for name, p in model.named_parameters() if p.grad is not None}

    original = config.gradient_checkpointing
    loss_a, fingerprint_a = gradient_fingerprint()
    model.config.gradient_checkpointing = not original
    try:
        loss_b, fingerprint_b = gradient_fingerprint()
    finally:
        model.config.gradient_checkpointing = original
    # Plancher à 1e-6 fois la norme globale : un gradient mathématiquement nul (hyper-connexions
    # à flux encore identiques : 1e-12 pour une norme globale de 12) n'est que bruit d'arrondi,
    # que la division par sa propre norme transformait en écart relatif supérieur à 1 sur GPU.
    floor = max(1e-6 * sum(norm ** 2 for _, norm in fingerprint_a.values()) ** 0.5, 1e-12)

    def relative_gap(loss, fingerprint):
        return max([abs(loss_a - loss) / max(abs(loss_a), 1e-12)] + [
            abs(x - y) / max(fingerprint_a[name][1], floor)
            for name in fingerprint_a for x, y in zip(fingerprint_a[name], fingerprint.get(name, (float("nan"),) * 2))])

    checkpoint_diff = relative_gap(loss_b, fingerprint_b)
    # Écarts nuls sur CPU (calcul déterministe). Sur GPU, les additions atomiques varient d'un appel
    # à l'autre (1e-5 à 2.5e-4 sur les configurations de référence) : le même calcul refait sans
    # basculer l'option mesure ce bruit, que le recalcul ne doit pas dépasser de beaucoup. Une erreur
    # réelle de recalcul (aléa du dropout, gradient manquant) donne des écarts de 1e-1 à 1.
    noise, tolerance = 0.0, 1e-4
    if torch.device(device).type != "cpu":
        noise, tolerance = relative_gap(*gradient_fingerprint()), 5e-4
    checks["gradient_checkpointing_max_rel_diff"] = round(checkpoint_diff, 10)
    checks["gradient_checkpointing_noise_rel_diff"] = round(noise, 10)
    checks["gradient_checkpointing_passed"] = (set(fingerprint_a) == set(fingerprint_b)
                                               and checkpoint_diff <= max(tolerance, 4 * noise))

    passed = all(v for k, v in checks.items() if k.endswith("_passed") or k.endswith("_finite"))
    return {"passed": passed, "checks": checks}
