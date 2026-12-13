"""Étude de robustesse (source parasite bruitée, historiques courts, NaN) et des pertes auxiliaires.

Évalue les checkpoints entraînés sur la tâche de consigne multimodale ainsi que
l'effet séparé de la perte de texte et de l'alignement contrastif sur des paires
volontairement discordantes.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blue.config import BlueConfig  # noqa: E402
from blue.training import load_checkpoint, seed_everything  # noqa: E402
from tools.instruction_routing import (  # noqa: E402
    SignalPair,
    evaluate_mode,
    expand_pairs,
    generate_splits,
)
from tools.run_instruction_study import train_and_evaluate_variant  # noqa: E402


def _corrupt_distractor(examples: list[dict], noise_std: float, seed: int) -> list[dict]:
    """Bruit gaussien fort ajouté uniquement à la source NON demandée par la consigne."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for ex in examples:
        copy = dict(ex)
        if ex["role"] == "image":
            copy["series"] = ex["series"] + torch.randn(ex["series"].shape, generator=gen) * noise_std
        else:
            copy["images"] = ex["images"] + torch.randn(ex["images"].shape, generator=gen) * noise_std
        out.append(copy)
    return out


def _shorten_series(pairs: list[SignalPair], new_len: int) -> list[SignalPair]:
    return [
        SignalPair(
            pair_id=p.pair_id,
            image_class=p.image_class,
            series_class=p.series_class,
            image=p.image,
            series=p.series[-new_len:].clone(),
            future=p.future,
            image_prompt=p.image_prompt,
            series_prompt=p.series_prompt,
        )
        for p in pairs
    ]


def _drop_series_values(pairs: list[SignalPair], drop_rate: float, seed: int) -> list[SignalPair]:
    gen = torch.Generator().manual_seed(seed)
    out = []
    for p in pairs:
        s = p.series.clone()
        mask = torch.rand(s.shape, generator=gen) < drop_rate
        # Conserver au moins une observation par canal pour éviter une série totalement vide.
        mask[0, :] = False
        s[mask] = float("nan")
        out.append(SignalPair(
            pair_id=p.pair_id,
            image_class=p.image_class,
            series_class=p.series_class,
            image=p.image,
            series=s,
            future=p.future,
            image_prompt=p.image_prompt,
            series_prompt=p.series_prompt,
        ))
    return out


def evaluate_checkpoint_robustness(checkpoint_path: Path, pairs: list[SignalPair], config: BlueConfig) -> dict:
    model, _ = load_checkpoint(checkpoint_path)
    model.eval()
    clean_ex = expand_pairs(pairs, config, shuffle=False)
    noisy_15 = _corrupt_distractor(clean_ex, noise_std=1.5, seed=7001)
    noisy_30 = _corrupt_distractor(clean_ex, noise_std=3.0, seed=7002)
    short_16 = expand_pairs(_shorten_series(pairs, 16), config, shuffle=False)
    short_12 = expand_pairs(_shorten_series(pairs, 12), config, shuffle=False)
    nan_25 = expand_pairs(_drop_series_values(pairs, 0.25, seed=7003), config, shuffle=False)

    return {
        "clean": evaluate_mode(model, clean_ex, mode="full"),
        "noisy_distractor_std1.5": evaluate_mode(model, noisy_15, mode="full"),
        "noisy_distractor_std3.0": evaluate_mode(model, noisy_30, mode="full"),
        "short_history_16": evaluate_mode(model, short_16, mode="full"),
        "short_history_12": evaluate_mode(model, short_12, mode="full"),
        "missing_series_nan25": evaluate_mode(model, nan_25, mode="full"),
        "missing_indispensable_source": evaluate_mode(model, clean_ex, mode="mask_requested_source"),
        "missing_useless_source": evaluate_mode(model, clean_ex, mode="mask_distractor_source"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--baseline-dir", default="runs/gemini-blue-val-3seeds")
    parser.add_argument("--sf-dir", default="runs/gemini-blue-sf-sigmoid-3seeds")
    parser.add_argument("--aux-steps", type=int, default=600)
    parser.add_argument("--skip-aux", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    cfg = BlueConfig.preset("tiny")
    splits = generate_splits(cfg, train_pairs=240, val_pairs=60, test_pairs=90, seed=1000)
    val_pairs = splits["val"]

    # 1. Robustesse sur validation des checkpoints déjà entraînés (3 graines appariées).
    robustness: dict[str, dict] = {}
    variant_ckpts = {
        "baseline": (Path(args.baseline_dir), "baseline"),
        "cross_modal_fusion_2": (Path(args.baseline_dir), "cross_modal_fusion_2"),
        "source_gated_fusion": (Path(args.sf_dir), "source_gated_fusion_sigmoid"),
    }
    for vname, (folder, prefix) in variant_ckpts.items():
        per_seed = {}
        for seed in args.seeds:
            ckpt = folder / f"{prefix}-seed{seed}.pt"
            if ckpt.exists():
                per_seed[str(seed)] = evaluate_checkpoint_robustness(ckpt, val_pairs, cfg)
        if not per_seed:
            continue
        agg = {}
        scenarios = list(next(iter(per_seed.values())).keys())
        for sc in scenarios:
            pair_vals = [per_seed[s][sc]["pair_both_correct"] for s in per_seed]
            acc_vals = [per_seed[s][sc]["overall_accuracy"] for s in per_seed]
            img_vals = [per_seed[s][sc]["image_prompt_accuracy"] for s in per_seed]
            ser_vals = [per_seed[s][sc]["series_prompt_accuracy"] for s in per_seed]
            agg[sc] = {
                "pair_both_correct_mean": round(statistics.mean(pair_vals), 4),
                "overall_accuracy_mean": round(statistics.mean(acc_vals), 4),
                "image_prompt_accuracy_mean": round(statistics.mean(img_vals), 4),
                "series_prompt_accuracy_mean": round(statistics.mean(ser_vals), 4),
            }
        robustness[vname] = {"per_seed": per_seed, "mean": agg}
        print(json.dumps({"event": "robustness_done", "variant": vname, "mean": agg}), flush=True)

    # 2. Retour séparé des pertes auxiliaires (texte LM, alignement contrastif 0.05) sur validation.
    aux_results = {}
    if not args.skip_aux:
        seed = args.seeds[0]
        aux_configs = (
            ("cls_only", 0.0, False),
            ("cls_plus_text", 0.0, True),
            ("cls_plus_alignment_0.05", 0.05, False),
            ("cls_plus_text_and_alignment", 0.05, True),
        )
        base_cfg_sf = replace(cfg, alignment_weight=0.0, text_weight=0.0, mtp_weight=0.0, forecast_weight=0.0)
        seed_everything(seed)
        from blue.model import Blue
        base_model = Blue(replace(base_cfg_sf, source_gated_fusion=True))
        base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        del base_model
        for label, align_w, with_text in aux_configs:
            run_cfg = replace(
                cfg,
                alignment_weight=align_w,
                text_weight=1.0 if with_text else 0.0,
                mtp_weight=0.1 if with_text else 0.0,
                forecast_weight=0.0,
            )
            sp_ex = {
                name: expand_pairs(pairs, run_cfg, shuffle=(name == "train"), seed=1000 + i,
                                   include_text_labels=with_text)
                for i, (name, pairs) in enumerate(splits.items())
            }
            res = train_and_evaluate_variant(
                label,
                run_cfg,
                {"source_gated_fusion": True},
                sp_ex,
                seed=seed,
                steps=args.aux_steps,
                batch_size=16,
                lr=1e-3,
                warmup=20,
                weight_decay=0.01,
                eval_every=60,
                include_text_labels=with_text,
                base_state=base_state,
            )
            aux_results[label] = {
                "best_step": res["best_step"],
                "val_pair_both_correct": res["val_controls"]["full"]["pair_both_correct"],
                "val_overall_accuracy": res["val_controls"]["full"]["overall_accuracy"],
                "val_image_acc": res["val_controls"]["full"]["image_prompt_accuracy"],
                "val_series_acc": res["val_controls"]["full"]["series_prompt_accuracy"],
                "val_mask_distractor_pair": res["val_controls"]["mask_distractor_source"]["pair_both_correct"],
                "loss_terms": list(res["loss_audit"]["loss_terms"].keys()),
            }
            print(json.dumps({"event": "aux_done", "label": label, **aux_results[label]}), flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"robustness": robustness, "auxiliary_losses": aux_results}, indent=2) + "\n")
    print(json.dumps({"event": "complete", "output": str(out_path)}), flush=True)


if __name__ == "__main__":
    main()
