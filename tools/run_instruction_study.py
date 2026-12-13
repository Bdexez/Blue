"""Protocole contrôlé d'entraînement et de diagnostic sur la tâche de consigne multimodale.

Toutes les variantes partagent les mêmes partitions, les mêmes lots dans le même
ordre, le même budget d'étapes et les mêmes poids initiaux pour tous les paramètres
communs. La sélection du meilleur point se fait sur validation ; le jeu de test
final reste réservé aux comparaisons figées.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import statistics
import sys
import time
import tracemalloc

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blue.config import BlueConfig  # noqa: E402
from blue.gradient_clipping import clip_grad_norm  # noqa: E402
from blue.model import Blue  # noqa: E402
from blue.optimizer import build_optimizer  # noqa: E402
from blue.training import learning_rate, seed_everything  # noqa: E402
from tools.instruction_routing import (  # noqa: E402
    check_split_hygiene,
    collate_instruction_examples,
    evaluate_all_controls,
    evaluate_mode,
    expand_pairs,
    generate_splits,
)


def count_parameters(model: Blue) -> int:
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        ptr = param.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += param.numel()
    return total


def build_variant_model(
    base_config: BlueConfig,
    overrides: dict,
    *,
    seed: int,
    base_state: dict[str, torch.Tensor] | None = None,
    device: torch.device,
) -> Blue:
    """Construire une variante en copiant exactement les poids communs du modèle témoin."""
    cfg = replace(base_config, **overrides)
    seed_everything(seed)
    model = Blue(cfg)
    if base_state is not None:
        own_state = model.state_dict()
        shared = {
            k: v.clone()
            for k, v in base_state.items()
            if k in own_state and own_state[k].shape == v.shape
        }
        model.load_state_dict(shared, strict=False)
        # Rétablir le partage de poids embedding / lm_head.
        model.lm_head.weight = model.embedding.weight
    return model.to(device)


def module_grad_norms(model: Blue) -> dict[str, float]:
    buckets: dict[str, float] = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        top = name.split(".", 1)[0]
        buckets[top] = buckets.get(top, 0.0) + float(param.grad.detach().float().square().sum().item())
    return {k: v ** 0.5 for k, v in sorted(buckets.items())}


def verify_active_loss(output, config: BlueConfig) -> dict:
    """Vérifier explicitement les termes qui composent output.loss."""
    active = {k: float(v.detach().item()) for k, v in output.losses.items()}
    reconstructed = (
        config.balance_weight * active.get("balance", 0.0)
        + config.router_z_weight * active.get("router_z", 0.0)
        + config.classification_weight * active.get("classification", 0.0)
        + config.text_weight * active.get("text", 0.0)
        + config.mtp_weight * active.get("multi_token", 0.0)
        + config.forecast_weight * active.get("forecast", 0.0)
        + config.alignment_weight * active.get("alignment", 0.0)
    )
    reported = float(output.loss.detach().item()) if output.loss is not None else 0.0
    return {
        "loss_terms": active,
        "reported_total": reported,
        "reconstructed_total": reconstructed,
        "abs_diff": abs(reported - reconstructed),
    }


def make_epoch_batches(examples: list[dict], batch_size: int, seed: int, epoch: int) -> list[list[dict]]:
    indices = list(range(len(examples)))
    random.Random(seed + epoch * 9973).shuffle(indices)
    return [
        [examples[i] for i in indices[start:start + batch_size]]
        for start in range(0, len(indices), batch_size)
    ]


def overfit_minibatch_check(
    config: BlueConfig,
    examples: list[dict],
    *,
    steps: int = 120,
    lr: float = 3e-3,
    seed: int = 42,
    device: str | torch.device = "cpu",
    include_text_labels: bool = False,
) -> dict:
    """Vérifier que le modèle mémorise un mini-lot de 8 paires (16 exemples)."""
    device = torch.device(device)
    subset = examples[:16]
    # S'assurer que l'on prend 8 paires complètes (16 exemples).
    by_pair: dict[int, list[dict]] = {}
    for ex in examples:
        by_pair.setdefault(ex["pair_id"], []).append(ex)
    picked: list[dict] = []
    for pair_id in sorted(by_pair)[:8]:
        picked.extend(by_pair[pair_id])
    subset = picked

    seed_everything(seed)
    model = Blue(config).to(device)
    model.train()
    optimizer = build_optimizer(model, name="adamw", lr=lr, weight_decay=0.0)
    batch, _ = collate_instruction_examples(
        subset, mode="full", include_text_labels=include_text_labels, device=device,
    )
    first_loss_audit = None
    first_grads = None
    history = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(**batch)
        if step == 0:
            first_loss_audit = verify_active_loss(out, config)
        out.loss.backward()
        if step == 0:
            first_grads = module_grad_norms(model)
        clip_grad_norm(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) in (1, 20, 40, 80, steps):
            metrics = evaluate_mode(model, subset, mode="full", batch_size=16, device=device)
            history.append({
                "step": step + 1,
                "loss": float(out.loss.detach().item()),
                "cls_loss": float(out.losses["classification"].detach().item()),
                "pair_both_correct": metrics["pair_both_correct"],
                "overall_accuracy": metrics["overall_accuracy"],
                "image_prompt_accuracy": metrics["image_prompt_accuracy"],
                "series_prompt_accuracy": metrics["series_prompt_accuracy"],
            })
    return {
        "loss_audit": first_loss_audit,
        "initial_grad_norms": first_grads,
        "history": history,
    }


def train_and_evaluate_variant(
    name: str,
    base_config: BlueConfig,
    overrides: dict,
    splits_examples: dict[str, list[dict]],
    *,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    warmup: int,
    weight_decay: float,
    eval_every: int,
    include_text_labels: bool = False,
    include_forecast_targets: bool = False,
    base_state: dict[str, torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
    evaluate_test: bool = False,
    checkpoint_path: Path | None = None,
) -> dict:
    device = torch.device(device)
    model = build_variant_model(base_config, overrides, seed=seed, base_state=base_state, device=device)
    optimizer = build_optimizer(model, name="adamw", lr=lr, weight_decay=weight_decay)
    train_examples = splits_examples["train"]
    val_examples = splits_examples["val"]

    tracemalloc.start()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    epoch = 0
    epoch_batches = make_epoch_batches(train_examples, batch_size, seed=seed, epoch=epoch)
    batch_idx = 0
    best_val_score = -1.0
    best_val_acc = -1.0
    best_step = 0
    best_state = None
    val_curve = []
    loss_audit = None
    step_grad_norms = None
    examples_seen = 0

    model.train()
    t_start = time.perf_counter()
    for step in range(steps):
        if batch_idx >= len(epoch_batches):
            epoch += 1
            epoch_batches = make_epoch_batches(train_examples, batch_size, seed=seed, epoch=epoch)
            batch_idx = 0
        chunk = epoch_batches[batch_idx]
        batch_idx += 1
        examples_seen += len(chunk)

        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, steps, lr, warmup, schedule="cosine") * group["lr_scale"]

        optimizer.zero_grad(set_to_none=True)
        batch, _ = collate_instruction_examples(
            chunk, mode="full", include_text_labels=include_text_labels, device=device,
        )
        if not include_forecast_targets:
            batch.pop("forecast_targets", None)
        out = model(**batch)
        if step == 0:
            loss_audit = verify_active_loss(out, model.config)
        out.loss.backward()
        if step == 0:
            step_grad_norms = module_grad_norms(model)
        clip_grad_norm(model.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            val_metrics = evaluate_mode(model, val_examples, mode="full", batch_size=32, device=device)
            pair_score = val_metrics["pair_both_correct"]
            acc = val_metrics["overall_accuracy"]
            val_curve.append({
                "step": step + 1,
                "train_cls_loss": float(out.losses["classification"].detach().item()),
                "val_pair_both_correct": pair_score,
                "val_overall_accuracy": acc,
                "val_image_acc": val_metrics["image_prompt_accuracy"],
                "val_series_acc": val_metrics["series_prompt_accuracy"],
            })
            if (pair_score, acc) > (best_val_score, best_val_acc):
                best_val_score = pair_score
                best_val_acc = acc
                best_step = step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - t_start
    _, peak_cpu_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_gpu_mib = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None
    )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.lm_head.weight = model.embedding.weight
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format_version": 1, "config": model.config.to_dict(), "model": model.state_dict(),
                    "step": best_step, "trainer": {"seed": seed, "variant": name}}, checkpoint_path)

    # Mesure de latence d'inférence sur le jeu de validation (mode full).
    model.eval()
    val_batch, _ = collate_instruction_examples(val_examples[:32], mode="full", device=device)
    with torch.inference_mode():
        model(**val_batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(5):
            model(**val_batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        infer_ms_per_example = (time.perf_counter() - t0) * 1000.0 / (5 * len(val_examples[:32]))

    val_controls = evaluate_all_controls(model, val_examples, batch_size=32, device=device)
    result = {
        "variant": name,
        "seed": seed,
        "overrides": overrides,
        "parameters": count_parameters(model),
        "best_step": best_step,
        "train_seconds": round(train_seconds, 3),
        "examples_per_second": round(examples_seen / max(train_seconds, 1e-6), 2),
        "infer_ms_per_example": round(infer_ms_per_example, 4),
        "peak_cpu_mib": round(peak_cpu_bytes / (1024 ** 2), 2),
        "peak_gpu_mib": round(peak_gpu_mib, 2) if peak_gpu_mib is not None else None,
        "loss_audit": loss_audit,
        "initial_grad_norms": step_grad_norms,
        "val_curve": val_curve,
        "val_controls": val_controls,
    }
    if evaluate_test:
        result["test_controls"] = evaluate_all_controls(
            model,
            splits_examples["test"],
            unseen_examples=splits_examples["test_unseen"],
            batch_size=32,
            device=device,
        )
    return result


def summarize_paired_runs(runs: list[dict], baseline_name: str, split_key: str = "val_controls") -> dict:
    by_variant: dict[str, list[dict]] = {}
    for run in runs:
        by_variant.setdefault(run["variant"], []).append(run)
    base_by_seed = {r["seed"]: r for r in by_variant.get(baseline_name, [])}
    summary = {}
    for variant, items in by_variant.items():
        items = sorted(items, key=lambda r: r["seed"])
        pair_scores = [r[split_key]["full"]["pair_both_correct"] for r in items]
        accs = [r[split_key]["full"]["overall_accuracy"] for r in items]
        f1s = [r[split_key]["full"]["macro_f1"] for r in items]
        deltas = [
            r[split_key]["full"]["pair_both_correct"] - base_by_seed[r["seed"]][split_key]["full"]["pair_both_correct"]
            for r in items
            if r["seed"] in base_by_seed
        ]
        entry = {
            "parameters": items[0]["parameters"],
            "pair_both_correct_per_seed": {str(r["seed"]): r[split_key]["full"]["pair_both_correct"] for r in items},
            "pair_both_correct_mean": statistics.mean(pair_scores),
            "pair_both_correct_std": statistics.stdev(pair_scores) if len(pair_scores) > 1 else 0.0,
            "overall_accuracy_mean": statistics.mean(accs),
            "macro_f1_mean": statistics.mean(f1s),
            "paired_delta_vs_baseline": deltas,
            "paired_delta_mean": statistics.mean(deltas) if deltas else None,
            "paired_delta_std": statistics.stdev(deltas) if len(deltas) > 1 else 0.0,
            "examples_per_second_mean": statistics.mean(r["examples_per_second"] for r in items),
            "infer_ms_per_example_mean": statistics.mean(r["infer_ms_per_example"] for r in items),
        }
        if "unseen_formulations" in items[0][split_key]:
            unseen = [r[split_key]["unseen_formulations"]["pair_both_correct"] for r in items]
            entry["unseen_pair_both_correct_mean"] = statistics.mean(unseen)
            entry["unseen_pair_both_correct_std"] = statistics.stdev(unseen) if len(unseen) > 1 else 0.0
        summary[variant] = entry
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="tiny")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=30)
    parser.add_argument("--train-pairs", type=int, default=240)
    parser.add_argument("--val-pairs", type=int, default=60)
    parser.add_argument("--test-pairs", type=int, default=90)
    parser.add_argument("--data-seed", type=int, default=1000)
    parser.add_argument("--train-prompt-mode", choices=("canonical", "varied"), default="varied")
    parser.add_argument("--alignment-weight", type=float, default=0.0)
    parser.add_argument("--include-text-labels", action="store_true")
    parser.add_argument("--overfit-check", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--variants-json", default=None, help="JSON dict {nom: {overrides...}}")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_config = replace(
        BlueConfig.preset(args.preset),
        alignment_weight=args.alignment_weight,
        text_weight=1.0 if args.include_text_labels else 0.0,
        mtp_weight=0.1 if args.include_text_labels else 0.0,
        forecast_weight=0.0,
    )
    splits = generate_splits(
        base_config,
        train_pairs=args.train_pairs,
        val_pairs=args.val_pairs,
        test_pairs=args.test_pairs,
        seed=args.data_seed,
        train_prompt_mode=args.train_prompt_mode,
    )
    hygiene = check_split_hygiene(splits, base_config)
    splits_examples = {
        name: expand_pairs(pairs, base_config, shuffle=(name == "train"), seed=args.data_seed + i,
                           include_text_labels=args.include_text_labels)
        for i, (name, pairs) in enumerate(splits.items())
    }

    report: dict = {"settings": vars(args), "hygiene": hygiene}
    if args.overfit_check:
        report["overfit_check"] = overfit_minibatch_check(
            base_config, splits_examples["train"], steps=120, lr=3e-3, seed=args.seeds[0],
            device=device, include_text_labels=args.include_text_labels,
        )
        print(json.dumps({"event": "overfit_check", "final": report["overfit_check"]["history"][-1]}), flush=True)

    if args.variants_json is not None:
        variants = json.loads(args.variants_json)
    else:
        variants = {
            "baseline": {},
            "head_cross_pool": {"head_cross_pool": True},
            "cross_modal_fusion_1": {"cross_modal_fusion_layers": 1},
            "cross_modal_fusion_2": {"cross_modal_fusion_layers": 2},
        }

    runs = []
    for seed in args.seeds:
        seed_everything(seed)
        base_model = Blue(base_config)
        base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        del base_model
        for variant_name, overrides in variants.items():
            ckpt = out_dir / f"{variant_name}-seed{seed}.pt"
            res = train_and_evaluate_variant(
                variant_name,
                base_config,
                overrides,
                splits_examples,
                seed=seed,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                warmup=args.warmup,
                weight_decay=args.weight_decay,
                eval_every=args.eval_every,
                include_text_labels=args.include_text_labels,
                base_state=base_state,
                device=device,
                evaluate_test=args.evaluate_test,
                checkpoint_path=ckpt,
            )
            runs.append(res)
            print(json.dumps({
                "event": "variant_done",
                "variant": variant_name,
                "seed": seed,
                "best_step": res["best_step"],
                "val_pair_both_correct": round(res["val_controls"]["full"]["pair_both_correct"], 4),
                "val_acc": round(res["val_controls"]["full"]["overall_accuracy"], 4),
                "val_img_acc": round(res["val_controls"]["full"]["image_prompt_accuracy"], 4),
                "val_ser_acc": round(res["val_controls"]["full"]["series_prompt_accuracy"], 4),
                "train_s": res["train_seconds"],
                "ex_per_s": res["examples_per_second"],
            }), flush=True)

    baseline_name = next(iter(variants))
    report["runs"] = runs
    report["val_summary"] = summarize_paired_runs(runs, baseline_name, split_key="val_controls")
    if args.evaluate_test:
        report["test_summary"] = summarize_paired_runs(runs, baseline_name, split_key="test_controls")
    out_file = out_dir / "study.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "complete", "output": str(out_file)}), flush=True)


if __name__ == "__main__":
    main()
