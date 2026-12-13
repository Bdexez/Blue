"""Benchmark et étude appariée de routage par consigne sur 3 modalités discordantes (image, série, audio).

Chaque triplet (A, B, C) vérifie A != B, B != C et A != C : l'image encode la classe A,
la série la classe B et l'audio la classe C. Trois consignes écrites distinctes sont
présentées sur les MÊMES tenseurs (images, series, audio) et évaluées par la métrique
stricte ``triple_all_three_correct`` (les 3 réponses exactes simultanément).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import torch
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blue.config import BlueConfig  # noqa: E402
from blue.data import collate_records  # noqa: E402
from blue.model import Blue  # noqa: E402
from blue.tokenizer import ByteTokenizer  # noqa: E402
from blue.training import save_checkpoint  # noqa: E402
from tools.instruction_routing import (  # noqa: E402
    CANONICAL_IMAGE_PROMPT,
    CANONICAL_SERIES_PROMPT,
    TRAIN_IMAGE_PROMPTS,
    TRAIN_SERIES_PROMPTS,
    UNSEEN_IMAGE_PROMPTS,
    UNSEEN_SERIES_PROMPTS,
    _make_image as synthesize_image,
    _make_series as synthesize_series,
    compute_macro_f1 as macro_f1_score,
)

CANONICAL_AUDIO_PROMPT = "Quelle classe décrit l'audio ?"

TRAIN_AUDIO_PROMPTS = (
    "Quelle classe décrit l'audio ?",
    "Classe de l'audio :",
    "Donne la classe de l'audio.",
    "Quel est le type de cet audio ?",
    "Lis la classe dans l'audio.",
    "Réponds avec la classe de l'audio.",
)

UNSEEN_AUDIO_PROMPTS = (
    "Identifie la classe associée à l'audio observé.",
    "Pour l'audio, quelle classe ?",
    "Dis quelle classe apparaît dans l'audio.",
    "Analyse l'audio et donne sa classe ici.",
)

ROLES = ("image", "series", "audio")


@dataclass(frozen=True)
class SignalTriple:
    triple_id: int
    image_class: int
    series_class: int
    audio_class: int
    image: torch.Tensor
    series: torch.Tensor
    audio: torch.Tensor


def synthesize_audio(config: BlueConfig, cls: int, gen: torch.Generator) -> torch.Tensor:
    """Générer un signal audio 1D multi-harmonique sous Nyquist encodant ``cls`` avec phase aléatoire."""
    audio_len = min(config.max_audio_len, max(config.audio_patch_size * 4, 64))
    t = torch.linspace(0.0, 1.0, audio_len)
    phase1 = float(torch.rand((), generator=gen).item() * 2.0 * math.pi)
    phase2 = float(torch.rand((), generator=gen).item() * 2.0 * math.pi)
    # Fréquences distinctes sous Nyquist (audio_len/2 >= 32) avec 2 harmoniques et enveloppe.
    base_hz = 2.0 + float(cls) * 1.5 + float(torch.randn((), generator=gen).item() * 0.08)
    env = 0.75 + 0.25 * torch.cos(2.0 * math.pi * (0.5 + 0.35 * cls) * t + phase2)
    wave = env * (
        torch.sin(2.0 * math.pi * base_hz * t + phase1)
        + 0.45 * torch.sin(4.0 * math.pi * base_hz * t + 0.5 * phase1)
    )
    audio = wave.unsqueeze(0).expand(config.audio_channels, -1).clone()
    audio = audio + torch.randn(audio.shape, generator=gen) * 0.05
    return audio.float()


def balanced_distinct_triples(num_classes: int, count: int, seed: int) -> list[tuple[int, int, int]]:
    """Construire ``count`` triplets ordonnés (A, B, C) tous distincts, équilibrés."""
    if num_classes < 3:
        raise ValueError("Il faut au moins 3 classes pour des triplets discordants")
    all_triples = [
        (a, b, c)
        for a in range(num_classes)
        for b in range(num_classes)
        if b != a
        for c in range(num_classes)
        if c != a and c != b
    ]
    rng = random.Random(seed)
    chosen: list[tuple[int, int, int]] = []
    while len(chosen) < count:
        block = list(all_triples)
        rng.shuffle(block)
        chosen.extend(block)
    return chosen[:count]


def generate_triples(
    config: BlueConfig,
    count: int,
    *,
    seed: int,
    start_id: int = 0,
) -> list[SignalTriple]:
    """Générer ``count`` triplets (image, série, audio) de classes toutes distinctes."""
    gen = torch.Generator().manual_seed(seed)
    specs = balanced_distinct_triples(config.num_classes, count, seed + 17)
    triples: list[SignalTriple] = []
    for idx, (img_c, ser_c, aud_c) in enumerate(specs):
        series_t, _ = synthesize_series(config, ser_c, gen)
        triples.append(
            SignalTriple(
                triple_id=start_id + idx,
                image_class=img_c,
                series_class=ser_c,
                audio_class=aud_c,
                image=synthesize_image(config, img_c, gen),
                series=series_t,
                audio=synthesize_audio(config, aud_c, gen),
            )
        )
    return triples


def generate_3mod_splits(
    config: BlueConfig,
    *,
    train_triples: int = 240,
    val_triples: int = 60,
    test_triples: int = 120,
    seed: int = 2000,
) -> dict[str, list[SignalTriple]]:
    """Construire trois partitions strictement disjointes (train / val / test)."""
    return {
        "train": generate_triples(config, train_triples, seed=seed + 101, start_id=0),
        "val": generate_triples(config, val_triples, seed=seed + 202, start_id=train_triples),
        "test": generate_triples(config, test_triples, seed=seed + 303, start_id=train_triples + val_triples),
    }


def _prompt_bank(mode: str) -> dict[str, tuple[str, ...]]:
    if mode == "canonical":
        return {
            "image": (CANONICAL_IMAGE_PROMPT,),
            "series": (CANONICAL_SERIES_PROMPT,),
            "audio": (CANONICAL_AUDIO_PROMPT,),
        }
    if mode == "varied":
        return {
            "image": TRAIN_IMAGE_PROMPTS,
            "series": TRAIN_SERIES_PROMPTS,
            "audio": TRAIN_AUDIO_PROMPTS,
        }
    if mode == "unseen":
        return {
            "image": UNSEEN_IMAGE_PROMPTS,
            "series": UNSEEN_SERIES_PROMPTS,
            "audio": UNSEEN_AUDIO_PROMPTS,
        }
    raise ValueError(f"Mode de consigne inconnu : {mode}")


def build_3mod_examples(
    triples: list[SignalTriple],
    config: BlueConfig,
    *,
    prompt_mode: str = "canonical",
    seed: int = 0,
    control: str = "full",
) -> list[dict]:
    """Construire 3 exemples par triplet partageant exactement les mêmes tenseurs (image, série, audio)."""
    tokenizer = ByteTokenizer()
    rng = random.Random(seed)
    bank = _prompt_bank(prompt_mode)
    examples: list[dict] = []
    for tr in triples:
        img_p = rng.choice(bank["image"])
        ser_p = rng.choice(bank["series"])
        aud_p = rng.choice(bank["audio"])
        if control == "rotated_prompts":
            role_prompts = (("image", ser_p, tr.image_class), ("series", aud_p, tr.series_class), ("audio", img_p, tr.audio_class))
        else:
            role_prompts = (("image", img_p, tr.image_class), ("series", ser_p, tr.series_class), ("audio", aud_p, tr.audio_class))
        for role, prompt, target in role_prompts:
            ids = torch.tensor(tokenizer.encode(prompt)[:config.max_seq_len], dtype=torch.long)
            rec: dict = {
                "triple_id": tr.triple_id,
                "role": role,
                "image_class": tr.image_class,
                "series_class": tr.series_class,
                "audio_class": tr.audio_class,
                "class_labels": torch.tensor(target, dtype=torch.long),
                "input_ids": ids,
            }
            if control == "mask_requested_source":
                if role != "image":
                    rec["images"] = tr.image
                if role != "series":
                    rec["series"] = tr.series
                if role != "audio":
                    rec["audio"] = tr.audio
            elif control == "mask_distractor_sources":
                if role == "image":
                    rec["images"] = tr.image
                elif role == "series":
                    rec["series"] = tr.series
                else:
                    rec["audio"] = tr.audio
            else:
                rec["images"] = tr.image
                rec["series"] = tr.series
                rec["audio"] = tr.audio
            examples.append(rec)
    return examples


def collate_3mod_examples(examples: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    """Collationner des exemples 3 modalités en batch prêt pour ``Blue``."""
    keys = ("input_ids", "images", "series", "audio", "class_labels")
    records = [{k: ex[k] for k in keys if k in ex} for ex in examples]
    batch = collate_records(records)
    return {k: v.to(device) for k, v in batch.items()}


def score_3mod_predictions(examples: list[dict], preds: list[int], num_classes: int) -> dict:
    """Calculer ``triple_all_three_correct``, précision par modalité et macro-F1."""
    by_triple: dict[int, dict[str, bool]] = {}
    targets: list[int] = []
    role_ok = {r: 0 for r in ROLES}
    role_n = {r: 0 for r in ROLES}
    for ex, pred in zip(examples, preds):
        t = int(ex["class_labels"].item())
        ok = pred == t
        targets.append(t)
        r = ex["role"]
        role_ok[r] += int(ok)
        role_n[r] += 1
        by_triple.setdefault(ex["triple_id"], {})[r] = ok
    n_triples = len(by_triple)
    all3 = sum(1 for d in by_triple.values() if len(d) == 3 and all(d.values()))
    return {
        "triples": n_triples,
        "examples": len(examples),
        "triple_all_three_correct": all3 / max(n_triples, 1),
        "overall_accuracy": sum(int(p == t) for p, t in zip(preds, targets)) / max(len(targets), 1),
        "macro_f1": macro_f1_score(targets, preds, num_classes),
        "image_acc": role_ok["image"] / max(role_n["image"], 1),
        "series_acc": role_ok["series"] / max(role_n["series"], 1),
        "audio_acc": role_ok["audio"] / max(role_n["audio"], 1),
    }


@torch.inference_mode()
def evaluate_3mod(
    model: Blue,
    examples: list[dict],
    device: torch.device,
    *,
    batch_size: int = 36,
) -> dict:
    """Évaluer ``model`` sur un ensemble d'exemples 3 modalités."""
    was_training = model.training
    model.eval()
    preds: list[int] = []
    try:
        # Grouper par signature de modalités présentes (utile pour mask_requested / mask_distractor).
        order = list(range(len(examples)))
        by_sig: dict[tuple[bool, bool, bool], list[int]] = {}
        for idx in order:
            ex = examples[idx]
            sig = ("images" in ex, "series" in ex, "audio" in ex)
            by_sig.setdefault(sig, []).append(idx)
        pred_map: dict[int, int] = {}
        for idxs in by_sig.values():
            for start in range(0, len(idxs), batch_size):
                chunk_ids = idxs[start:start + batch_size]
                batch = collate_3mod_examples([examples[i] for i in chunk_ids], device)
                logits = model(
                    batch["input_ids"],
                    attention_mask=batch.get("attention_mask"),
                    images=batch.get("images"),
                    series=batch.get("series"),
                    audio=batch.get("audio"),
                ).classification_logits
                for idx, p in zip(chunk_ids, logits.argmax(-1).tolist()):
                    pred_map[idx] = int(p)
        preds = [pred_map[i] for i in order]
    finally:
        model.train(was_training)
    return score_3mod_predictions(examples, preds, model.config.num_classes)


def evaluate_3mod_controls(
    model: Blue,
    triples: list[SignalTriple],
    device: torch.device,
    *,
    seed: int = 0,
) -> dict[str, dict]:
    """Évaluer les 5 contrôles diagnostiques sur un split 3 modalités."""
    cfg = model.config
    specs = (
        ("full", "canonical", "full"),
        ("unseen_formulations", "unseen", "full"),
        ("rotated_prompts", "canonical", "rotated_prompts"),
        ("mask_requested_source", "canonical", "mask_requested_source"),
        ("mask_distractor_sources", "canonical", "mask_distractor_sources"),
    )
    out = {}
    for name, pmode, ctrl in specs:
        exs = build_3mod_examples(triples, cfg, prompt_mode=pmode, seed=seed + 11, control=ctrl)
        out[name] = evaluate_3mod(model, exs, device)
    return out


def _lr_at_step(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0))))


def run_3mod_study(args) -> dict:
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    base_cfg = replace(
        BlueConfig.preset(args.preset),
        audio_enabled=True,
        alignment_weight=0.0,
    )
    splits = generate_3mod_splits(
        base_cfg,
        train_triples=args.train_triples,
        val_triples=args.val_triples,
        test_triples=args.test_triples,
        seed=args.data_seed,
    )
    variants = {
        "baseline": {},
        "source_gated_fusion": {"source_gated_fusion": True},
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []

    for seed in args.seeds:
        torch.manual_seed(seed)
        common_base = Blue(base_cfg)
        common_state = {k: v.detach().cpu().clone() for k, v in common_base.state_dict().items()}
        del common_base

        for vname, overrides in variants.items():
            cfg = replace(base_cfg, **overrides)
            torch.manual_seed(seed + 777)
            model = Blue(cfg)
            model.load_state_dict(common_state, strict=False)
            model.lm_head.weight = model.embedding.weight
            model.to(device)
            n_params = sum(p.numel() for p in model.parameters())

            train_examples = build_3mod_examples(
                splits["train"], cfg, prompt_mode="varied", seed=seed + 31, control="full",
            )
            val_canonical = build_3mod_examples(
                splits["val"], cfg, prompt_mode="canonical", seed=seed + 41, control="full",
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
            rng = random.Random(seed + 53)
            best_score = -1.0
            best_step = 0
            best_state = None
            t0 = time.perf_counter()

            for step in range(1, args.steps + 1):
                lr = _lr_at_step(step - 1, args.steps, args.lr, args.warmup)
                for g in optimizer.param_groups:
                    g["lr"] = lr
                chosen = [train_examples[rng.randrange(len(train_examples))] for _ in range(args.batch_size)]
                batch = collate_3mod_examples(chosen, device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                out = model(
                    batch["input_ids"],
                    attention_mask=batch.get("attention_mask"),
                    images=batch["images"],
                    series=batch["series"],
                    audio=batch["audio"],
                    class_labels=batch["class_labels"],
                )
                out.loss.backward()
                clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                if step % args.eval_every == 0 or step == args.steps:
                    vm = evaluate_3mod(model, val_canonical, device)
                    score = vm["triple_all_three_correct"]
                    if score > best_score or best_state is None:
                        best_score = score
                        best_step = step
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            train_s = time.perf_counter() - t0
            model.load_state_dict(best_state)
            model.lm_head.weight = model.embedding.weight
            model.to(device).eval()
            ckpt = out_dir / f"{vname}-seed{seed}.pt"
            save_checkpoint(ckpt, model, step=best_step)

            val_ctrl = evaluate_3mod_controls(model, splits["val"], device, seed=seed + 100)
            test_ctrl = evaluate_3mod_controls(model, splits["test"], device, seed=seed + 200)
            rec = {
                "variant": vname,
                "seed": seed,
                "parameters": n_params,
                "best_step": best_step,
                "train_seconds": round(train_s, 3),
                "val_controls": val_ctrl,
                "test_controls": test_ctrl,
            }
            runs.append(rec)
            print(json.dumps({
                "event": "variant_done",
                "variant": vname,
                "seed": seed,
                "best_step": best_step,
                "val_all3": round(val_ctrl["full"]["triple_all_three_correct"], 4),
                "test_all3": round(test_ctrl["full"]["triple_all_three_correct"], 4),
                "test_unseen_all3": round(test_ctrl["unseen_formulations"]["triple_all_three_correct"], 4),
                "train_s": round(train_s, 2),
            }), flush=True)

    summary = {}
    for vname in variants:
        vruns = [r for r in runs if r["variant"] == vname]
        summary[vname] = {"parameters": vruns[0]["parameters"]}
        for ctrl in ("full", "unseen_formulations", "rotated_prompts", "mask_requested_source", "mask_distractor_sources"):
            vals = [r["test_controls"][ctrl]["triple_all_three_correct"] for r in vruns]
            summary[vname][ctrl] = {
                "mean": round(statistics.mean(vals), 4),
                "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                "values": [round(v, 4) for v in vals],
            }
        f1s = [r["test_controls"]["full"]["macro_f1"] for r in vruns]
        summary[vname]["full_macro_f1"] = {
            "mean": round(statistics.mean(f1s), 4),
            "std": round(statistics.stdev(f1s), 4) if len(f1s) > 1 else 0.0,
        }
    report = {"settings": vars(args), "runs": runs, "test_summary": summary}
    (out_dir / "study_3mod.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"event": "complete", "output": str(out_dir / "study_3mod.json"), "summary": summary}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="tiny")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=18)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--train-triples", type=int, default=240)
    parser.add_argument("--val-triples", type=int, default=60)
    parser.add_argument("--test-triples", type=int, default=120)
    parser.add_argument("--data-seed", type=int, default=2000)
    parser.add_argument("--output-dir", default="runs/gemini-blue-p2-3mod")
    args = parser.parse_args()
    run_3mod_study(args)


if __name__ == "__main__":
    main()
