"""Référence déterministe de compréhension de consigne multimodale (image vs série).

Chaque paire de signaux associe une image encodant une classe A et une série
temporelle encodant une classe distincte B (A != B). Les deux exemples d'une
paire partagent exactement les mêmes tenseurs visuels et temporels ; seule la
consigne écrite change. Le texte ne révèle jamais la classe cible.

Score principal : proportion de paires où les deux réponses sont simultanément
correctes (classe A sur la consigne image, classe B sur la consigne série).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Iterable

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blue.config import BlueConfig  # noqa: E402
from blue.data import collate_records  # noqa: E402
from blue.tokenizer import ByteTokenizer  # noqa: E402

CANONICAL_IMAGE_PROMPT = "Quelle classe décrit l'image ?"
CANONICAL_SERIES_PROMPT = "Quelle classe décrit la série ?"

# Formulations d'entraînement dont les longueurs en octets sont appariées et
# croisées entre image et série (aucun raccourci fiable par la longueur seule).
TRAIN_IMAGE_PROMPTS = (
    CANONICAL_IMAGE_PROMPT,
    "Classe de l'image ?",
    "Indique la classe de l'image.",
    "Quel régime montre l'image ?",
    "Donne la classe correspondant à l'image.",
    "Quelle est la classe montrée par l'image ici ?",
)
TRAIN_SERIES_PROMPTS = (
    CANONICAL_SERIES_PROMPT,
    "Classe de la série ?",
    "Indique la classe de la série.",
    "Quel régime montre la série ?",
    "Donne la classe correspondant à la série.",
    "Quelle est la classe montrée par la série ?",
)

# Formulations strictement réservées au test de généralisation hors entraînement,
# avec longueurs appariées et inversées entre image et série.
UNSEEN_IMAGE_PROMPTS = (
    "Identifie la classe associée à l'image observée.",
    "Pour l'image, quelle classe ?",
    "Dis quelle classe apparaît dans l'image.",
    "Analyse l'image et donne sa classe ici.",
)
UNSEEN_SERIES_PROMPTS = (
    "Identifie la classe associée à la série ici.",
    "Pour la série, quelle classe ?",
    "Dis quelle classe est dans la série.",
    "Analyse la série et donne sa classe.",
)


@dataclass(frozen=True)
class SignalPair:
    """Paire de signaux visuel (classe A) et temporel (classe B != A)."""

    pair_id: int
    image_class: int
    series_class: int
    image: torch.Tensor
    series: torch.Tensor
    future: torch.Tensor
    image_prompt: str
    series_prompt: str


def ordered_class_pairs(num_classes: int) -> list[tuple[int, int]]:
    """Tous les couples ordonnés (A, B) avec A != B."""
    if num_classes < 2:
        raise ValueError("num_classes doit être >= 2 pour construire des paires discordantes")
    return [(a, b) for a in range(num_classes) for b in range(num_classes) if a != b]


def _make_image(config: BlueConfig, cls: int, gen: torch.Generator, *, noise_std: float = 0.03) -> torch.Tensor:
    size = config.image_size
    axis = torch.linspace(-1.0, 1.0, size)
    phase_x = torch.rand((), generator=gen).item() * 2.0 * math.pi
    phase_y = torch.rand((), generator=gen).item() * 2.0 * math.pi
    contrast = 0.75 + 0.5 * torch.rand((), generator=gen).item()
    freq = float(cls + 1)
    wave_x = torch.sin(freq * axis[None, :] * 3.0 + phase_x)
    wave_y = 0.35 * torch.cos(freq * axis[:, None] * 2.0 + phase_y)
    pattern = ((wave_x + wave_y) * contrast / 1.35 + 1.0) * 0.5
    image = pattern[None, :, :].expand(config.image_channels, size, size).clone()
    # Légère variation de teinte par canal indépendante de la classe.
    channel_bias = (torch.rand((config.image_channels, 1, 1), generator=gen) - 0.5) * 0.1
    image = image + channel_bias + torch.randn(image.shape, generator=gen) * noise_std
    return image.float()


def _make_series(
    config: BlueConfig,
    cls: int,
    gen: torch.Generator,
    *,
    series_len: int | None = None,
    noise_std: float = 0.03,
) -> tuple[torch.Tensor, torch.Tensor]:
    length = min(config.max_series_len, 32) if series_len is None else min(config.max_series_len, series_len)
    total_len = length + config.forecast_horizon
    times = torch.arange(total_len, dtype=torch.float32)[:, None]
    phase = torch.rand((1, config.series_features), generator=gen) * 2.0 * math.pi
    amplitude = 0.8 + 0.4 * torch.rand((1, config.series_features), generator=gen)
    offset = (torch.rand((1, config.series_features), generator=gen) - 0.5) * 0.6
    # Fréquences distinctes sous la limite de Nyquist (0.14 à ~0.79 rad/pas sur 6 classes),
    # combinées à une légère pente et des paramètres aléatoires indépendants de la consigne.
    frequency = 0.14 + float(cls) * 0.13
    slope = (float(cls) - (config.num_classes - 1) / 2.0) * 0.025
    sequence = amplitude * torch.sin(times * frequency + phase) + times * slope + offset
    sequence = sequence + torch.randn(sequence.shape, generator=gen) * noise_std
    return sequence[:length].float(), sequence[length:].float()


def generate_pairs(
    config: BlueConfig,
    num_pairs: int,
    *,
    seed: int = 0,
    prompt_mode: str = "canonical",
    series_len: int | None = None,
    image_noise_std: float = 0.03,
    series_noise_std: float = 0.025,
    start_pair_id: int = 0,
) -> list[SignalPair]:
    """Générer des paires équilibrées sur les couples ordonnés (A, B), A != B."""
    if num_pairs < 1:
        raise ValueError("num_pairs doit être >= 1")
    if prompt_mode not in ("canonical", "varied", "unseen"):
        raise ValueError("prompt_mode doit être canonical, varied ou unseen")
    all_pairs = ordered_class_pairs(config.num_classes)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    # Répéter les couples ordonnés de façon équilibrée puis mélanger l'ordre des paires.
    full_cycles, remainder = divmod(num_pairs, len(all_pairs))
    schedule = all_pairs * full_cycles
    if remainder:
        extra = list(all_pairs)
        rng.shuffle(extra)
        schedule.extend(extra[:remainder])
    rng.shuffle(schedule)

    if prompt_mode == "canonical":
        img_bank, ser_bank = (CANONICAL_IMAGE_PROMPT,), (CANONICAL_SERIES_PROMPT,)
    elif prompt_mode == "varied":
        img_bank, ser_bank = TRAIN_IMAGE_PROMPTS, TRAIN_SERIES_PROMPTS
    else:
        img_bank, ser_bank = UNSEEN_IMAGE_PROMPTS, UNSEEN_SERIES_PROMPTS

    pairs: list[SignalPair] = []
    for idx, (cls_a, cls_b) in enumerate(schedule):
        image = _make_image(config, cls_a, gen, noise_std=image_noise_std)
        series, future = _make_series(config, cls_b, gen, series_len=series_len, noise_std=series_noise_std)
        img_prompt = img_bank[rng.randrange(len(img_bank))]
        ser_prompt = ser_bank[rng.randrange(len(ser_bank))]
        pairs.append(SignalPair(
            pair_id=start_pair_id + idx,
            image_class=cls_a,
            series_class=cls_b,
            image=image,
            series=series,
            future=future,
            image_prompt=img_prompt,
            series_prompt=ser_prompt,
        ))
    return pairs


def generate_splits(
    config: BlueConfig,
    *,
    train_pairs: int = 180,
    val_pairs: int = 60,
    test_pairs: int = 90,
    seed: int = 1000,
    train_prompt_mode: str = "varied",
    eval_prompt_mode: str = "canonical",
) -> dict[str, list[SignalPair]]:
    """Séparer train, validation, test canonique et test formulations inédites avant toute expansion.

    Chaque partition possède des ``pair_id`` disjoints et des graines distinctes.
    """
    train = generate_pairs(
        config, train_pairs, seed=seed, prompt_mode=train_prompt_mode, start_pair_id=0,
    )
    val = generate_pairs(
        config, val_pairs, seed=seed + 10_000, prompt_mode=eval_prompt_mode, start_pair_id=train_pairs,
    )
    test = generate_pairs(
        config, test_pairs, seed=seed + 20_000, prompt_mode=eval_prompt_mode, start_pair_id=train_pairs + val_pairs,
    )
    test_unseen = generate_pairs(
        config, test_pairs, seed=seed + 30_000, prompt_mode="unseen",
        start_pair_id=train_pairs + val_pairs + test_pairs,
    )
    return {"train": train, "val": val, "test": test, "test_unseen": test_unseen}


def expand_pairs(
    pairs: list[SignalPair],
    config: BlueConfig,
    *,
    shuffle: bool = True,
    seed: int = 0,
    include_text_labels: bool = False,
    include_forecast_targets: bool = False,
) -> list[dict]:
    """Transformer chaque paire en deux exemples partageant exactement les mêmes tenseurs."""
    tokenizer = ByteTokenizer()
    examples: list[dict] = []
    for pair in pairs:
        for role, prompt, other_prompt, target in (
            ("image", pair.image_prompt, pair.series_prompt, pair.image_class),
            ("series", pair.series_prompt, pair.image_prompt, pair.series_class),
        ):
            tokens = tokenizer.encode(prompt)
            if len(tokens) > config.max_seq_len:
                tokens = tokens[:config.max_seq_len]
                tokens[-1] = ByteTokenizer.eos_id
            entry = {
                "pair_id": pair.pair_id,
                "role": role,
                "prompt": prompt,
                "swapped_prompt": other_prompt,
                "image_class": pair.image_class,
                "series_class": pair.series_class,
                "input_ids": torch.tensor(tokens, dtype=torch.long),
                "images": pair.image,
                "series": pair.series,
                "class_labels": torch.tensor(target, dtype=torch.long),
            }
            if include_forecast_targets:
                entry["forecast_targets"] = pair.future
            if not include_text_labels:
                entry["_drop_text_labels"] = True
            examples.append(entry)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(examples)
    return examples


def collate_instruction_examples(
    examples: list[dict],
    *,
    mode: str = "full",
    include_text_labels: bool = False,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], list[dict]]:
    """Assembler un lot prêt pour ``Blue.forward`` selon le mode d'évaluation ou de témoin."""
    valid_modes = (
        "full",
        "text_only",
        "image_only",
        "series_only",
        "image_and_series_no_text",
        "swapped_prompts",
        "mask_requested_source",
        "mask_distractor_source",
    )
    if mode not in valid_modes:
        raise ValueError(f"mode inconnu : {mode}. Choix : {', '.join(valid_modes)}")
    tokenizer = ByteTokenizer()
    raw_items: list[dict] = []
    meta: list[dict] = []
    for ex in examples:
        item = {"class_labels": ex["class_labels"]}
        if "forecast_targets" in ex:
            item["forecast_targets"] = ex["forecast_targets"]
        if mode == "full":
            item["input_ids"] = ex["input_ids"]
            item["images"] = ex["images"]
            item["series"] = ex["series"]
        elif mode == "text_only":
            item["input_ids"] = ex["input_ids"]
        elif mode == "image_only":
            item["images"] = ex["images"]
        elif mode == "series_only":
            item["series"] = ex["series"]
        elif mode == "image_and_series_no_text":
            item["images"] = ex["images"]
            item["series"] = ex["series"]
        elif mode == "swapped_prompts":
            swapped = ex["swapped_prompt"]
            item["input_ids"] = torch.tensor(tokenizer.encode(swapped), dtype=torch.long)
            item["images"] = ex["images"]
            item["series"] = ex["series"]
        elif mode in ("mask_requested_source", "mask_distractor_source"):
            # Ces deux modes retirent une modalité par exemple selon son rôle : ils sont
            # évalués par rôle homogène dans evaluate_instruction_routing.
            item["input_ids"] = ex["input_ids"]
            keep_image = (
                (ex["role"] == "series" and mode == "mask_requested_source")
                or (ex["role"] == "image" and mode == "mask_distractor_source")
            )
            if keep_image:
                item["images"] = ex["images"]
            else:
                item["series"] = ex["series"]
        raw_items.append(item)
        meta.append({
            "pair_id": ex["pair_id"],
            "role": ex["role"],
            "target": int(ex["class_labels"].item()),
            "image_class": ex["image_class"],
            "series_class": ex["series_class"],
        })
    batch = collate_records(raw_items)
    if not include_text_labels:
        batch.pop("labels", None)
    batch = {k: v.to(device) for k, v in batch.items()}
    return batch, meta


def compute_macro_f1(targets: list[int], predictions: list[int], num_classes: int) -> float:
    """Macro-F1 exact sur les classes présentes (ou toutes les classes configurées)."""
    f1s = []
    for cls in range(num_classes):
        tp = sum(1 for t, p in zip(targets, predictions) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(targets, predictions) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(targets, predictions) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append(2.0 * tp / denom if denom > 0 else 0.0)
    return sum(f1s) / len(f1s)


def score_predictions(records: list[dict], num_classes: int) -> dict:
    """Calculer pair_both_correct, exactitude par consigne, macro-F1 et biais de source."""
    if not records:
        raise ValueError("Aucun enregistrement à évaluer")
    targets = [r["target"] for r in records]
    preds = [r["prediction"] for r in records]
    overall_acc = sum(t == p for t, p in zip(targets, preds)) / len(records)
    macro_f1 = compute_macro_f1(targets, preds, num_classes)

    by_role = {}
    for role in ("image", "series"):
        sub = [r for r in records if r["role"] == role]
        if sub:
            r_targets = [r["target"] for r in sub]
            r_preds = [r["prediction"] for r in sub]
            acc = sum(t == p for t, p in zip(r_targets, r_preds)) / len(sub)
            f1 = compute_macro_f1(r_targets, r_preds, num_classes)
            # Fréquence à laquelle le modèle répond par la classe de la source distractrice.
            distractor_hits = sum(
                1 for r in sub
                if r["prediction"] == (r["series_class"] if role == "image" else r["image_class"])
            ) / len(sub)
            by_role[role] = {
                "count": len(sub),
                "accuracy": acc,
                "macro_f1": f1,
                "distractor_class_rate": distractor_hits,
            }

    grouped: dict[int, dict[str, dict]] = {}
    for r in records:
        grouped.setdefault(r["pair_id"], {})[r["role"]] = r
    complete_pairs = [pair for pair in grouped.values() if "image" in pair and "series" in pair]
    both_correct = 0
    one_correct = 0
    neither_correct = 0
    for pair in complete_pairs:
        img_ok = pair["image"]["prediction"] == pair["image"]["target"]
        ser_ok = pair["series"]["prediction"] == pair["series"]["target"]
        if img_ok and ser_ok:
            both_correct += 1
        elif img_ok or ser_ok:
            one_correct += 1
        else:
            neither_correct += 1
    n_pairs = len(complete_pairs)
    return {
        "examples": len(records),
        "pairs": n_pairs,
        "pair_both_correct": both_correct / n_pairs if n_pairs else None,
        "pair_exactly_one_correct": one_correct / n_pairs if n_pairs else None,
        "pair_neither_correct": neither_correct / n_pairs if n_pairs else None,
        "overall_accuracy": overall_acc,
        "macro_f1": macro_f1,
        "image_prompt_accuracy": by_role.get("image", {}).get("accuracy"),
        "series_prompt_accuracy": by_role.get("series", {}).get("accuracy"),
        "image_prompt_macro_f1": by_role.get("image", {}).get("macro_f1"),
        "series_prompt_macro_f1": by_role.get("series", {}).get("macro_f1"),
        "series_class_on_image_prompt_rate": by_role.get("image", {}).get("distractor_class_rate"),
        "image_class_on_series_prompt_rate": by_role.get("series", {}).get("distractor_class_rate"),
    }


def evaluate_mode(
    model,
    examples: list[dict],
    *,
    mode: str = "full",
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict:
    """Évaluer un modèle Blue sur un jeu d'exemples dans un mode donné."""
    was_training = model.training
    model.eval()
    records: list[dict] = []
    # Pour les modes qui masquent différemment selon le rôle, regrouper par rôle afin
    # que chaque lot partage une combinaison homogène de modalités.
    if mode in ("mask_requested_source", "mask_distractor_source"):
        groups: Iterable[list[dict]] = (
            [ex for ex in examples if ex["role"] == "image"],
            [ex for ex in examples if ex["role"] == "series"],
        )
    else:
        groups = (examples,)
    try:
        with torch.inference_mode():
            for group in groups:
                for start in range(0, len(group), batch_size):
                    chunk = group[start:start + batch_size]
                    batch, meta = collate_instruction_examples(chunk, mode=mode, device=device)
                    out = model(**batch)
                    preds = out.classification_logits.argmax(-1).cpu().tolist()
                    for info, pred in zip(meta, preds):
                        records.append({**info, "prediction": int(pred)})
    finally:
        model.train(was_training)
    return score_predictions(records, model.config.num_classes)


def evaluate_all_controls(
    model,
    examples: list[dict],
    *,
    unseen_examples: list[dict] | None = None,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, dict]:
    """Exécuter le score principal et tous les témoins exigés."""
    modes = (
        "full",
        "text_only",
        "image_only",
        "series_only",
        "image_and_series_no_text",
        "swapped_prompts",
        "mask_requested_source",
        "mask_distractor_source",
    )
    report = {
        mode: evaluate_mode(model, examples, mode=mode, batch_size=batch_size, device=device)
        for mode in modes
    }
    if unseen_examples is not None:
        report["unseen_formulations"] = evaluate_mode(
            model, unseen_examples, mode="full", batch_size=batch_size, device=device,
        )
    return report


def check_split_hygiene(splits: dict[str, list[SignalPair]], config: BlueConfig) -> dict:
    """Vérifier l'absence de fuite entre partitions, l'équilibre des couples et les longueurs."""
    seen_ids: dict[int, str] = {}
    summary = {}
    tokenizer = ByteTokenizer()
    for split_name, pairs in splits.items():
        pair_counts = Counter((p.image_class, p.series_class) for p in pairs)
        for p in pairs:
            if p.image_class == p.series_class:
                raise AssertionError(f"{split_name}: paire {p.pair_id} a A == B == {p.image_class}")
            if p.pair_id in seen_ids:
                raise AssertionError(f"Fuite de pair_id {p.pair_id} entre {seen_ids[p.pair_id]} et {split_name}")
            seen_ids[p.pair_id] = split_name
        img_lens = [len(tokenizer.encode(p.image_prompt)) for p in pairs]
        ser_lens = [len(tokenizer.encode(p.series_prompt)) for p in pairs]
        # Aucune consigne ne contient de chiffre de classe.
        for p in pairs:
            for txt in (p.image_prompt, p.series_prompt):
                if any(ch.isdigit() for ch in txt):
                    raise AssertionError(f"La consigne contient un chiffre : {txt!r}")
        expected_pairs = len(ordered_class_pairs(config.num_classes))
        balanced = (
            len(pair_counts) == expected_pairs
            and max(pair_counts.values()) - min(pair_counts.values()) <= 1
        ) if len(pairs) >= expected_pairs else True
        summary[split_name] = {
            "pairs": len(pairs),
            "distinct_ordered_pairs": len(pair_counts),
            "balanced_ordered_pairs": balanced,
            "image_prompt_token_len_range": [min(img_lens), max(img_lens)],
            "series_prompt_token_len_range": [min(ser_lens), max(ser_lens)],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="tiny")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--train-pairs", type=int, default=180)
    parser.add_argument("--val-pairs", type=int, default=60)
    parser.add_argument("--test-pairs", type=int, default=90)
    parser.add_argument("--train-prompt-mode", choices=("canonical", "varied"), default="varied")
    args = parser.parse_args()
    config = BlueConfig.preset(args.preset)
    splits = generate_splits(
        config,
        train_pairs=args.train_pairs,
        val_pairs=args.val_pairs,
        test_pairs=args.test_pairs,
        seed=args.seed,
        train_prompt_mode=args.train_prompt_mode,
    )
    report = check_split_hygiene(splits, config)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
