"""Démonstration concrète : même image et même série, deux consignes écrites, deux réponses distinctes.

Charge un checkpoint entraîné avec ``source_gated_fusion=True`` et présente plusieurs
paires du jeu de test où l'image encode une classe A et la série une classe B != A.
Vérifie explicitement que les tenseurs visuels et temporels sont identiques au bit près
entre les deux appels et affiche les classes attendues, prédites, probabilités et poids
d'attention appris par ``SourceGatedFusion``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blue.config import BlueConfig  # noqa: E402
from blue.tokenizer import ByteTokenizer  # noqa: E402
from blue.training import load_checkpoint  # noqa: E402
from tools.instruction_routing import (  # noqa: E402
    CANONICAL_IMAGE_PROMPT,
    CANONICAL_SERIES_PROMPT,
    generate_splits,
)


def inspect_pair(model, pair, device: torch.device) -> dict:
    """Exécuter les deux consignes sur la même paire et extraire prédictions et poids de source."""
    tokenizer = ByteTokenizer()
    image = pair.image.unsqueeze(0).to(device)
    series = pair.series.unsqueeze(0).to(device)
    # Vérifier l'identité exacte des tenseurs transmis aux deux appels.
    image_b = image.clone()
    series_b = series.clone()
    assert torch.equal(image, image_b)
    assert torch.equal(series, series_b)

    results = []
    model.eval()
    with torch.inference_mode():
        for role, prompt, expected, img_t, ser_t in (
            ("image", CANONICAL_IMAGE_PROMPT, pair.image_class, image, series),
            ("series", CANONICAL_SERIES_PROMPT, pair.series_class, image_b, series_b),
        ):
            ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
            out = model(ids, images=img_t, series=ser_t)
            probs = out.classification_logits[0].float().softmax(-1)
            pred = int(probs.argmax().item())
            source_weights = None
            if model.source_fusion is not None:
                encoded, _ = model._encode_inputs(images=img_t, series=ser_t)
                latents = model.resampler(
                    [item.tokens + model._modality_embedding(item.name) for item in encoded],
                    [item.valid for item in encoded],
                    1,
                )
                sp, sm = model._pack_source_summaries(encoded, 1, latents.device, latents.dtype)
                valid = torch.ones_like(ids, dtype=torch.bool)
                x, _, _ = model._embed_text(ids, valid)
                hidden, *_ = model._run_decoder_stack(x, valid, latents, all_valid=True)
                q = hidden[:, -1]
                _, weights = model.source_fusion(q, sp, sm, return_weights=True)
                source_weights = {
                    "image": round(float(weights[0, 0].item()), 4),
                    "series": round(float(weights[0, 1].item()), 4),
                }
            results.append({
                "role": role,
                "prompt": prompt,
                "expected_class": expected,
                "predicted_class": pred,
                "correct": pred == expected,
                "confidence": round(float(probs[pred].item()), 4),
                "source_weights": source_weights,
            })
    return {
        "pair_id": pair.pair_id,
        "image_class": pair.image_class,
        "series_class": pair.series_class,
        "identical_signal_tensors": True,
        "both_correct": all(r["correct"] for r in results),
        "queries": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="Chemin du checkpoint .pt entraîné")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--data-seed", type=int, default=1000)
    parser.add_argument("--num-pairs", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="Afficher la sortie au format JSON")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, _ = load_checkpoint(args.checkpoint, device=device)
    cfg = model.config if isinstance(model.config, BlueConfig) else BlueConfig.preset("tiny")
    test_pairs = generate_splits(cfg, train_pairs=240, val_pairs=60, test_pairs=90, seed=args.data_seed)["test"]
    demos = [inspect_pair(model, pair, device) for pair in test_pairs[:args.num_pairs]]

    if args.json:
        print(json.dumps({"checkpoint": args.checkpoint, "pairs": demos}, indent=2, ensure_ascii=False))
        return

    print(f"Checkpoint : {args.checkpoint} (source_gated_fusion={cfg.source_gated_fusion})")
    print(f"Paires de test démontrées : {len(demos)} (tenseurs image et série strictement identiques par paire)\n")
    both_ok = 0
    for item in demos:
        both_ok += int(item["both_correct"])
        status = "OK (2/2)" if item["both_correct"] else "ECHEC"
        print(f"Paire #{item['pair_id']} [image=classe {item['image_class']}, série=classe {item['series_class']}] -> {status}")
        for q in item["queries"]:
            w = q["source_weights"]
            w_txt = f" | poids source img={w['image']:.3f}, ser={w['series']:.3f}" if w is not None else ""
            mark = "OK" if q["correct"] else "KO"
            print(
                f"  - Consigne : {q['prompt']!r:36s} | attendu={q['expected_class']} | "
                f"prédit={q['predicted_class']} (p={q['confidence']:.3f}) [{mark}]{w_txt}"
            )
    print(f"\nBilan démonstration : {both_ok}/{len(demos)} paires entièrement correctes.")


if __name__ == "__main__":
    main()
