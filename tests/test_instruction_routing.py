"""Tests du générateur et des métriques de compréhension de consigne multimodale."""

from collections import Counter
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blue.config import BlueConfig  # noqa: E402
from blue.model import Blue  # noqa: E402
from tools.instruction_routing import (  # noqa: E402
    TRAIN_IMAGE_PROMPTS,
    TRAIN_SERIES_PROMPTS,
    UNSEEN_IMAGE_PROMPTS,
    UNSEEN_SERIES_PROMPTS,
    check_split_hygiene,
    evaluate_all_controls,
    expand_pairs,
    generate_pairs,
    generate_splits,
    score_predictions,
)


class InstructionRoutingTests(unittest.TestCase):
    def setUp(self):
        self.config = BlueConfig.preset("tiny")

    def test_determinism_and_exact_tensor_sharing(self):
        p1 = generate_pairs(self.config, 30, seed=7, prompt_mode="varied")
        p2 = generate_pairs(self.config, 30, seed=7, prompt_mode="varied")
        self.assertEqual(len(p1), 30)
        for a, b in zip(p1, p2):
            self.assertEqual((a.pair_id, a.image_class, a.series_class), (b.pair_id, b.image_class, b.series_class))
            self.assertEqual((a.image_prompt, a.series_prompt), (b.image_prompt, b.series_prompt))
            self.assertTrue(torch.equal(a.image, b.image))
            self.assertTrue(torch.equal(a.series, b.series))

        examples = expand_pairs(p1, self.config, shuffle=True, seed=11)
        by_pair = {}
        for ex in examples:
            by_pair.setdefault(ex["pair_id"], {})[ex["role"]] = ex
        self.assertEqual(len(by_pair), 30)
        for pair in by_pair.values():
            img_ex, ser_ex = pair["image"], pair["series"]
            self.assertTrue(torch.equal(img_ex["images"], ser_ex["images"]))
            self.assertTrue(torch.equal(img_ex["series"], ser_ex["series"]))
            self.assertNotEqual(int(img_ex["class_labels"]), int(ser_ex["class_labels"]))
            self.assertNotEqual(img_ex["prompt"], ser_ex["prompt"])

    def test_split_hygiene_and_unseen_disjointness(self):
        splits = generate_splits(self.config, train_pairs=60, val_pairs=30, test_pairs=30, seed=123)
        report = check_split_hygiene(splits, self.config)
        for split_name in ("train", "val", "test", "test_unseen"):
            self.assertTrue(report[split_name]["balanced_ordered_pairs"])
            self.assertEqual(report[split_name]["distinct_ordered_pairs"], 30)
        # Les formulations inédites sont strictement disjointes des formulations d'entraînement.
        self.assertTrue(set(TRAIN_IMAGE_PROMPTS).isdisjoint(UNSEEN_IMAGE_PROMPTS))
        self.assertTrue(set(TRAIN_SERIES_PROMPTS).isdisjoint(UNSEEN_SERIES_PROMPTS))
        # Équilibre exact des consignes après expansion.
        for pairs in splits.values():
            examples = expand_pairs(pairs, self.config, shuffle=True, seed=5)
            roles = Counter(ex["role"] for ex in examples)
            self.assertEqual(roles["image"], roles["series"])

    def test_scoring_oracles_and_always_image_fails_all_pairs(self):
        pairs = generate_pairs(self.config, 30, seed=42, prompt_mode="canonical")
        examples = expand_pairs(pairs, self.config, shuffle=False)

        def make_records(pred_fn):
            return [
                {
                    "pair_id": ex["pair_id"],
                    "role": ex["role"],
                    "target": int(ex["class_labels"]),
                    "image_class": ex["image_class"],
                    "series_class": ex["series_class"],
                    "prediction": pred_fn(ex),
                }
                for ex in examples
            ]

        always_image = score_predictions(make_records(lambda ex: ex["image_class"]), self.config.num_classes)
        self.assertAlmostEqual(always_image["overall_accuracy"], 0.5)
        self.assertAlmostEqual(always_image["image_prompt_accuracy"], 1.0)
        self.assertAlmostEqual(always_image["series_prompt_accuracy"], 0.0)
        self.assertAlmostEqual(always_image["pair_both_correct"], 0.0)
        self.assertAlmostEqual(always_image["pair_exactly_one_correct"], 1.0)
        self.assertAlmostEqual(always_image["image_class_on_series_prompt_rate"], 1.0)

        always_series = score_predictions(make_records(lambda ex: ex["series_class"]), self.config.num_classes)
        self.assertAlmostEqual(always_series["overall_accuracy"], 0.5)
        self.assertAlmostEqual(always_series["pair_both_correct"], 0.0)
        self.assertAlmostEqual(always_series["series_class_on_image_prompt_rate"], 1.0)

        perfect = score_predictions(make_records(lambda ex: int(ex["class_labels"])), self.config.num_classes)
        self.assertAlmostEqual(perfect["pair_both_correct"], 1.0)
        self.assertAlmostEqual(perfect["overall_accuracy"], 1.0)
        self.assertAlmostEqual(perfect["macro_f1"], 1.0)

    def test_all_controls_run_and_no_text_cannot_solve_any_pair(self):
        torch.manual_seed(0)
        model = Blue(self.config).eval()
        splits = generate_splits(self.config, train_pairs=30, val_pairs=12, test_pairs=12, seed=99)
        test_ex = expand_pairs(splits["test"], self.config, shuffle=True, seed=1)
        unseen_ex = expand_pairs(splits["test_unseen"], self.config, shuffle=True, seed=2)
        report = evaluate_all_controls(model, test_ex, unseen_examples=unseen_ex, batch_size=8)
        expected_keys = {
            "full",
            "text_only",
            "image_only",
            "series_only",
            "image_and_series_no_text",
            "swapped_prompts",
            "mask_requested_source",
            "mask_distractor_source",
            "unseen_formulations",
        }
        self.assertEqual(set(report), expected_keys)
        # Sans texte, les deux exemples d'une paire reçoivent exactement les mêmes tenseurs
        # alors que A != B : aucune paire ne peut donc recevoir deux réponses simultanément justes.
        self.assertEqual(report["image_and_series_no_text"]["pair_both_correct"], 0.0)
        self.assertEqual(report["image_only"]["pair_both_correct"], 0.0)
        self.assertEqual(report["series_only"]["pair_both_correct"], 0.0)

    def test_demo_script_runs_on_saved_checkpoint(self):
        from dataclasses import replace
        import json
        import subprocess
        import tempfile
        from blue.training import save_checkpoint

        cfg = replace(self.config, source_gated_fusion=True)
        torch.manual_seed(0)
        model = Blue(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "sf.pt"
            save_checkpoint(ckpt, model, step=1)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "demo_instruction_routing.py"),
                 "--checkpoint", str(ckpt), "--num-pairs", "2", "--threads", "1", "--json"],
                check=True, capture_output=True, text=True,
            )
            payload = json.loads(proc.stdout)
        self.assertEqual(len(payload["pairs"]), 2)
        for pair in payload["pairs"]:
            self.assertTrue(pair["identical_signal_tensors"])
            self.assertEqual(len(pair["queries"]), 2)
            for query in pair["queries"]:
                self.assertAlmostEqual(
                    query["source_weights"]["image"] + query["source_weights"]["series"], 1.0, places=3,
                )

    def test_three_modality_discordant_benchmark_and_oracles(self):
        from dataclasses import replace
        from tools.instruction_routing_3mod import (
            build_3mod_examples,
            evaluate_3mod_controls,
            generate_3mod_splits,
            score_3mod_predictions,
        )

        cfg = replace(self.config, audio_enabled=True, source_gated_fusion=True)
        splits = generate_3mod_splits(cfg, train_triples=24, val_triples=12, test_triples=12, seed=77)
        for tr in splits["test"]:
            self.assertEqual(len({tr.image_class, tr.series_class, tr.audio_class}), 3)
        exs = build_3mod_examples(splits["test"], cfg, prompt_mode="canonical", seed=3)
        self.assertEqual(len(exs), 36)
        for i in range(0, len(exs), 3):
            img_ex, ser_ex, aud_ex = exs[i:i + 3]
            self.assertTrue(torch.equal(img_ex["images"], ser_ex["images"]))
            self.assertTrue(torch.equal(img_ex["images"], aud_ex["images"]))
            self.assertTrue(torch.equal(img_ex["series"], ser_ex["series"]))
            self.assertTrue(torch.equal(img_ex["series"], aud_ex["series"]))
            self.assertTrue(torch.equal(img_ex["audio"], ser_ex["audio"]))
            self.assertTrue(torch.equal(img_ex["audio"], aud_ex["audio"]))
        # Tout raccourci mono-modalité obtient exactement 0.0 sur triple_all_three_correct.
        for key in ("image_class", "series_class", "audio_class"):
            preds = [ex[key] for ex in exs]
            self.assertEqual(score_3mod_predictions(exs, preds, cfg.num_classes)["triple_all_three_correct"], 0.0)
        oracle = [int(ex["class_labels"].item()) for ex in exs]
        self.assertEqual(score_3mod_predictions(exs, oracle, cfg.num_classes)["triple_all_three_correct"], 1.0)
        # Smoke test complet des 5 contrôles diagnostiques sur Blue.
        torch.manual_seed(0)
        model = Blue(cfg).eval()
        ctrl = evaluate_3mod_controls(model, splits["val"][:4], torch.device("cpu"), seed=5)
        self.assertEqual(
            set(ctrl),
            {"full", "unseen_formulations", "rotated_prompts", "mask_requested_source", "mask_distractor_sources"},
        )


if __name__ == "__main__":
    unittest.main()
