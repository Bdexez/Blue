"""Régressions trouvées par l'audit : état résiduel, décodage et quantification."""

import copy
import unittest
from dataclasses import replace

import torch
from torch import nn

from blue.config import BlueConfig
from blue.data import synthetic_batch
from blue.model import Blue
from blue.quantize import Int4Linear


def tiny(**changes):
    torch.manual_seed(5)
    return Blue(replace(BlueConfig.preset("tiny"), **changes))


class ResidualStateTests(unittest.TestCase):
    def test_model_can_be_copied_after_a_training_step(self):
        for changes in ({}, {"qk_residual": True, "value_residual": True},
                        {"moe_null_experts": 2}, {"gradient_checkpointing": True, "qk_residual": True}):
            with self.subTest(changes):
                model = tiny(**changes)
                batch = synthetic_batch(model.config, batch_size=2)
                model(**batch).loss.backward()
                twin = copy.deepcopy(model).eval()
                model.eval()
                with torch.no_grad():
                    self.assertTrue(torch.equal(twin(**batch).logits, model(**batch).logits))

    def test_modules_keep_no_autograd_graph_between_passes(self):
        for checkpointing in (False, True):
            model = tiny(qk_residual=True, moe_entropy_weight=0.1, gradient_checkpointing=checkpointing)
            output = model(**synthetic_batch(model.config, batch_size=2))
            for backward in (False, True):
                if backward:
                    output.loss.backward()  # Le recalcul des checkpoints ne doit rien conserver non plus.
                for module in model.modules():
                    for name, value in vars(module).items():
                        if isinstance(value, torch.Tensor):
                            self.assertFalse(value.requires_grad, f"{type(module).__name__}.{name}")


class DecodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny().eval()
        cls.ids = torch.randint(4, 200, (3, 8), generator=torch.Generator().manual_seed(1))

    def test_batched_beam_search_matches_each_row(self):
        model, ids = self.model, self.ids
        series = torch.randn(3, 8, model.config.series_features, generator=torch.Generator().manual_seed(2))
        batched = model.generate(ids, max_new_tokens=6, beam_width=3, eos_id=None, series=series)
        for row in range(3):
            single = model.generate(ids[row:row + 1], max_new_tokens=6, beam_width=3, eos_id=None,
                                    series=series[row:row + 1])
            self.assertTrue(torch.equal(batched[row:row + 1], single))

    def test_beam_rows_of_different_lengths_are_padded_with_eos(self):
        free = self.model.generate(self.ids, max_new_tokens=6, beam_width=2, eos_id=None)
        eos = int(free[0, 8])  # Premier token choisi par la première ligne.
        result = self.model.generate(self.ids, max_new_tokens=6, beam_width=2, eos_id=eos, length_penalty=0.0)
        self.assertEqual(result.size(0), 3)
        for row in result[:, 8:]:
            positions = (row == eos).nonzero()
            if positions.numel():
                self.assertTrue((row[positions[0].item():] == eos).all())

    def test_beam_search_reorders_every_cache_field(self):
        # Le contexte de l'adaptateur de prévision faisait échouer le réordonnancement.
        model = tiny(forecast_adapter_context=8, memory_slots=2, ngram_vocab_size=32, ssm_state_dim=4).eval()
        series = torch.randn(1, 20, model.config.series_features, generator=torch.Generator().manual_seed(3))
        result = model.generate(self.ids[:1], max_new_tokens=4, beam_width=3, eos_id=None, series=series)
        self.assertEqual(result.shape, (1, 12))
        prefix = model(self.ids[:1].expand(2, -1), series=series.expand(2, -1, -1), use_cache=True).cache
        swapped = Blue._reorder_cache(prefix, torch.tensor([1, 0]))
        self.assertEqual(swapped.offset, prefix.offset)
        self.assertTrue(torch.equal(swapped.forecast_adapter_context.history,
                                    prefix.forecast_adapter_context.history.flip(0)))
        self.assertTrue(torch.equal(swapped.layers[0].key, prefix.layers[0].key.flip(0)))

    def test_beam_may_be_wider_than_the_vocabulary(self):
        wide = self.model.config.vocab_size + 40
        result = self.model.generate(self.ids[:1], max_new_tokens=3, beam_width=wide, eos_id=None)
        self.assertEqual(result.shape, (1, 11))
        self.assertTrue((result[0, 8:] >= 2).all())

    def test_unsupported_options_are_refused_instead_of_ignored(self):
        image = torch.rand(1, 3, *(self.model.config.image_size,) * 2)
        for mode in ({"beam_width": 2}, {"speculative": True}, {"jacobi": True, "temperature": 0}):
            for option in ({"context_guidance_scale": 2.0, "images": image}, {"mirostat_tau": 3.0}):
                with self.subTest(mode=mode, option=list(option)), self.assertRaisesRegex(ValueError, "incompatible"):
                    self.model.generate(self.ids[:1], max_new_tokens=2, **mode, **option)
        with self.assertRaisesRegex(ValueError, "mutuellement exclusifs"):
            self.model.generate(self.ids[:1], max_new_tokens=2, beam_width=2, speculative=True)

    def test_missing_optional_context_is_accepted(self):
        for mode in ({}, {"beam_width": 2}):
            explicit = self.model.generate(self.ids[:1], max_new_tokens=3, temperature=0,
                                           attention_mask=None, images=None, **mode)
            implicit = self.model.generate(self.ids[:1], max_new_tokens=3, temperature=0, **mode)
            self.assertTrue(torch.equal(explicit, implicit))


class DispatchAndCacheTests(unittest.TestCase):
    def test_rotary_tables_follow_reloaded_frequencies_and_devices(self):
        from blue.modules import RotaryEmbedding
        rope = RotaryEmbedding(8, 10000.0)
        x = torch.randn(1, 2, 5, 8)
        first = rope(x, offset=3)
        rope.inv_freq = rope.frequencies() * 2  # Comme load_checkpoint, qui réassigne le tampon.
        second = rope(x, offset=3)
        self.assertFalse(torch.allclose(first, second))
        fresh = RotaryEmbedding(8, 10000.0)
        fresh.inv_freq = fresh.frequencies() * 2
        self.assertTrue(torch.equal(second, fresh(x, offset=3)))
        self.assertEqual(rope(x.double(), offset=3).dtype, torch.float64)

    def test_rotary_tables_built_under_inference_mode_can_train(self):
        model = tiny()
        batch = synthetic_batch(model.config, batch_size=2)
        with torch.inference_mode():
            model.eval()(**batch)
        model.train()(**batch).loss.backward()

    def test_dense_hint_matches_masked_path(self):
        model = tiny(moe_null_experts=1).eval()
        ids = torch.randint(4, 200, (2, 9))
        with torch.no_grad():
            dense = model(ids).logits
            masked = model(ids, attention_mask=torch.ones_like(ids)).logits
            prefix = model(ids[:, :5], use_cache=True)
            step = model(ids[:, 5:], cache=prefix.cache, use_cache=True).logits
        self.assertTrue(prefix.cache.dense)
        torch.testing.assert_close(dense, masked)
        torch.testing.assert_close(step, dense[:, 5:], rtol=1e-4, atol=1e-4)


class MuonGroupTests(unittest.TestCase):
    def test_muon_only_orthogonalises_linear_weights(self):
        from blue.optimizer import build_optimizer
        model = tiny(ttt_state_dim=8, residual_streams=2, tabular_enabled=True,
                     temporal_spectral_mixing=True, ngram_vocab_size=64)
        optimizer = build_optimizer(model, name="muon", lr=1e-3, weight_decay=0.0)
        linear = {id(module.weight) for module in model.modules() if isinstance(module, nn.Linear)}
        muon = [p for group in optimizer.param_groups if group["use_muon"] for p in group["params"]]
        self.assertTrue(muon)
        self.assertTrue(all(id(p) in linear for p in muon))
        names = {id(p): name for name, p in model.named_parameters()}
        adam = {names[id(p)] for group in optimizer.param_groups if not group["use_muon"] for p in group["params"]}
        for expected in ("modality", "blocks.0.ttt.ln_weight", "blocks.0.hc_attn.res_bias", "tabular.plr_freq"):
            self.assertIn(expected, adam)


class ObservedObjectiveTests(unittest.TestCase):
    CONFIGURATIONS = (
        {}, {"prediction_steps": 4, "mtp_decay": 0.5}, {"adaptive_loss_weighting": True},
        {"adaptive_loss_weighting": True, "prediction_steps": 3, "jepa_weight": 0.1},
        {"flow_matching_dim": 4}, {"moe_entropy_weight": 0.1, "lm_z_loss_weight": 0.01, "mtp_kl_weight": 0.1},
    )

    def test_single_microbatch_reproduces_the_model_loss(self):
        from blue.observed_objective import observed_objective, target_counts
        for changes in self.CONFIGURATIONS:
            with self.subTest(changes):
                model = tiny(**changes).eval()
                batch = synthetic_batch(model.config, batch_size=3)
                if changes.get("flow_matching_dim"):
                    batch["flow_targets"] = torch.randn(3, 4)
                with torch.no_grad():
                    output = model(**batch)
                    counts = target_counts(batch, model.config.prediction_steps)
                    observed = observed_objective(output, counts, counts, model.config, world=1, accumulation=1,
                                                  weight_task=model._weight_task_loss)
                torch.testing.assert_close(observed, output.loss, rtol=1e-6, atol=1e-6)

    def test_uncertainty_weights_are_trained_with_observed_normalization(self):
        from blue.observed_objective import observed_objective, target_counts
        model = tiny(adaptive_loss_weighting=True)
        batch = synthetic_batch(model.config, batch_size=3)
        counts = target_counts(batch, model.config.prediction_steps)
        observed_objective(model(**batch), counts, counts * 2, model.config, world=1, accumulation=2,
                           weight_task=model._weight_task_loss).backward()
        self.assertGreater(model.task_log_vars.grad.abs().sum().item(), 0)


class EmbeddingSearchCacheTests(unittest.TestCase):
    def write(self, path, count, generator):
        import json
        digest = "a" * 64
        with open(path, "w", encoding="utf-8") as stream:
            for index in range(count):
                stream.write(json.dumps(dict(
                    index=index, format_version=1, checkpoint_sha256=digest, dataset_sha256=digest,
                    dataset_images_sha256=None, alignment_text_view="joint", amp="none", device="cpu",
                    batch_size=4, torch_version="x",
                    vectors={"text": torch.randn(8, generator=generator).tolist()})) + "\n")

    def test_cached_and_streamed_candidates_give_the_same_neighbours(self):
        import tempfile
        from pathlib import Path
        from blue.embedding_search import search_embeddings
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.jsonl"
            self.write(path, 37, torch.Generator().manual_seed(0))
            common = dict(top_k=4, query_batch_size=5, candidate_batch_size=6, exclude_self=True)
            cached = list(search_embeddings(path, path, "text", "text", **common))
            streamed = list(search_embeddings(path, path, "text", "text", candidate_cache_bytes=0, **common))
            self.assertEqual(cached, streamed)
            self.assertEqual(len(cached), 37)

    def test_candidates_modified_after_caching_are_detected(self):
        import os
        import tempfile
        from pathlib import Path
        from blue.embedding_search import search_embeddings
        with tempfile.TemporaryDirectory() as directory:
            queries, candidates = Path(directory) / "q.jsonl", Path(directory) / "c.jsonl"
            self.write(queries, 6, torch.Generator().manual_seed(1))
            self.write(candidates, 6, torch.Generator().manual_seed(2))
            search = search_embeddings(queries, candidates, "text", "text", top_k=2, query_batch_size=2)
            next(search)
            stat = candidates.stat()
            os.utime(candidates, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
            with self.assertRaisesRegex(ValueError, "modifié"):
                list(search)


class BatchedPredictTests(unittest.TestCase):
    def test_batched_predictions_match_one_example_at_a_time(self):
        import json
        import tempfile
        from pathlib import Path
        from blue.cli import main
        from blue.training import save_checkpoint
        model = tiny()
        generator = torch.Generator().manual_seed(3)
        rows = []
        for index in range(7):
            row = {"class_label": index % 3}
            if index != 3:  # Une ligne sans texte coupe le regroupement consécutif.
                row["text"] = "Signal " * (1 + index % 3)
            row["series"] = torch.randn(6 + index, model.config.series_features, generator=generator).tolist()
            rows.append(row)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, data = root / "model.pt", root / "data.jsonl"
            save_checkpoint(checkpoint, model)
            data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            results = {}
            for size in (1, 4):
                output = root / f"predictions-{size}.jsonl"
                main(["predict", "--checkpoint", str(checkpoint), "--data", str(data), "--output", str(output),
                      "--batch-size", str(size), "--max-new-tokens", "2"])
                results[size] = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([row["index"] for row in results[4]], list(range(7)))
        for single, batched in zip(results[1], results[4]):
            self.assertEqual(single.keys(), batched.keys())
            self.assertEqual(single["class_id"], batched["class_id"])
            self.assertEqual(single.get("generated_text"), batched.get("generated_text"))
            torch.testing.assert_close(torch.tensor(batched["forecast"]), torch.tensor(single["forecast"]),
                                       rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(torch.tensor(batched["class_probabilities"]),
                                       torch.tensor(single["class_probabilities"]), rtol=1e-4, atol=1e-5)


class GenerateSeedTests(unittest.TestCase):
    def test_seeded_generation_is_reproducible(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path
        from blue.cli import main
        from blue.training import save_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            save_checkpoint(checkpoint, tiny())
            texts = []
            for seed in (7, 7, 8):
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    main(["generate", "--checkpoint", str(checkpoint), "--max-new-tokens", "24",
                          "--temperature", "1.5", "--seed", str(seed)])
                texts.append(stream.getvalue())
        self.assertEqual(texts[0], texts[1])
        self.assertNotEqual(texts[0], texts[2])


class RecordShapeTests(unittest.TestCase):
    def test_malformed_arrays_are_rejected_with_their_line(self):
        import json
        import tempfile
        from pathlib import Path
        from blue.data import JointDataset
        config = replace(BlueConfig.preset("tiny"), pointcloud_enabled=True, video_enabled=True)
        features = config.series_features
        cases = {
            "series": {"series": list(range(features))},  # 1D : était diffusée en pas identiques.
            "future": {"series": [[0.0] * features] * 4, "future": [1.0, 2.0]},
            "points": {"points": [[1.0, 2.0]]},
            "video": {"video": [[[1.0]]]},
            "image": {"image": [[1.0]]},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            for field, record in cases.items():
                with self.subTest(field):
                    path.write_text('{"text": "ok"}\n' + json.dumps(record) + "\n", encoding="utf-8")
                    dataset = JointDataset(path, config, allow_mixed=True)
                    dataset[0]
                    with self.assertRaisesRegex(ValueError, rf"data.jsonl:2: {field} doit avoir la forme"):
                        dataset[1]

    def test_records_outside_the_model_limits_are_rejected_with_their_line(self):
        # Chaque exemple était accepté à la lecture puis refusé par le modèle, sans numéro
        # de ligne, au premier lot qui le contenait : l'entraînement s'arrêtait en cours de route.
        import json
        import tempfile
        from pathlib import Path
        from blue.data import JointDataset
        config = replace(BlueConfig.preset("tiny"), audio_enabled=True, graph_enabled=True,
                         pointcloud_enabled=True, tabular_enabled=True, tabular_cat_features=2,
                         video_enabled=True)
        c = config
        frame = [[[0.0] * c.video_size] * c.video_size]
        cases = {
            "series dépasse max_series_len": {"series": [[0.0] * c.series_features] * (c.max_series_len + 1)},
            "audio dépasse max_audio_len": {"audio": [[0.0] * (c.max_audio_len + 1)] * c.audio_channels},
            "graph_nodes dépasse max_graph_nodes": {
                "graph_nodes": [[0.0] * c.graph_node_features] * (c.max_graph_nodes + 1)},
            "points dépasse max_pointcloud_points": {"points": [[0.0] * 3] * (c.max_pointcloud_points + 1)},
            "video dépasse max_video_frames": {"video": [frame * (c.max_video_frames + 1)] * c.video_channels},
            "image doit contenir des nombres finis": {
                "image": [[[float("nan")] * c.image_size] * c.image_size] * c.image_channels},
            "points doit contenir des nombres finis": {"points": [[float("inf"), 0.0, 0.0]]},
            "tabular_num ne peut pas contenir de valeurs infinies": {
                "tabular_num": [float("inf")] * c.tabular_num_features},
            r"tabular_cat doit appartenir à \[-1": {
                "tabular_num": [0.0] * c.tabular_num_features, "tabular_cat": [0, c.tabular_cat_cardinality]},
            "tabular_cat doit être une liste d'entiers": {
                "tabular_num": [0.0] * c.tabular_num_features, "tabular_cat": [0, 1.5]},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            for message, record in cases.items():
                with self.subTest(message):
                    path.write_text('{"text": "ok"}\n' + json.dumps(record) + "\n", encoding="utf-8")
                    dataset = JointDataset(path, config, allow_mixed=True)
                    dataset[0]
                    with self.assertRaisesRegex(ValueError, rf"data.jsonl:2: {message}"):
                        dataset[1]
            # Valeurs limites admises : longueur maximale, null et flottant entier en catégorie.
            path.write_text(json.dumps({
                "series": [[0.0] * c.series_features] * c.max_series_len,
                "tabular_num": [None] * c.tabular_num_features, "tabular_cat": [None, 2.0]}) + "\n",
                encoding="utf-8")
            item = JointDataset(path, config)[0]
            self.assertEqual(item["tabular_cat"].tolist(), [-1, 2])
            # Modalité désactivée dans la configuration du modèle.
            path.write_text(json.dumps({"audio": [[0.0] * 8] * c.audio_channels}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "data.jsonl:1: audio nécessite audio_enabled=True"):
                JointDataset(path, BlueConfig.preset("tiny"))[0]


class ExtraModalityCoverageTests(unittest.TestCase):
    def test_split_audit_compares_and_accepts_every_input_modality(self):
        import json
        import tempfile
        from pathlib import Path
        from blue.split_audit import audit_splits
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.jsonl").write_text(json.dumps({"text": "x", "audio": [[0.1, 0.2]]}) + "\n")
            (root / "b.jsonl").write_text(json.dumps({"text": "x", "audio": [[0.9, 0.8]]}) + "\n")
            (root / "c.jsonl").write_text(json.dumps({"tabular_num": [1, 2]}) + "\n")
            report = audit_splits({"train": root / "a.jsonl", "test": root / "b.jsonl"})
            self.assertEqual(report["pairs"][0]["shared_unique_records"], 0)  # Audio différent : pas un doublon.
            audit_splits({"train": root / "c.jsonl", "test": root / "a.jsonl"})  # Jeu tabulaire seul accepté.

    def test_calibration_signature_includes_extra_modalities(self):
        from blue.calibration import modality_signature
        self.assertEqual(modality_signature({"series": 0, "audio": 0}), ("series", "audio"))
        self.assertEqual(modality_signature({"input_ids": 0, "video": 0, "images": 0}), ("input_ids", "images", "video"))


class ObservedValidationLossTests(unittest.TestCase):
    def test_observed_loss_includes_every_weighted_term(self):
        from blue.evaluation import evaluate
        model = tiny(moe_entropy_weight=0.5, lm_z_loss_weight=0.1, mtp_kl_weight=0.5,
                     forecast_smoothness_weight=0.5, moe_router_orthogonality_weight=0.5)
        report = evaluate(model, [synthetic_batch(model.config, batch_size=4)])
        # Un seul lot : la moyenne par cible et la moyenne par lot coïncident.
        self.assertAlmostEqual(report["observed_loss"], report["loss"], places=4)


class LossWeightTableTests(unittest.TestCase):
    def test_every_emitted_loss_has_a_configured_weight(self):
        from blue.observed_objective import LOSS_WEIGHTS
        model = tiny(moe_entropy_weight=0.1, moe_router_orthogonality_weight=0.1, lm_z_loss_weight=0.1,
                     mtp_kl_weight=0.1, prediction_steps=3, forecast_smoothness_weight=0.1,
                     latent_diversity_weight=0.1, depth_routing_capacity=0.5, latent_reasoning_steps=2,
                     latent_reasoning_adaptive=True, flow_matching_dim=4, jepa_weight=0.1)
        batch = synthetic_batch(model.config, batch_size=3)
        batch["flow_targets"] = torch.randn(3, 4)
        emitted = set(model(**batch).losses)
        self.assertFalse(emitted - set(LOSS_WEIGHTS), "perte sans poids dans LOSS_WEIGHTS")
        config = model.config
        for attribute in LOSS_WEIGHTS.values():
            self.assertTrue(hasattr(config, attribute), attribute)


class VerifierInvariantTests(unittest.TestCase):
    def test_verify_checks_text_padding_and_gradient_checkpointing(self):
        from blue.verifier import verify_architecture
        config = replace(BlueConfig.preset("tiny"), qk_residual=True, ssm_state_dim=4, dropout=0.1)
        report = verify_architecture(config)
        self.assertTrue(report["passed"])
        for name in ("text_padding_passed", "gradient_checkpointing_passed"):
            self.assertIs(report["checks"][name], True)
        self.assertFalse(config.gradient_checkpointing)  # L'option basculée est restaurée.
        # Sur CPU, le calcul est déterministe : aucun bruit mesuré, écart nul exigé à 1e-4 près.
        self.assertEqual(report["checks"]["gradient_checkpointing_noise_rel_diff"], 0.0)


class LeftPaddingTests(unittest.TestCase):
    def test_left_padded_rows_match_unpadded_rows(self):
        for changes in ({"attention_sinks": 2}, {"attention_sinks": 2, "kv_lora_rank": 16},
                        {"dynamic_attn_scale": True}, {"attention_sinks": 1, "sliding_window": 3, "global_every": 2},
                        {"nsa_block_size": 2}, {"nsa_block_size": 2, "differential_attention": True}):
            with self.subTest(changes):
                model = tiny(**changes).eval()
                with torch.no_grad():  # Paramètres non neutres : sinks et échelle dépendent des positions.
                    for module in model.modules():
                        if getattr(module, "pos_temp_alpha", None) is not None:
                            module.pos_temp_alpha.fill_(2.0)
                        if getattr(module, "sink_v", None) is not None:
                            module.sink_v.normal_()
                        if type(module).__name__ == "CompressedBlockSparseAttention":
                            module.gate.fill_(3.0)
                first = torch.randint(4, 200, (1, 8), generator=torch.Generator().manual_seed(1))
                second = torch.randint(4, 200, (1, 5), generator=torch.Generator().manual_seed(2))
                ids = torch.cat((first, torch.cat((torch.zeros(1, 3, dtype=torch.long), second), 1)))
                mask = torch.ones_like(ids, dtype=torch.bool)
                mask[1, :3] = False
                with torch.no_grad():
                    padded = model(ids, attention_mask=mask).logits[1, 3:]
                    alone = model(second).logits[0]
                torch.testing.assert_close(padded, alone, rtol=1e-4, atol=1e-5)
                batched = model.generate(ids, attention_mask=mask, max_new_tokens=6, temperature=0, eos_id=None)
                single = model.generate(second, max_new_tokens=6, temperature=0, eos_id=None)
                self.assertTrue(torch.equal(batched[1, 8:], single[0, 5:]))


class MatmulPrecisionOptionTests(unittest.TestCase):
    def test_global_option_sets_float32_matmul_precision(self):
        import contextlib
        import io
        from blue.cli import main
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--matmul-precision", "high", "inspect", "--preset", "tiny"])
            self.assertEqual(torch.get_float32_matmul_precision(), "high")
        finally:
            torch.set_float32_matmul_precision("highest")


class ExportProtectionTests(unittest.TestCase):
    def test_export_refuses_to_overwrite_its_source(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path
        from blue.cli import main
        from blue.training import save_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "latest.pt"
            save_checkpoint(checkpoint, tiny(), step=3, trainer={"seed": 1})
            before = checkpoint.read_bytes()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["export", "--checkpoint", str(checkpoint), "--output", str(checkpoint)])
            self.assertEqual(checkpoint.read_bytes(), before)


class CommandLineErrorTests(unittest.TestCase):
    def test_usage_errors_print_a_message_without_traceback(self):
        import os
        import subprocess
        import sys
        environment = {key: value for key, value in os.environ.items() if key != "BLUE_TRACEBACK"}
        run = subprocess.run([sys.executable, "-m", "blue", "generate", "--checkpoint", "absent.pt"],
                             capture_output=True, text=True, env=environment)
        self.assertEqual(run.returncode, 2)
        self.assertIn("blue : erreur :", run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        run = subprocess.run([sys.executable, "-m", "blue", "generate", "--checkpoint", "absent.pt"],
                             capture_output=True, text=True, env=dict(environment, BLUE_TRACEBACK="1"))
        self.assertIn("Traceback", run.stderr)


class AutomaticResumeTests(unittest.TestCase):
    def test_auto_resume_starts_fresh_then_continues_exactly(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path
        from blue.cli import main
        common = ["--threads", "1", "train", "--preset", "tiny", "--steps", "6", "--batch-size", "2",
                  "--eval-every", "6", "--save-every", "1"]
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            full, split = Path(directory) / "full", Path(directory) / "split"
            main(common + ["--output", str(full)])
            main(common + ["--output", str(split), "--resume", "auto", "--stop-after", "3"])
            self.assertEqual(torch.load(split / "latest.pt", weights_only=True)["step"], 3)
            main(common + ["--output", str(split), "--resume", "auto"])
            expected = torch.load(full / "latest.pt", weights_only=True)
            resumed = torch.load(split / "latest.pt", weights_only=True)
        self.assertEqual(resumed["step"], 6)
        for name, value in expected["model"].items():
            self.assertTrue(torch.equal(value, resumed["model"][name]), name)


class MutatedConfigurationTests(unittest.TestCase):
    def test_model_revalidates_a_configuration_changed_after_creation(self):
        for name, value in (("n_heads", 5), ("top_k", 99), ("quantiles", (0.1, 0.9)), ("differential_attention", 1)):
            with self.subTest(name):
                config = BlueConfig.preset("tiny")
                setattr(config, name, value)
                with self.assertRaises(ValueError):
                    Blue(config)
        config = BlueConfig.preset("tiny")
        config.flow_matching_dim = 8  # Modification valide, comme dans l'exemple du README.
        self.assertIsNotNone(Blue(config).flow_head)


class QuantizationRangeTests(unittest.TestCase):
    def test_int4_scales_stay_positive_and_finite(self):
        for magnitude in (0.0, 1e-12, 1e-7, 1e-3, 1.0, 1e6):
            with self.subTest(magnitude):
                layer = nn.Linear(32, 4, bias=False)
                nn.init.constant_(layer.weight, magnitude)
                packed = Int4Linear.from_linear(layer)
                self.assertTrue((packed.weight_scale > 0).all())
                self.assertTrue(torch.isfinite(packed.weight_scale).all())
                self.assertTrue(torch.isfinite(packed.dequantized_weight()).all())


if __name__ == "__main__":
    unittest.main()


class CausalConvDecodeTests(unittest.TestCase):
    def test_single_token_weighted_sum_matches_the_convolution(self):
        from blue.modules import GatedCausalConv
        torch.manual_seed(0)
        for kernel in (2, 3, 4):
            with self.subTest(kernel=kernel):
                layer = GatedCausalConv(16, kernel)
                layer.enable_diff_branch()
                with torch.no_grad():
                    for parameter in layer.parameters():
                        parameter.normal_(0.0, 0.3)
                x = torch.randn(3, 1, 16)
                valid = torch.ones(3, 1, dtype=torch.bool)
                state = torch.randn(3, 16, kernel - 1)
                fast, fast_state = layer(x, valid, state)
                # Référence : la convolution oneDNN, appliquée à la même fenêtre.
                u, gate = layer.proj(x).chunk(2, dim=-1)
                joined = torch.cat((state, (u * valid.unsqueeze(-1)).transpose(1, 2)), -1)
                y = layer.conv(joined).transpose(1, 2)
                d1 = (joined[..., kernel - 1:] - joined[..., kernel - 2:-1]).transpose(1, 2)
                y = y + layer.vel_gain * d1
                if kernel >= 3:
                    d2 = (joined[..., kernel - 1:] - 2.0 * joined[..., kernel - 2:-1] + joined[..., kernel - 3:-2])
                    y = y + layer.acc_gain * d2.transpose(1, 2)
                expected = layer.out(torch.nn.functional.silu(y) * torch.sigmoid(gate))
                torch.testing.assert_close(fast, expected, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(fast_state, joined[..., -(kernel - 1):])
