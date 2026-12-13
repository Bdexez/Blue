"""Tests dédiés à SourceGatedFusion (pondération apprise par source conditionnée par la consigne)."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from blue.config import BlueConfig
from blue.data import synthetic_batch
from blue.model import Blue
from blue.training import load_checkpoint, save_checkpoint
from blue.verifier import verify_architecture


class SourceGatedFusionTests(unittest.TestCase):
    def setUp(self):
        self.base_config = BlueConfig.preset("tiny")
        self.sf_config = replace(self.base_config, source_gated_fusion=True)

    def test_disabled_by_default_and_strict_bool_validation(self):
        self.assertFalse(BlueConfig().source_gated_fusion)
        self.assertFalse(self.base_config.source_gated_fusion)
        with self.assertRaises(ValueError):
            BlueConfig(source_gated_fusion=1)

    def test_strict_neutrality_at_initialization(self):
        torch.manual_seed(7)
        base_model = Blue(self.base_config).eval()
        sf_model = Blue(self.sf_config).eval()
        sf_model.load_state_dict(base_model.state_dict(), strict=False)
        sf_model.lm_head.weight = sf_model.embedding.weight
        batch = synthetic_batch(self.base_config, batch_size=3, seed=5)
        with torch.no_grad():
            o_base = base_model(**batch)
            o_sf = sf_model(**batch)
        self.assertTrue(torch.equal(o_base.logits, o_sf.logits))
        self.assertTrue(torch.equal(o_base.classification_logits, o_sf.classification_logits))
        self.assertTrue(torch.equal(o_base.forecast, o_sf.forecast))
        self.assertTrue(torch.equal(o_base.loss, o_sf.loss))

    def test_verify_causality_cache_padding_and_checkpointing(self):
        report = verify_architecture(self.sf_config, seed=0, device="cpu")
        self.assertTrue(report["passed"], report)

    def test_incremental_cache_with_multimodal_context_and_beam_search(self):
        torch.manual_seed(11)
        model = Blue(self.sf_config).eval()
        # Activer non-trivialement cls_out et fc_out pour tester le chemin complet sous cache.
        with torch.no_grad():
            model.source_fusion.out_proj.weight.normal_(std=0.05)
        batch = synthetic_batch(self.sf_config, batch_size=2, seed=13)
        ids = batch["input_ids"][:, :10]
        split = 5
        with torch.no_grad():
            full = model(ids, images=batch["images"], series=batch["series"])
            p1 = model(ids[:, :split], images=batch["images"], series=batch["series"], use_cache=True)
            p2 = model(ids[:, split:], cache=p1.cache, use_cache=True)
        self.assertLess((torch.cat((p1.logits, p2.logits), dim=1) - full.logits).abs().max().item(), 2e-4)
        self.assertLess((p2.classification_logits - full.classification_logits).abs().max().item(), 2e-4)
        self.assertLess((p2.forecast - full.forecast).abs().max().item(), 2e-4)
        # Génération gloutonne et recherche en faisceau (réordonnancement du cache source_pooled/source_present).
        greedy = model.generate(ids[:1], max_new_tokens=6, temperature=0.0, eos_id=None,
                                images=batch["images"][:1], series=batch["series"][:1])
        beam = model.generate(ids[:1], max_new_tokens=6, beam_width=3, eos_id=None,
                              images=batch["images"][:1], series=batch["series"][:1])
        self.assertEqual(greedy.shape, (1, 16))
        self.assertEqual(beam.shape, (1, 16))

    def test_missing_modalities_and_exact_absent_masking(self):
        torch.manual_seed(19)
        model = Blue(self.sf_config)
        with torch.no_grad():
            model.source_fusion.out_proj.weight.normal_(std=0.05)
        batch = synthetic_batch(self.sf_config, batch_size=3, seed=21)
        # Vérifier toutes les combinaisons avec modalités absentes (texte seul, image seule, série seule, sans texte).
        combos = (
            dict(input_ids=batch["input_ids"], labels=batch["labels"], class_labels=batch["class_labels"]),
            dict(images=batch["images"], class_labels=batch["class_labels"]),
            dict(series=batch["series"], class_labels=batch["class_labels"], forecast_targets=batch["forecast_targets"]),
            dict(images=batch["images"], series=batch["series"], class_labels=batch["class_labels"]),
            dict(input_ids=batch["input_ids"], images=batch["images"], class_labels=batch["class_labels"]),
            dict(input_ids=batch["input_ids"], series=batch["series"], class_labels=batch["class_labels"]),
        )
        for combo in combos:
            model.zero_grad(set_to_none=True)
            out = model(**combo)
            self.assertTrue(torch.isfinite(out.classification_logits).all())
            self.assertTrue(torch.isfinite(out.forecast).all())
            self.assertTrue(torch.isfinite(out.loss))
            out.loss.backward()
            for param in model.parameters():
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all())

        # Vérifier que les sources absentes reçoivent exactement un poids de routage nul.
        model.eval()
        with torch.no_grad():
            h = torch.randn(2, 6, self.sf_config.d_model)
            v = torch.ones(2, 6, dtype=torch.bool)
            sp = torch.randn(2, 7, 2 * self.sf_config.d_model)
            present = torch.tensor([[True, False, False, False, False, False, False],
                                    [False, False, False, False, False, False, False]])
            cls_d, _, w = model.source_fusion(h, v, sp, present, return_weights=True)
            self.assertTrue((w[0, ~present[0]] == 0.0).all())
            self.assertTrue((w[1] == 0.0).all())
            self.assertTrue((cls_d[1] == 0.0).all())

    def test_streaming_lse_routing_exact_chunk_and_padding_invariance(self):
        torch.manual_seed(29)
        model = Blue(self.sf_config).eval()
        with torch.no_grad():
            model.source_fusion.out_proj.weight.normal_(std=0.05)
        hidden = torch.randn(3, 12, self.sf_config.d_model)
        valid = torch.tensor([
            [True] * 8 + [False] * 4,
            [False] * 3 + [True] * 6 + [False] * 3,
            [False] * 12,  # Ligne entièrement paddée : aucune valeur NaN ni infinie.
        ])
        sp = torch.randn(3, 7, 2 * self.sf_config.d_model)
        present = torch.tensor([
            [True, True, False, False, False, False, False],
            [True, True, True, False, False, False, False],
            [True, True, False, False, False, False, False],
        ])
        with torch.no_grad():
            full_d, _, full_w = model.source_fusion(hidden, valid, sp, present, return_weights=True)
            _, st1 = model.source_fusion(hidden[:, :4], valid[:, :4], sp, present)
            _, st2 = model.source_fusion(hidden[:, 4:9], valid[:, 4:9], sp, present, st1)
            stream_d, _, stream_w = model.source_fusion(
                hidden[:, 9:], valid[:, 9:], sp, present, st2, return_weights=True,
            )
            # Invariance au bruit placé sur les positions paddées.
            noisy = hidden.clone()
            noisy[~valid] = 1e3
            noisy_d, _, noisy_w = model.source_fusion(noisy, valid, sp, present, return_weights=True)
        self.assertTrue(torch.isfinite(full_d).all())
        self.assertTrue(torch.isfinite(stream_d).all())
        self.assertLess((full_d - stream_d).abs().max().item(), 1e-6)
        self.assertLess((full_w - stream_w).abs().max().item(), 1e-6)
        self.assertLess((full_d - noisy_d).abs().max().item(), 1e-6)
        self.assertLess((full_w - noisy_w).abs().max().item(), 1e-6)

    def test_gradient_flow_reaches_all_source_fusion_parameters(self):
        torch.manual_seed(23)
        model = Blue(self.sf_config)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        batch = synthetic_batch(self.sf_config, batch_size=4, seed=25)
        # 2 pas : au pas 0 cls_out/fc_out quittent zéro, au pas 1 tout le module reçoit des gradients non nuls.
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            out = model(**batch)
            out.loss.backward()
            opt.step()
        for name, param in model.source_fusion.named_parameters():
            self.assertIsNotNone(param.grad, f"Gradient absent pour source_fusion.{name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Gradient non fini pour source_fusion.{name}")
            self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Gradient nul pour source_fusion.{name}")

    def test_all_eight_modalities_compatibility(self):
        cfg_all8 = replace(
            self.sf_config,
            audio_enabled=True,
            graph_enabled=True,
            pointcloud_enabled=True,
            tabular_enabled=True,
            video_enabled=True,
        )
        report = verify_architecture(cfg_all8, seed=3, device="cpu")
        self.assertTrue(report["passed"], report)

    def test_save_reload_and_legacy_override_neutrality(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 1. Aller-retour sauvegarde / chargement avec source_gated_fusion=True.
            torch.manual_seed(31)
            model = Blue(self.sf_config)
            with torch.no_grad():
                model.source_fusion.out_proj.weight.normal_(std=0.05)
            model.eval()
            ckpt = tmp_dir / "sf.pt"
            save_checkpoint(ckpt, model, step=5)
            reloaded, payload = load_checkpoint(ckpt)
            self.assertEqual(payload["step"], 5)
            self.assertTrue(reloaded.config.source_gated_fusion)
            reloaded.eval()
            batch = synthetic_batch(self.sf_config, batch_size=2, seed=33)
            with torch.no_grad():
                o1 = model(**batch)
                o2 = reloaded(**batch)
            self.assertTrue(torch.equal(o1.logits, o2.logits))
            self.assertTrue(torch.equal(o1.classification_logits, o2.classification_logits))
            self.assertTrue(torch.equal(o1.forecast, o2.forecast))

            # 2. Chargement d'un ancien checkpoint (source_gated_fusion=False) avec override True :
            # sorties strictement identiques à l'initialisation.
            torch.manual_seed(37)
            legacy = Blue(self.base_config).eval()
            legacy_ckpt = tmp_dir / "legacy.pt"
            save_checkpoint(legacy_ckpt, legacy, step=10)
            upgraded, _ = load_checkpoint(legacy_ckpt, overrides={"source_gated_fusion": True})
            upgraded.eval()
            with torch.no_grad():
                ol = legacy(**batch)
                ou = upgraded(**batch)
            self.assertTrue(torch.equal(ol.logits, ou.logits))
            self.assertTrue(torch.equal(ol.classification_logits, ou.classification_logits))
            self.assertTrue(torch.equal(ol.forecast, ou.forecast))


if __name__ == "__main__":
    unittest.main()
