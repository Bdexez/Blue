from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest

import torch

from blue import Blue, BlueConfig
from blue.cli import main
from blue.data import synthetic_batch
from blue.optimizer import MuonAdamW, build_optimizer, newton_schulz_orthogonalize
from blue.training import load_checkpoint


class MuonOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_newton_schulz_orthogonalizes_tall_wide_square_and_zero_matrices(self):
        torch.manual_seed(9701)
        for shape in ((16, 16), (32, 12), (12, 32)):
            with self.subTest(shape=shape):
                g = torch.randn(*shape)
                ortho = newton_schulz_orthogonalize(g, steps=5)
                self.assertEqual(ortho.shape, shape)
                self.assertTrue(torch.isfinite(ortho).all())
                s = torch.linalg.svdvals(ortho)
                # Quintic Newton-Schulz maps non-zero singular values near 1.
                self.assertGreater(s.min().item(), 0.5)
                self.assertLess(s.max().item(), 1.35)
        zeros = newton_schulz_orthogonalize(torch.zeros(8, 8))
        torch.testing.assert_close(zeros, torch.zeros(8, 8))
        with self.assertRaises(ValueError):
            newton_schulz_orthogonalize(torch.randn(8))

    def test_muon_learns_all_three_losses(self):
        torch.manual_seed(9702)
        config = replace(BlueConfig.preset("tiny"), max_seq_len=128)
        model = Blue(config)
        batch = synthetic_batch(config, batch_size=3, seed=9703)
        optimizer = build_optimizer(model, name="muon", lr=3e-3, weight_decay=0.01)
        self.assertIsInstance(optimizer, MuonAdamW)
        # Embedding/lm_head must NOT be in a Muon group.
        muon_ids = {id(p) for g in optimizer.param_groups if g["use_muon"] for p in g["params"]}
        self.assertNotIn(id(model.embedding.weight), muon_ids)
        self.assertGreater(len(muon_ids), 0)
        initial = model(**batch)
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        final = model(**batch)
        for name in ("text", "classification", "forecast"):
            self.assertLess(final.losses[name].item(), initial.losses[name].item(), name)

    def test_muon_exact_resume_and_mismatch_rejection(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            common = ["--threads", "2", "train", "--preset", "tiny", "--steps", "6",
                      "--batch-size", "2", "--eval-every", "6", "--seed", "55"]
            full, split = root / "full", root / "split"
            main(common + ["--optimizer", "muon", "--output", str(full)])
            main(common + ["--optimizer", "muon", "--output", str(split), "--stop-after", "3"])
            main(common + ["--output", str(split), "--resume", str(split / "latest.pt")])
            a, pa = load_checkpoint(full / "latest.pt")
            b, pb = load_checkpoint(split / "latest.pt")
            self.assertEqual(pb["trainer"]["optimizer"], "muon")
            for name, tensor in a.state_dict().items():
                torch.testing.assert_close(tensor, b.state_dict()[name], rtol=0, atol=0, msg=name)
            with self.assertRaisesRegex(ValueError, "optimizer"):
                main(common + ["--optimizer", "adamw", "--output", str(split),
                               "--resume", str(split / "latest.pt")])


if __name__ == "__main__":
    unittest.main()


class WeightDecayGroupTests(unittest.TestCase):
    def test_vectors_and_token_embedding_are_exempt_from_weight_decay(self):
        model = Blue(BlueConfig.preset("tiny"))
        names = {id(p): name for name, p in model.named_parameters()}
        for name in ("adamw", "muon"):
            with self.subTest(optimizer=name):
                optimizer = build_optimizer(model, name=name, lr=1e-3, weight_decay=0.1)
                decay = {names[id(p)]: group["weight_decay"] for group in optimizer.param_groups
                         for p in group["params"]}
                self.assertEqual(set(decay), set(names.values()))  # Chaque paramètre une seule fois.
                self.assertEqual(decay["embedding.weight"], 0.0)
                self.assertEqual(decay["blocks.0.norm1.weight"], 0.0)
                self.assertEqual(decay["blocks.0.attn.q.weight"], 0.1)
                self.assertTrue(all(value == 0.0 for key, value in decay.items()
                                    if dict(model.named_parameters())[key].ndim < 2))
                legacy = build_optimizer(model, name=name, lr=1e-3, weight_decay=0.1, decay_all=True)
                self.assertTrue(all(group["weight_decay"] == 0.1 for group in legacy.param_groups))

    def test_checkpoint_with_the_previous_grouping_resumes(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "run"
            arguments = ["train", "--preset", "tiny", "--steps", "6", "--output", str(output), "--log-every", "100"]
            main([*arguments, "--stop-after", "3"])
            # Remplacer l'état de l'optimiseur par celui de l'ancienne règle (weight decay sur tout).
            payload = torch.load(output / "latest.pt", weights_only=False)
            model, _ = load_checkpoint(output / "latest.pt")
            legacy = build_optimizer(model, name="adamw", lr=3e-4, weight_decay=0.01, decay_all=True)
            payload["optimizer"] = legacy.state_dict()
            torch.save(payload, output / "latest.pt")
            with self.assertWarns(RuntimeWarning):
                main([*arguments, "--resume", "auto"])
            resumed = torch.load(output / "latest.pt", weights_only=False)
            self.assertEqual(resumed["step"], 6)
            self.assertEqual(len(resumed["optimizer"]["param_groups"]), len(legacy.state_dict()["param_groups"]))
