from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest

import torch

from blue import Blue, BlueConfig
from blue.data import synthetic_batch
from blue.modules import RotaryEmbedding
from blue.training import load_checkpoint, save_checkpoint


class RopeScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_complex_rotation_matches_the_pairwise_formula(self):
        def pairwise(rope, x, offset=0, shift=None):
            if shift is None:
                cos, sin = rope._phase_tables(offset, x.size(-2), x.device, x.dtype)
            else:
                positions = (torch.arange(offset, offset + x.size(-2))[None] - shift[:, None]).clamp_min(0)
                cos, sin = rope._phase_tables(0, offset + x.size(-2), x.device, x.dtype)
                cos, sin = cos[positions].unsqueeze(1), sin[positions].unsqueeze(1)
            even, odd = x[..., 0::2], x[..., 1::2]
            return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

        generator = torch.Generator().manual_seed(3)
        for scaling in ("none", "yarn"):
            rope = RotaryEmbedding(16, 10000.0, scaling_type=scaling, scaling_factor=2.0)
            full = torch.randn(2, 3, 7, 24, generator=generator)
            # Tranche d'une tête (MLA) alignée par paires, et tranche impaire qui garde la formule par paires.
            for x in (full[..., :16], full[..., 8:24], full[..., 1:17]):
                for offset, shift in ((0, None), (5, None), (5, torch.tensor([0, 3]))):
                    with self.subTest(scaling=scaling, start=x.storage_offset() % 24, offset=offset, shifted=shift is not None):
                        torch.testing.assert_close(rope(x, offset, shift), pairwise(rope, x, offset, shift),
                                                   rtol=1e-6, atol=1e-6)
            x = full[..., :16].clone().requires_grad_()
            direction = torch.randn(x.shape, generator=generator)
            (grad,) = torch.autograd.grad((rope(x, 2) * direction).sum(), x)
            reference_x = x.detach().clone().requires_grad_()
            (reference,) = torch.autograd.grad((pairwise(rope, reference_x, 2) * direction).sum(), reference_x)
            torch.testing.assert_close(grad, reference, rtol=1e-6, atol=1e-6)

    def test_positions_tensor_matches_the_offset(self):
        # Décodage rejoué en CUDA graph : positions lues dans un tenseur au lieu d'un décalage Python.
        generator = torch.Generator().manual_seed(5)
        for dtype in (torch.float32, torch.bfloat16):
            rope = RotaryEmbedding(16, 10000.0, scaling_type="yarn", scaling_factor=2.0)
            full = torch.randn(2, 3, 1, 24, generator=generator).to(dtype)
            for x in (full[..., :16], full[..., 1:17]):  # Paires alignées (produit complexe) ou non.
                for offset in (0, 6, 37):
                    with self.subTest(dtype=dtype, start=x.storage_offset() % 24, offset=offset):
                        expected = rope(x, offset)
                        rope._phase_tables(0, offset + 1, x.device, x.dtype)
                        positions = torch.full((1,), offset, dtype=torch.long)
                        self.assertTrue(torch.equal(rope(x, positions=positions), expected))
            with self.assertRaises(ValueError):
                rope(full[..., :16], 0, torch.tensor([0, 1]), positions=torch.zeros(1, dtype=torch.long))

    def test_config_validation(self):
        base = BlueConfig.preset("tiny")
        for bad in (
            dict(rope_scaling_type="invalid"),
            dict(rope_scaling_factor=0.5),
            dict(rope_scaling_factor=float("nan")),
            dict(rope_scaling_type="none", rope_scaling_factor=2.0),
            dict(rope_scaling_type="linear", rope_scaling_factor=1.0),
            dict(rope_scaling_type="yarn", rope_scaling_factor=2.0, rope_original_max_seq_len=0),
            dict(rope_scaling_type="yarn", rope_scaling_factor=2.0, rope_original_max_seq_len=9999),
            dict(rope_scaling_type="ntk", rope_scaling_factor=2.0, rope_original_max_seq_len=128),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(base, **bad)

    def test_frequency_properties_linear_ntk_and_yarn(self):
        base = RotaryEmbedding(16, 10000.0)
        linear = RotaryEmbedding(16, 10000.0, scaling_type="linear", scaling_factor=4.0)
        ntk = RotaryEmbedding(16, 10000.0, scaling_type="ntk", scaling_factor=4.0)
        yarn = RotaryEmbedding(16, 10000.0, scaling_type="yarn", scaling_factor=4.0,
                               original_max_seq_len=256, max_seq_len=1024)
        torch.testing.assert_close(linear.inv_freq, base.inv_freq / 4.0)
        self.assertTrue((ntk.inv_freq <= base.inv_freq).all())
        self.assertTrue((yarn.inv_freq >= base.inv_freq / 4.0 - 1e-7).all())
        self.assertTrue((yarn.inv_freq <= base.inv_freq + 1e-7).all())
        self.assertAlmostEqual(yarn.mscale, 0.1 * math.log(4.0) + 1.0, places=6)
        # Verify mscale scales vector norms identically across positions.
        x = torch.randn(2, 4, 10, 16)
        y = yarn(x, offset=5)
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1) * yarn.mscale, rtol=1e-5, atol=1e-6)

    def test_cache_equivalence_bf16_and_checkpoint_override(self):
        for scaling in ("linear", "ntk", "yarn"):
            with self.subTest(scaling=scaling):
                torch.manual_seed(901)
                extra = dict(rope_original_max_seq_len=128) if scaling == "yarn" else {}
                config = replace(BlueConfig.preset("tiny"), max_seq_len=256,
                                 rope_scaling_type=scaling, rope_scaling_factor=2.0, **extra)
                model = Blue(config).eval()
                ids = torch.randint(4, 260, (2, 45))
                batch = synthetic_batch(config, batch_size=2, seed=902)
                with torch.no_grad():
                    full = model(ids, images=batch["images"], series=batch["series"]).logits
                    p1 = model(ids[:, :30], images=batch["images"], series=batch["series"], use_cache=True)
                    p2 = model(ids[:, 30:38], cache=p1.cache, use_cache=True)
                    p3 = model(ids[:, 38:], cache=p2.cache, use_cache=True)
                joined = torch.cat((p1.logits, p2.logits, p3.logits), dim=1)
                torch.testing.assert_close(joined, full, rtol=2e-5, atol=2e-6)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    loss = model.train()(**batch).loss
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
        # Override an existing standard checkpoint to YaRN without altering weights.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            base_model = Blue(BlueConfig.preset("tiny"))
            save_checkpoint(path, base_model)
            extended, _ = load_checkpoint(path, overrides={"rope_scaling_type": "yarn", "rope_scaling_factor": 2.0})
            self.assertEqual(extended.config.rope_scaling_type, "yarn")
            self.assertGreater(extended.blocks[0].attn.rope.mscale, 1.0)
            self.assertFalse(torch.allclose(extended.blocks[0].attn.rope.inv_freq,
                                            base_model.blocks[0].attn.rope.inv_freq))


if __name__ == "__main__":
    unittest.main()
