from dataclasses import replace
import unittest

import torch

from blue import Blue, BlueConfig
from blue.data import synthetic_batch
from blue.quantize import Int8Linear, quantize_model_int8


class Int8QuantizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_int8_single_row_product_matches_dequantized_weights_on_cpu(self):
        torch.manual_seed(0)
        for bias in (False, True):
            with self.subTest(bias=bias):
                layer = Int8Linear.from_linear(torch.nn.Linear(96, 72, bias=bias))
                x = torch.randn(1, 1, 96)
                with torch.no_grad():
                    fused = layer(x)
                    expected = torch.nn.functional.linear(x, layer.dequantized_weight(), layer.bias)
                self.assertEqual(fused.shape, (1, 1, 72))
                torch.testing.assert_close(fused, expected, rtol=1e-5, atol=1e-6)
                # Plusieurs lignes ou gradients : chemin déquantifié, inchangé.
                rows = torch.randn(3, 96, requires_grad=True)
                self.assertTrue(torch.equal(layer(rows), torch.nn.functional.linear(rows, layer.dequantized_weight(),
                                                                                    layer.bias)))

    def test_int8_quantization_reduces_memory_and_preserves_outputs_on_full_hybrid(self):
        torch.manual_seed(21001)
        config = replace(
            BlueConfig.preset("tiny"),
            max_seq_len=128,
            differential_attention=True,
            kv_lora_rank=16,
            attention_sinks=2,
            ssm_state_dim=8,
            residual_streams=2,
            latent_reasoning_steps=2,
            memory_slots=4,
            audio_enabled=True,
            audio_patch_size=8,
            audio_layers=1,
            graph_enabled=True,
            graph_node_features=6,
            graph_edge_features=3,
            graph_layers=1,
            pointcloud_enabled=True,
            pointcloud_features=2,
            pointcloud_layers=1,
            hierarchical_resampler=True,
            flow_matching_dim=12,
            flow_matching_layers=1,
            stable_rms_norm=True,
        )
        model = Blue(config).eval()
        batch = synthetic_batch(config, batch_size=2, seed=21002)
        inputs = {k: v for k, v in batch.items() if k not in ("labels", "class_labels", "forecast_targets")}
        with torch.no_grad():
            ref = model(**inputs)
            ref_flow = model.sample_flow(steps=4, solver="euler",
                                         initial_noise=torch.zeros(2, 12), **inputs)

        report = quantize_model_int8(model, min_numel=1024)
        self.assertGreater(report["quantized_modules"], 10)
        self.assertGreater(report["compression_ratio"], 3.5)
        self.assertLess(report["max_abs_weight_error"], 1e-3)
        self.assertTrue(any(isinstance(m, Int8Linear) for m in model.modules()))

        with torch.no_grad():
            quant = model(**inputs)
            quant_flow = model.sample_flow(steps=4, solver="euler",
                                           initial_noise=torch.zeros(2, 12), **inputs)
        # Quantized outputs stay close to FP32 reference across every head.
        torch.testing.assert_close(quant.logits, ref.logits, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(quant.classification_logits, ref.classification_logits, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(quant.forecast, ref.forecast, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(quant_flow, ref_flow, rtol=5e-2, atol=5e-2)

        # Cached generation still works cleanly after INT8 quantization.
        gen = model.generate(inputs["input_ids"][:1, :6], max_new_tokens=5, temperature=0)
        self.assertEqual(gen.shape, (1, 11))



class Int4CpuProductTests(unittest.TestCase):
    def test_native_cpu_product_matches_dequantized_weights(self):
        from blue.quantize import Int4Linear
        torch.manual_seed(0)
        # Rembourrage de l'entrée, une ou plusieurs lignes, poids modifiés après un premier appel.
        layer = Int4Linear.from_linear(torch.nn.Linear(250, 64, bias=True))
        for shape in ((1, 1, 250), (3, 5, 250), (2, 250)):
            x = torch.randn(*shape) if len(shape) == 3 else torch.randn(250, 2).t()  # Entrée non contiguë.
            with torch.no_grad():
                expected = torch.nn.functional.linear(x, layer.dequantized_weight(), layer.bias)
                out = layer(x)
            self.assertEqual(out.shape, expected.shape)
            if hasattr(torch, "_weight_int4pack_mm_for_cpu"):
                self.assertIsNotNone(layer._cpu_packed(x))
            torch.testing.assert_close(out, expected, rtol=0, atol=2e-2 * expected.abs().max().item())
        with torch.no_grad():
            layer.weight_scale.mul_(2)
            x = torch.randn(1, 250)
            torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, layer.dequantized_weight(), layer.bias),
                                       rtol=0, atol=2e-2 * 2 * expected.abs().max().item())
        # Avec gradient : chemin déquantifié.
        x = torch.randn(2, 250, requires_grad=True)
        layer(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
