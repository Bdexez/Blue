"""Chemins CUDA : ignorés sans GPU, exécutés localement quand CUDA est disponible."""

import itertools
import unittest
from dataclasses import replace

import torch

from blue.config import BlueConfig
from blue.data import synthetic_batch
from blue.model import Blue

CONFIGURATIONS = {
    "tiny": {},
    "recurrent": dict(ssm_state_dim=8, ttt_state_dim=8, memory_slots=4, ngram_vocab_size=64),
    "attention": dict(kv_lora_rank=16, attention_sinks=2, nsa_block_size=2, forgetting_attention=True),
    "temporal": dict(temporal_spectral_mixing=True, temporal_wavelet_mixing=True, temporal_statistics=True,
                     forecast_adapter_context=8),
    "routing": dict(moe_null_experts=1, depth_routing_capacity=0.6, residual_streams=2),
}


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class CudaSmokeTests(unittest.TestCase):
    def test_training_matches_cpu_and_runs_under_bf16(self):
        for name, changes in CONFIGURATIONS.items():
            with self.subTest(name):
                torch.manual_seed(0)
                cpu = Blue(replace(BlueConfig.preset("tiny"), **changes))
                gpu = Blue(replace(BlueConfig.preset("tiny"), **changes))
                gpu.load_state_dict(cpu.state_dict())
                gpu = gpu.cuda()
                batch = synthetic_batch(cpu.config, batch_size=3)
                expected = cpu(**batch).loss
                output = gpu(**{key: value.cuda() for key, value in batch.items()})
                torch.testing.assert_close(output.loss.cpu(), expected, rtol=1e-3, atol=1e-3)
                output.loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in gpu.parameters() if p.grad is not None))
                gpu.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mixed = gpu(**{key: value.cuda() for key, value in batch.items()}).loss
                self.assertTrue(torch.isfinite(mixed))
                mixed.backward()

    def test_deterministic_mode_reproduces_gpu_training_bit_for_bit(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            for run in ("first", "second"):
                subprocess.run([sys.executable, "-m", "blue", "--threads", "1", "--deterministic", "train",
                                "--preset", "tiny", "--device", "cuda", "--steps", "4", "--batch-size", "4",
                                "--eval-every", "4", "--save-every", "4", "--output", str(Path(directory) / run)],
                               check=True, capture_output=True)
            first, second = (torch.load(Path(directory) / run / "latest.pt", weights_only=True)["model"]
                             for run in ("first", "second"))
        for name, value in first.items():
            self.assertTrue(torch.equal(value, second[name]), name)

    def test_verify_passes_with_every_hyper_option(self):
        # Toutes les options du preset hyper ensemble (noyaux Triton de TTT, mémoire, DeltaNet, Sinkhorn,
        # normalisation stable, MoE KAN), dans les dimensions du preset tiny.
        import dataclasses
        from blue.verifier import verify_architecture
        hyper, tiny = BlueConfig.preset("hyper"), BlueConfig.preset("tiny")
        size_words = ("d_model", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab", "max_seq_len", "n_experts",
                      "head_dim", "kv_lora_rank", "latent", "image_size", "patch", "rank", "slots", "state_dim", "heads",
                      "query", "max_", "dim", "features", "channels", "size", "num_classes", "horizon", "frequencies",
                      "layers")
        sizes = {field.name: getattr(tiny, field.name) for field in dataclasses.fields(BlueConfig)
                 if any(word in field.name for word in size_words)}
        report = verify_architecture(replace(hyper, **sizes), device="cuda")
        self.assertTrue(report["passed"], report["checks"])

    def test_verify_passes_with_residual_streams(self):
        # Gradients de hyper-connexions mathématiquement nuls (flux identiques) : du bruit d'arrondi
        # que l'ancien écart relatif par paramètre portait au-delà de 1 sur GPU (faux échec).
        from blue.verifier import verify_architecture
        report = verify_architecture(replace(BlueConfig.preset("tiny"), residual_streams=4, stable_rms_norm=True),
                                     device="cuda")
        self.assertTrue(report["passed"], report["checks"])

    def test_grouped_expert_matmuls_match_the_expert_loop(self):
        from unittest import mock
        from blue.modules import SparseMoE
        # Avec experts nuls : leurs créneaux formaient des lignes hors groupes, dont le
        # gradient d'entrée restait non initialisé et corrompait les gradients en amont.
        for changes in ({}, {"moe_null_experts": 2}):
            with self.subTest(changes):
                torch.manual_seed(0)
                model = Blue(replace(BlueConfig.preset("small"), **changes)).cuda()
                batch = synthetic_batch(model.config, batch_size=8, device="cuda")
                self.assertTrue(model.blocks[0].moe._grouped_gemm_ready(
                    torch.zeros(64, model.config.d_model, device="cuda")))
                output = model(**batch)
                output.loss.backward()
                grouped = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
                model.zero_grad(set_to_none=True)
                with mock.patch.object(SparseMoE, "_grouped_gemm_ready", return_value=False):
                    reference = model(**batch)
                    reference.loss.backward()
                torch.testing.assert_close(output.loss, reference.loss, rtol=1e-5, atol=1e-5)
                # Experts sans jeton : pas de gradient (None) dans les deux chemins, que l'optimiseur ignore.
                self.assertEqual(set(grouped), {name for name, p in model.named_parameters() if p.grad is not None})
                for name, p in model.named_parameters():
                    if p.grad is not None:  # Tous les paramètres, pas seulement les experts.
                        torch.testing.assert_close(grouped[name], p.grad, rtol=1e-3, atol=1e-6)

    def test_kan_experts_stay_on_the_expert_loop(self):
        # Les coefficients KAN rassemblés par ligne recevraient un gradient nul (et non None)
        # pour les experts sans jeton : ces experts doivent rester sur la boucle.
        model = Blue(replace(BlueConfig.preset("small"), kan_degree=3)).cuda()
        self.assertFalse(model.blocks[0].moe._grouped_gemm_ready(
            torch.zeros(64, model.config.d_model, device="cuda")))

    def test_grouped_expert_matmuls_do_not_increase_peak_memory(self):
        from unittest import mock
        from blue.modules import SparseMoE
        torch.manual_seed(0)
        model = Blue(replace(BlueConfig.preset("small"), hidden_dim=1536, n_experts=16)).cuda()
        batch = synthetic_batch(model.config, batch_size=8, device="cuda")

        def peak():
            model.zero_grad(set_to_none=True)
            model(**batch).loss.backward()  # Échauffement : caches d'allocation.
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            model(**batch).loss.backward()
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated()

        with mock.patch.object(SparseMoE, "_grouped_gemm_ready", return_value=False):
            loop = peak()
        # Garder les poids empilés jusqu'à l'arrière coûtait environ +30 % ici.
        self.assertLess(peak(), loop * 1.05)

    def test_verifier_passes_on_gpu(self):
        from blue.verifier import verify_architecture
        report = verify_architecture(replace(BlueConfig.preset("tiny"), **CONFIGURATIONS["recurrent"]), device="cuda")
        self.assertTrue(report["passed"], report)

    def test_cached_generation_matches_cpu(self):
        torch.manual_seed(0)
        model = Blue(replace(BlueConfig.preset("tiny"), **CONFIGURATIONS["recurrent"])).eval()
        prompt = torch.randint(4, 200, (2, 6), generator=torch.Generator().manual_seed(1))
        series = torch.randn(2, 12, model.config.series_features, generator=torch.Generator().manual_seed(2))
        expected = model.generate(prompt, max_new_tokens=8, temperature=0, eos_id=None, series=series)
        model = model.cuda()
        result = model.generate(prompt.cuda(), max_new_tokens=8, temperature=0, eos_id=None, series=series.cuda())
        self.assertTrue(torch.equal(result.cpu(), expected))


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class TritonTTTTests(unittest.TestCase):
    """La récurrence TTT en noyaux Triton reproduit la boucle PyTorch de référence."""

    @staticmethod
    def _run(layer, x, valid, state, use_triton):
        layer.use_triton = use_triton
        layer.zero_grad(set_to_none=True)
        x = x.detach().clone().requires_grad_(True)
        state = None if state is None else state.detach().clone().requires_grad_(True)
        out, final = layer(x, valid, state)
        weights = torch.linspace(-1.0, 1.0, out.numel(), device=out.device).view_as(out)
        ((out * weights).sum() + 0.3 * final.sum()).backward()
        grads = {name: p.grad for name, p in layer.named_parameters() if p.grad is not None}
        grads["x"] = x.grad
        if state is not None:
            grads["state"] = state.grad
        return out, final, grads

    def test_triton_recurrence_matches_the_loop(self):
        from blue.modules import RMSNorm
        from blue.ttt import TTTLinear
        from blue.ttt_triton import triton
        if triton is None:
            self.skipTest("Triton indisponible")
        torch.manual_seed(0)
        # Relaxation vers W0/b0, positions masquées, état fourni (cache) et K non puissance de deux.
        for decay in (False, True):
            for state_dim, heads in ((16, 4), (5, 3)):
                layer = TTTLinear(32, state_dim, heads, norm_cls=RMSNorm, weight_decay=decay).cuda()
                with torch.no_grad():
                    for parameter in layer.parameters():
                        parameter.add_(torch.randn_like(parameter) * 0.05)
                for masked in (False, True):
                    for with_state in (False, True):
                        with self.subTest(decay=decay, state_dim=state_dim, masked=masked, with_state=with_state):
                            x = torch.randn(3, 23, 32, device="cuda")
                            valid = torch.ones(3, 23, dtype=torch.bool, device="cuda")
                            if masked:
                                valid[0, :4] = False
                                valid[2, 15:] = False
                            state = None
                            if with_state:
                                state = layer.initial_state(3, x.device) + 0.1 * torch.randn(
                                    3, heads, state_dim + 1, state_dim, device="cuda")
                            loop = self._run(layer, x, valid, state, False)
                            fused = self._run(layer, x, valid, state, True)
                            for value, reference in zip(fused[:2], loop[:2]):
                                torch.testing.assert_close(value, reference, rtol=0.0,
                                                           atol=1e-5 * reference.abs().max().item())
                            self.assertEqual(set(fused[2]), set(loop[2]))
                            for name, grad in loop[2].items():
                                # Écarts d'arrondi FP32 (ordre des sommes) relatifs à l'amplitude du gradient.
                                torch.testing.assert_close(fused[2][name], grad, rtol=0.0,
                                                           atol=1e-4 * grad.abs().max().item(), msg=name)
                # Sans gradient (inférence) : aucun état intermédiaire conservé, mêmes sorties.
                with torch.no_grad():
                    x = torch.randn(2, 9, 32, device="cuda")
                    valid = torch.ones(2, 9, dtype=torch.bool, device="cuda")
                    layer.use_triton = False
                    reference = layer(x, valid)
                    layer.use_triton = True
                    fused = layer(x, valid)
                for value, expected in zip(fused, reference):
                    torch.testing.assert_close(value, expected, rtol=0.0, atol=1e-5 * expected.abs().max().item())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class TritonEpisodicMemoryTests(unittest.TestCase):
    """La récurrence de la mémoire épisodique en noyaux Triton reproduit la boucle PyTorch."""

    @staticmethod
    def _run(layer, x, valid, memory, use_triton):
        layer.use_triton = use_triton
        layer.zero_grad(set_to_none=True)
        x = x.detach().clone().requires_grad_(True)
        memory = None if memory is None else memory.detach().clone().requires_grad_(True)
        out, final = layer(x, valid, memory)
        weights = torch.linspace(-1.0, 1.0, out.numel(), device=out.device).view_as(out)
        state_weights = torch.linspace(-1.0, 1.0, final.numel(), device=out.device).view_as(final)
        ((out * weights).sum() + 0.3 * (final * state_weights).sum()).backward()
        grads = {name: p.grad for name, p in layer.named_parameters() if p.grad is not None}
        grads["x"] = x.grad
        if memory is not None:
            grads["memory"] = memory.grad
        return out, final, grads

    def test_triton_recurrence_matches_the_loop(self):
        from unittest import mock
        import blue.memory_triton as memory_triton
        if memory_triton.triton is None:
            self.skipTest("Triton indisponible")
        # État en registres (petites mémoires), puis en mémoire globale (grandes mémoires), parcouru par groupes
        # couvrant toutes les têtes, de deux têtes (dernier groupe incomplet pour 3 têtes) ou d'une tête.
        # Puis séquence découpée en tranches (historique limité à quelques pas), pour les deux noyaux.
        for limit, group, history in ((memory_triton.REGISTER_LIMIT, None, None), (0, memory_triton.GROUP_ELEMENTS, None),
                                      (0, 256, None), (0, 128, None), (memory_triton.REGISTER_LIMIT, None, 20_000),
                                      (0, memory_triton.GROUP_ELEMENTS, 20_000)):
            with self.subTest(register_limit=limit, group_elements=group, history_limit=history), \
                    mock.patch.object(memory_triton, "REGISTER_LIMIT", limit), \
                    mock.patch.object(memory_triton, "GROUP_ELEMENTS", group or memory_triton.GROUP_ELEMENTS), \
                    mock.patch.object(memory_triton, "HISTORY_LIMIT", history or memory_triton.HISTORY_LIMIT):
                self._compare_with_loop()

    def _compare_with_loop(self):
        from blue.memory import EpisodicMemoryBank
        torch.manual_seed(0)
        # Relaxation vers init_slots, positions masquées, mémoire fournie et tailles non puissances de deux.
        for decay in (False, True):
            for d_model, slots, heads in ((64, 8, 4), (48, 5, 3)):
                layer = EpisodicMemoryBank(d_model, slots, heads, memory_decay=decay).cuda()
                with torch.no_grad():
                    for parameter in layer.parameters():
                        parameter.add_(torch.randn_like(parameter) * 0.05)
                for masked in (False, True):
                    for with_memory in (False, True):
                        with self.subTest(decay=decay, d_model=d_model, masked=masked, with_memory=with_memory):
                            x = torch.randn(3, 21, d_model, device="cuda")
                            valid = torch.ones(3, 21, dtype=torch.bool, device="cuda")
                            if masked:
                                valid[0, :4] = False
                                valid[2, 13:] = False
                            memory = torch.randn(3, slots, d_model, device="cuda") * 0.3 if with_memory else None
                            loop = self._run(layer, x, valid, memory, False)
                            fused = self._run(layer, x, valid, memory, True)
                            for value, reference in zip(fused[:2], loop[:2]):
                                torch.testing.assert_close(value, reference, rtol=0.0,
                                                           atol=1e-5 * reference.abs().max().item())
                            self.assertEqual(set(fused[2]), set(loop[2]))
                            for name, grad in loop[2].items():
                                torch.testing.assert_close(fused[2][name], grad, rtol=0.0,
                                                           atol=1e-4 * grad.abs().max().item(), msg=name)
                with torch.no_grad():  # Inférence : aucun état intermédiaire conservé.
                    x = torch.randn(2, 9, d_model, device="cuda")
                    valid = torch.ones(2, 9, dtype=torch.bool, device="cuda")
                    layer.use_triton = False
                    reference = layer(x, valid)
                    layer.use_triton = True
                    fused = layer(x, valid)
                for value, expected in zip(fused, reference):
                    torch.testing.assert_close(value, expected, rtol=0.0, atol=1e-5 * expected.abs().max().item())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class TritonSinkhornTests(unittest.TestCase):
    def test_kernels_match_the_log_domain_iterations(self):
        from blue.hyper_connections import sinkhorn_knopp
        from blue.sinkhorn_triton import triton
        if triton is None:
            self.skipTest("Triton indisponible")
        torch.manual_seed(0)
        # Flux en nombre quelconque (non puissance de deux), lots de toutes tailles, logits extrêmes.
        for shape in ((1, 1, 4, 4), (8, 96, 4, 4), (3, 7, 5, 5), (2, 3, 2, 2), (0, 4, 4), (5, 3, 3)):
            for scale in (1.0, 30.0):
                with self.subTest(shape=shape, scale=scale):
                    logits = torch.randn(shape) * scale
                    direction = torch.randn(shape)
                    reference_logits = logits.clone().requires_grad_()  # Itérations PyTorch sur CPU.
                    reference = sinkhorn_knopp(reference_logits, iterations=7)
                    (reference * direction).sum().backward()
                    fused_logits = logits.cuda().requires_grad_()
                    fused = sinkhorn_knopp(fused_logits, iterations=7)
                    (fused * direction.cuda()).sum().backward()
                    self.assertEqual(fused.dtype, torch.float32)
                    torch.testing.assert_close(fused.cpu(), reference.detach(), rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(fused_logits.grad.cpu(), reference_logits.grad, rtol=1e-4, atol=1e-5)
                    with torch.no_grad():
                        torch.testing.assert_close(sinkhorn_knopp(logits.cuda(), iterations=7), fused.detach())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class StableNormCudaTests(unittest.TestCase):
    def test_small_fp64_and_large_triton_paths_match_the_exact_formula(self):
        from unittest import mock
        import blue.modules as modules
        from blue.modules import RMSNorm
        torch.manual_seed(0)
        # Noyau Triton pour toutes les tailles ; sans Triton, (1, 768) et (7, 1000) en FP64 fusionné,
        # (8, 4096) et (5, 3000, 8) par mise à l'échelle.
        for shape, triton_available in itertools.product(((1, 768), (7, 1000), (8, 4096), (5, 3000, 8)), (True, False)):
            for magnitude in (1.0, 1e30, 1e-30):
                ready = modules.stable_norm_triton_ready if triton_available else (lambda x, eps: False)
                with self.subTest(shape=shape, triton=triton_available, magnitude=magnitude), \
                        mock.patch.object(modules, "stable_norm_triton_ready", ready):
                    norm = RMSNorm(shape[-1], stable=True).cuda()
                    x = (torch.randn(shape, device="cuda") * magnitude).requires_grad_()
                    direction = torch.randn(shape, device="cuda")
                    value = norm(x)
                    (grad,) = torch.autograd.grad((value * direction).sum(), x)
                    exact_x = x.detach().double().requires_grad_()
                    exact = exact_x * torch.rsqrt(exact_x.square().mean(-1, keepdim=True) + norm.eps)
                    (exact_grad,) = torch.autograd.grad((exact * direction.double()).sum(), exact_x)
                    torch.testing.assert_close(value.double(), exact, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(grad.double(), exact_grad, rtol=0.0,
                                               atol=1e-5 * exact_grad.abs().max().item())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class TritonSecondOrderTests(unittest.TestCase):
    def test_second_order_gradients_are_refused(self):
        # Les passes arrière Triton ne sont pas différentiables : une dérivée seconde doit échouer
        # au lieu de traiter silencieusement leurs gradients comme des constantes.
        from blue.hyper_connections import sinkhorn_knopp
        from blue.memory import EpisodicMemoryBank
        from blue.modules import RMSNorm, SwiGLU
        from blue.ssm import GatedDeltaNet
        from blue.ttt import TTTLinear
        valid = torch.ones(2, 5, dtype=torch.bool, device="cuda")
        layers = (
            lambda x: TTTLinear(16, 4, 2, norm_cls=RMSNorm).cuda()(x, valid)[0],
            lambda x: EpisodicMemoryBank(16, 3, 2).cuda()(x, valid)[0],
            lambda x: sinkhorn_knopp(x.view(2, 5, 4, 4)),
            lambda x: RMSNorm(16 * 1100, stable=True).cuda()(x.repeat(1, 1, 1100)),  # Chemin Triton (grand tenseur).
            lambda x: GatedDeltaNet(16, 4, 2, norm_cls=RMSNorm).cuda()(x, valid)[0],
            lambda x: SwiGLU(16, 8, kan_degree=3).cuda()(x),
        )
        for index, layer in enumerate(layers):
            with self.subTest(index):
                x = torch.randn(2, 5, 16, device="cuda", requires_grad=True)
                (grad,) = torch.autograd.grad(layer(x).square().sum(), x, create_graph=True)
                with self.assertRaises(RuntimeError):
                    grad.sum().backward()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class TritonDecodeMoETests(unittest.TestCase):
    def test_decode_kernel_matches_the_expert_loop(self):
        from unittest import mock
        import blue.modules as modules
        from blue.moe_triton import triton
        if triton is None:
            self.skipTest("Triton indisponible")
        # Experts nuls, top_k de 1 à 3, poids FP32 et BF16, un ou plusieurs tokens, positions masquées.
        for top_k, n_null, dtype, tokens, kan in ((2, 0, torch.float32, 1, 0), (1, 2, torch.float32, 5, 0),
                                                  (3, 2, torch.bfloat16, 7, 0), (2, 1, torch.float32, 32, 0),
                                                  (2, 1, torch.float32, 3, 3), (2, 0, torch.bfloat16, 2, 4)):
            with self.subTest(top_k=top_k, n_null=n_null, dtype=dtype, tokens=tokens, kan=kan):
                torch.manual_seed(0)
                config = replace(BlueConfig.preset("tiny"), top_k=top_k, moe_null_experts=n_null)
                moe = modules.SparseMoE(config)
                if kan:  # Coefficients de Tchebychev non nuls, différents par expert.
                    for expert in moe.experts:
                        expert.enable_kan(kan)
                        torch.nn.init.normal_(expert.kan_coeffs, std=0.3)
                moe = moe.cuda().to(dtype).eval()
                x = torch.randn(2, tokens, config.d_model, device="cuda", dtype=dtype)
                valid = torch.ones(2, tokens, dtype=torch.bool, device="cuda")
                valid[1, 0] = False
                with torch.no_grad():
                    fused = moe(x, valid, auxiliary=False)
                    with mock.patch.object(modules, "moe_triton_ready", return_value=False):
                        loop = moe(x, valid, auxiliary=False)
                tolerance = dict(rtol=2e-2, atol=2e-2) if dtype == torch.bfloat16 else dict(rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(fused[0], loop[0], **tolerance)
                torch.testing.assert_close(fused[3], loop[3])
        # Entraînement (gradient requis) : jamais ce chemin d'inférence.
        moe = modules.SparseMoE(BlueConfig.preset("tiny")).cuda()
        x = torch.randn(1, 3, moe.router.in_features, device="cuda", requires_grad=True)
        with mock.patch.object(modules, "routed_experts", side_effect=AssertionError("chemin d'inférence")):
            moe(x, torch.ones(1, 3, dtype=torch.bool, device="cuda"))[0].sum().backward()


    def test_decode_kernel_reads_quantized_experts(self):
        from unittest import mock
        import blue.modules as modules
        from blue.moe_triton import triton
        from blue.quantize import quantize_model_int4, quantize_model_int8
        if triton is None:
            self.skipTest("Triton indisponible")
        # INT8 et INT4 (groupes de 32 et de 24, ne divisant pas toutes les dimensions), experts nuls, FP32 et BF16.
        for quantize, options, dtype, n_null in ((quantize_model_int8, {}, torch.float32, 0),
                                                 (quantize_model_int8, {}, torch.bfloat16, 2),
                                                 (quantize_model_int4, {}, torch.float32, 1),
                                                 (quantize_model_int4, {"group_size": 24}, torch.float32, 0),
                                                 (quantize_model_int4, {}, torch.bfloat16, 0)):
            with self.subTest(quantize=quantize.__name__, options=options, dtype=dtype, n_null=n_null):
                torch.manual_seed(0)
                config = replace(BlueConfig.preset("tiny"), moe_null_experts=n_null)
                moe = modules.SparseMoE(config)
                quantize(moe, min_numel=1, **options)
                moe = moe.cuda().eval()
                moe.router.to(dtype)
                self.assertTrue(moe._quantized_experts())
                x = torch.randn(2, 3, config.d_model, device="cuda", dtype=dtype)
                valid = torch.ones(2, 3, dtype=torch.bool, device="cuda")
                with torch.no_grad():
                    with mock.patch.object(modules, "routed_experts", wraps=modules.routed_experts) as kernel:
                        fused = moe(x, valid, auxiliary=False)
                    self.assertTrue(kernel.called)
                    with mock.patch.object(modules, "moe_triton_ready", return_value=False):
                        loop = moe(x, valid, auxiliary=False)
                tolerance = dict(rtol=2e-2, atol=2e-2) if dtype == torch.bfloat16 else dict(rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(fused[0], loop[0], **tolerance)

@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class TritonDecodeAttentionTests(unittest.TestCase):
    def test_kernel_matches_the_static_attention_core(self):
        from unittest import mock
        import blue.modules as modules
        from blue.attention_triton import decode_attention, triton
        if triton is None:
            self.skipTest("Triton indisponible")
        torch.manual_seed(0)
        # Fenêtre ou non, clés invalides, positions futures, cache court ou découpé en tranches, FP32 et BF16.
        for dtype, batch, capacity, window, position in ((torch.float32, 1, 40, 0, 30), (torch.float32, 2, 96, 32, 90),
                                                         (torch.bfloat16, 3, 700, 0, 650),
                                                         (torch.float32, 1, 2100, 512, 2000),
                                                         (torch.float16, 2, 64, 0, 63)):
            with self.subTest(dtype=dtype, batch=batch, capacity=capacity, window=window):
                config = replace(BlueConfig.preset("tiny"), sliding_window=window or 32)
                attention = modules.GroupedQueryAttention(config, window=window).cuda().to(dtype).eval()
                heads, kv_heads, dim = attention.n_heads, attention.n_kv_heads, attention.head_dim
                q = torch.randn(batch, heads, 1, dim, device="cuda", dtype=dtype)
                k = torch.randn(batch, kv_heads, 1, dim, device="cuda", dtype=dtype)
                v = torch.randn(batch, kv_heads, 1, dim, device="cuda", dtype=dtype)
                buffers = [torch.randn(batch, kv_heads, capacity, dim, device="cuda", dtype=dtype) * 2 for _ in range(2)]
                valid_buf = torch.rand(batch, capacity, device="cuda") > 0.2
                start = torch.tensor([7], device="cuda")
                positions = torch.tensor([7 + position], device="cuda")
                valid = torch.ones(batch, 1, dtype=torch.bool, device="cuda")
                with torch.no_grad():
                    fused, = attention._decode_attend_static(q, k, v, valid, positions, *[b.clone() for b in buffers],
                                                             valid_buf.clone(), start)
                    with mock.patch.object(modules, "decode_attention_ready", return_value=False):
                        expected, = attention._decode_attend_static(q, k, v, valid, positions,
                                                                    *[b.clone() for b in buffers], valid_buf.clone(), start)
                tolerance = dict(rtol=1e-2, atol=1e-2) if dtype != torch.float32 else dict(rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(fused, expected, **tolerance)
        # Aucune clé visible : sortie nulle plutôt que NaN.
        q = torch.randn(1, 4, 1, 16, device="cuda")
        empty = torch.zeros(1, 2, 64, 16, device="cuda")
        out = decode_attention(q, empty, empty, torch.zeros(1, 64, dtype=torch.bool, device="cuda"),
                               torch.tensor([0], device="cuda"), torch.tensor([10], device="cuda"), 0)
        self.assertEqual(out.shape, (1, 1, 64))
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

    def test_kernel_matches_static_attention_with_softcap(self):
        from unittest import mock
        import blue.modules as modules
        from blue.attention_triton import triton
        if triton is None:
            self.skipTest("Triton indisponible")
        torch.manual_seed(0)
        for dtype, cap, window in ((torch.float32, 30.0, 16), (torch.bfloat16, 50.0, 0), (torch.float16, 15.0, 32)):
            with self.subTest(dtype=dtype, cap=cap, window=window):
                config = replace(BlueConfig.preset("tiny"), attn_logit_softcap=cap, sliding_window=window or 32)
                attention = modules.GroupedQueryAttention(config, window=window).cuda().to(dtype).eval()
                heads, kv_heads, dim = attention.n_heads, attention.n_kv_heads, attention.head_dim
                q = torch.randn(2, heads, 1, dim, device="cuda", dtype=dtype)
                k = torch.randn(2, kv_heads, 1, dim, device="cuda", dtype=dtype)
                v = torch.randn(2, kv_heads, 1, dim, device="cuda", dtype=dtype)
                buffers = [torch.randn(2, kv_heads, 96, dim, device="cuda", dtype=dtype) * 2 for _ in range(2)]
                valid_buf = torch.rand(2, 96, device="cuda") > 0.2
                start = torch.tensor([5], device="cuda")
                positions = torch.tensor([65], device="cuda")
                valid = torch.ones(2, 1, dtype=torch.bool, device="cuda")
                with torch.no_grad():
                    fused, = attention._decode_attend_static(q, k, v, valid, positions, *[b.clone() for b in buffers],
                                                             valid_buf.clone(), start)
                    with mock.patch.object(modules, "decode_attention_ready", return_value=False):
                        expected, = attention._decode_attend_static(q, k, v, valid, positions,
                                                                    *[b.clone() for b in buffers], valid_buf.clone(), start)
                tolerance = dict(rtol=1e-2, atol=1e-2) if dtype != torch.float32 else dict(rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(fused, expected, **tolerance)

@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class GroupedMuonTests(unittest.TestCase):
    def test_grouped_cuda_step_matches_the_parameter_loop(self):
        from unittest import mock
        import blue.optimizer as optimizer
        # Regroupement exact en FP32 ; la précision BF16 des itérations est vérifiée à part.
        with mock.patch.object(optimizer, "_ns_dtype", return_value=torch.float32):
            self._compare_with_loop(rtol=1e-5, atol=1e-6)

    def test_bf16_iterations_stay_close_to_fp32(self):
        from blue.optimizer import newton_schulz_orthogonalize_batch
        torch.manual_seed(0)
        for shape in ((3, 64, 256), (2, 256, 64), (4, 48, 48)):
            matrices = torch.randn(shape, device="cuda")
            exact = newton_schulz_orthogonalize_batch(matrices)
            low = newton_schulz_orthogonalize_batch(matrices, dtype=torch.bfloat16)
            self.assertEqual(low.dtype, torch.float32)
            # Écart relatif de la mise à jour : quelques pour cent, l'ordre de l'approximation quintique.
            self.assertLess(((low - exact).norm() / exact.norm()).item(), 0.05)
        zero = torch.zeros(2, 8, 16, device="cuda")
        self.assertTrue(torch.equal(newton_schulz_orthogonalize_batch(zero, dtype=torch.bfloat16), zero))

    def _compare_with_loop(self, *, rtol, atol):
        from blue.optimizer import MuonAdamW, build_optimizer
        torch.manual_seed(0)
        model = Blue(replace(BlueConfig.preset("tiny"), moe_null_experts=1)).cuda()
        twin = Blue(model.config).cuda()
        twin.load_state_dict(model.state_dict())
        grouped = build_optimizer(model, name="muon", lr=1e-2, weight_decay=0.1)
        looped = build_optimizer(twin, name="muon", lr=1e-2, weight_decay=0.1)
        def loop_step():  # Référence : boucle par paramètre.
            with torch.no_grad():
                for group in looped.param_groups:
                    looped._step_loop(group)
        looped.step = loop_step
        self.assertIsInstance(grouped, MuonAdamW)
        generator = torch.Generator(device="cuda").manual_seed(1)
        for _ in range(3):
            for left, right in zip(model.parameters(), twin.parameters()):
                left.grad = torch.randn(left.shape, device="cuda", generator=generator)
                right.grad = left.grad.clone()
            # Un paramètre sans gradient est ignoré, comme dans la boucle.
            next(model.parameters()).grad = next(twin.parameters()).grad = None
            grouped.step()
            looped.step()
        for (name, left), right in zip(model.named_parameters(), twin.parameters()):
            torch.testing.assert_close(left, right, rtol=rtol, atol=atol, msg=name)
        self.assertEqual(grouped.state_dict()["state"].keys(), looped.state_dict()["state"].keys())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class TritonDeltaNetTests(unittest.TestCase):
    """La récurrence Gated DeltaNet en noyaux Triton reproduit les algorithmes PyTorch."""

    @staticmethod
    def _run(layer, x, valid, state, use_triton):
        layer.use_triton = use_triton
        layer.zero_grad(set_to_none=True)
        x = x.detach().clone().requires_grad_(True)
        state = None if state is None else state.detach().clone().requires_grad_(True)
        out, final = layer(x, valid, state)
        weights = torch.linspace(-1.0, 1.0, out.numel(), device=out.device).view_as(out)
        state_weights = torch.linspace(-1.0, 1.0, final.numel(), device=out.device).view_as(final)
        ((out * weights).sum() + 0.3 * (final * state_weights).sum()).backward()
        grads = {name: p.grad for name, p in layer.named_parameters() if p.grad is not None}
        grads["x"] = x.grad
        if state is not None:
            grads["state"] = state.grad
        return out, final, grads

    def test_triton_recurrence_matches_pytorch(self):
        from unittest import mock
        from blue import ssm_triton
        from blue.modules import RMSNorm
        from blue.ssm import GatedDeltaNet
        from blue.ssm_triton import triton
        if triton is None:
            self.skipTest("Triton indisponible")
        torch.manual_seed(0)
        # Pas unique (décodage), plusieurs tranches de reprise (150 > 64), masques, état fourni, K quelconque.
        for state_dim, heads, d_model, skip in ((16, 4, 64, False), (5, 3, 48, True)):
            layer = GatedDeltaNet(d_model, state_dim, heads, norm_cls=RMSNorm, d_skip=skip).cuda()
            with torch.no_grad():
                for parameter in layer.parameters():
                    parameter.add_(torch.randn_like(parameter) * 0.05)
            for steps in (1, 37, 150):
                for masked in (False, True):
                    for with_state in (False, True):
                        with self.subTest(state_dim=state_dim, steps=steps, masked=masked, with_state=with_state):
                            x = torch.randn(3, steps, d_model, device="cuda")
                            valid = torch.ones(3, steps, dtype=torch.bool, device="cuda")
                            if masked and steps > 4:
                                valid[0, :3] = False
                                valid[2, steps // 2:] = False
                            state = None
                            if with_state:
                                state = torch.randn(3, heads, state_dim, d_model // heads, device="cuda") * 0.3
                            reference = self._run(layer, x, valid, state, False)
                            # Colonnes de l'état réparties sur plusieurs programmes (découpage par défaut ici),
                            # puis un seul bloc de colonnes par programme.
                            for whole in (False, True):
                                launch = ((lambda bh, k, v, device: (triton.next_power_of_2(k),
                                                                     triton.next_power_of_2(v), 1, 1))
                                          if whole else ssm_triton._launch)
                                with mock.patch.object(ssm_triton, "_launch", launch):
                                    fused = self._run(layer, x, valid, state, True)
                                for value, expected in zip(fused[:2], reference[:2]):
                                    torch.testing.assert_close(value, expected, rtol=0.0,
                                                               atol=1e-5 * expected.abs().max().item())
                                self.assertEqual(set(fused[2]), set(reference[2]))
                                for name, grad in reference[2].items():
                                    torch.testing.assert_close(fused[2][name], grad, rtol=0.0,
                                                               atol=1e-4 * grad.abs().max().item(), msg=name)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class TritonSwiGLUTests(unittest.TestCase):
    def test_fused_activation_matches_pytorch(self):
        from unittest import mock
        import blue.modules as modules
        from blue.swiglu_triton import triton
        if triton is None:
            self.skipTest("Triton indisponible")
        torch.manual_seed(0)
        # Sans KAN et avec des degrés KAN 2 à 5, en FP32 et BF16, formes quelconques.
        for degree in (0, 2, 3, 5):
            for dtype in (torch.float32, torch.bfloat16):
                for shape in ((7, 64), (3, 5, 96)):
                    with self.subTest(degree=degree, dtype=dtype, shape=shape):
                        layer = modules.SwiGLU(shape[-1], 72, kan_degree=degree).cuda().to(dtype)
                        if degree:
                            torch.nn.init.normal_(layer.kan_coeffs, std=0.3)
                        x = torch.randn(shape, device="cuda", dtype=dtype)
                        direction = torch.randn(shape, device="cuda")
                        results = []
                        for fused in (True, False):
                            layer.zero_grad(set_to_none=True)
                            inputs = x.clone().requires_grad_()
                            with mock.patch.object(modules, "_fused_swiglu", return_value=fused):
                                output = layer(inputs)
                            (output.float() * direction).sum().backward()
                            results.append([output.float(), inputs.grad.float()]
                                           + [parameter.grad.float() for parameter in layer.parameters()])
                        tolerance = 1e-5 if dtype == torch.float32 else 3e-2
                        for fused, reference in zip(*results):
                            torch.testing.assert_close(fused, reference, rtol=0.0,
                                                       atol=tolerance * reference.abs().max().item())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class FlexAttentionTests(unittest.TestCase):
    def test_flex_attention_matches_the_dense_paths(self):
        from unittest import mock
        import dataclasses
        import blue.modules as modules
        if modules.flex_attention is None or torch.cuda.get_device_capability() < (8, 0):
            self.skipTest("FlexAttention indisponible")
        hyper, tiny = BlueConfig.preset("hyper"), BlueConfig.preset("tiny")
        size_words = ("d_model", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab", "max_seq_len", "n_experts",
                      "head_dim", "kv_lora_rank", "latent", "image_size", "patch", "rank", "slots", "state_dim", "heads",
                      "query", "max_", "dim", "features", "channels", "size", "num_classes", "horizon", "frequencies",
                      "layers")
        sizes = {field.name: getattr(tiny, field.name) for field in dataclasses.fields(BlueConfig)
                 if any(word in field.name for word in size_words)}
        # Écrêtage, oubli, puits, fenêtre, attention différentielle et MLA (têtes de 32, moitiés de 16) ;
        # puis fenêtre seule sur le chemin SDPA à masque dense.
        configurations = (replace(hyper, **{**sizes, "d_model": 128, "n_heads": 4, "n_kv_heads": 2,
                                            "sliding_window": 64}),
                          replace(tiny, sliding_window=48))
        for config in configurations:
            torch.manual_seed(0)
            model = Blue(config).cuda()
            batch = synthetic_batch(model.config, batch_size=2, device="cuda")
            ids = torch.randint(4, 200, (2, 160), device="cuda")
            mask = torch.ones_like(ids, dtype=torch.bool)
            mask[1, -20:] = False
            batch.update(input_ids=ids, labels=ids.clone(), attention_mask=mask)
            results = []
            for use in (True, False):
                model.zero_grad(set_to_none=True)
                with mock.patch.object(modules, "USE_FLEX_ATTENTION", use), \
                        mock.patch.object(modules, "FLEX_MIN_LENGTH", 128):
                    output = model(**batch)
                    output.loss.backward()
                results.append((output.logits.detach(),
                                {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}))
            (flex_logits, flex_grads), (dense_logits, dense_grads) = results
            torch.testing.assert_close(flex_logits, dense_logits, rtol=1e-4, atol=1e-5)
            self.assertEqual(set(flex_grads), set(dense_grads))
            # Écarts rapportés à la norme de chaque gradient, avec un plancher à 1e-6 fois la norme globale
            # (gradients d'hyper-connexions nuls tant que les flux sont identiques).
            floor = 1e-6 * sum(grad.norm() ** 2 for grad in dense_grads.values()).sqrt().item()
            for name, grad in dense_grads.items():
                gap = (flex_grads[name] - grad).norm().item() / max(grad.norm().item(), floor)
                self.assertLess(gap, 1e-3, name)

    def test_flex_attention_failure_falls_back_to_dense_attention(self):
        from unittest import mock
        import blue.modules as modules
        if modules.flex_attention is None or torch.cuda.get_device_capability() < (8, 0):
            self.skipTest("FlexAttention indisponible")
        torch.manual_seed(0)
        model = Blue(replace(BlueConfig.preset("tiny"), sliding_window=48)).cuda()
        ids = torch.randint(4, 200, (2, 160), device="cuda")
        with torch.no_grad(), mock.patch.object(modules, "USE_FLEX_ATTENTION", False):
            dense = model(ids).logits
        with mock.patch.object(modules, "FLEX_MIN_LENGTH", 128), \
                mock.patch.object(modules, "USE_FLEX_ATTENTION", True), \
                mock.patch.object(modules, "_compiled_flex", lambda *args, **kwargs: 1 / 0), \
                self.assertWarns(RuntimeWarning), torch.no_grad():
            fallback = model(ids).logits
            self.assertFalse(modules.USE_FLEX_ATTENTION)  # Désactivée pour la suite du processus.
        torch.testing.assert_close(fallback, dense)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class QuantizedCudaTests(unittest.TestCase):
    def test_int8_single_row_product_matches_dequantized_weights(self):
        from blue.quantize import Int8Linear
        torch.manual_seed(0)
        for bias in (False, True):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(bias=bias, dtype=dtype):
                    layer = Int8Linear.from_linear(torch.nn.Linear(96, 72, bias=bias)).cuda()
                    x = torch.randn(1, 1, 96, device="cuda", dtype=dtype)
                    with torch.no_grad():
                        fused = layer(x)
                        expected = torch.nn.functional.linear(
                            x, layer.dequantized_weight(dtype), None if layer.bias is None else layer.bias.to(dtype))
                    self.assertEqual(fused.shape, (1, 1, 72))
                    torch.testing.assert_close(fused, expected, rtol=1e-2 if dtype == torch.bfloat16 else 1e-5,
                                               atol=1e-2 if dtype == torch.bfloat16 else 1e-6)

    def test_triton_quantized_products_match_dequantized_weights(self):
        from unittest import mock
        import blue.quant_triton as quant_triton
        from blue.quantize import Int4Linear, Int8Linear
        if quant_triton.triton is None:
            self.skipTest("Triton indisponible")
        torch.manual_seed(0)
        # Dimension d'entrée non multiple du groupe (rembourrage), FP32 et BF16, une à huit lignes, avec biais.
        linear = torch.nn.Linear(250, 130, bias=True)
        for layer in (Int4Linear.from_linear(linear).cuda(), Int8Linear.from_linear(linear).cuda()):
            for dtype, rows in itertools.product((torch.float32, torch.bfloat16), (1, 3, 8)):
                with self.subTest(layer=type(layer).__name__, dtype=dtype, rows=rows):
                    x = torch.randn(rows, 1, 250, device="cuda", dtype=dtype)
                    with torch.no_grad():
                        fused = layer(x)
                        with mock.patch.object(quant_triton, "triton_ready", lambda x: False):
                            expected = layer(x)
                    self.assertEqual(fused.shape, (rows, 1, 130))
                    tolerance = 1e-2 if dtype == torch.bfloat16 else 1e-5
                    torch.testing.assert_close(fused.float(), expected.float(), rtol=tolerance,
                                               atol=tolerance * expected.float().abs().max().item())

    def test_quantized_and_adapted_models_generate_on_cuda(self):
        # Experts quantifiés ou adaptés (DoRA) : le MoE doit quitter le noyau de décodage (poids absents ou
        # composés) au lieu d'échouer, et la génération en graphes rester celle de l'exécution normale.
        from unittest import mock
        import blue.decode_graphs as decode_graphs
        from blue.lora import inject_dora
        from blue.quantize import quantize_model_int4, quantize_model_int8
        transforms = {"int8": lambda m: quantize_model_int8(m, min_numel=256),
                      "int4": lambda m: quantize_model_int4(m, min_numel=256),
                      "dora": lambda m: inject_dora(m, rank=4)}
        for name, transform in transforms.items():
            with self.subTest(variant=name):
                torch.manual_seed(0)
                model = Blue(BlueConfig.preset("tiny")).eval()
                transform(model)
                self.assertNotIsInstance(model.blocks[0].moe.experts[0].up_gate, torch.nn.Linear)
                model = model.cuda()
                prompt = torch.randint(4, 200, (2, 5), device="cuda")
                outputs = []
                for use in (True, False):
                    with mock.patch.object(decode_graphs, "USE_DECODE_GRAPHS", use):
                        outputs.append(model.generate(prompt, max_new_tokens=10, eos_id=None, temperature=0.0))
                self.assertEqual(outputs[0].shape, (2, 15))
                self.assertTrue(torch.equal(*outputs))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class DecodeGraphTests(unittest.TestCase):
    def test_graphed_generation_matches_eager_generation(self):
        from unittest import mock
        import blue.decode_graphs as decode_graphs
        captures = []
        capture = decode_graphs.DecodeGraphs._capture

        def counted(self, *args):
            result = capture(self, *args)
            captures.append(result != "eager")
            return result

        # Branches récurrentes, routage en profondeur, puis hyper-connexions (flux résiduels multiples). Les
        # graphes d'un modèle sont conservés d'un appel à l'autre : seul le premier sous-test capture.
        # Puis l'attention de hyper (MLA, différentielle, puits, oubli, soft-capping, portes, NSA), dont
        # projections et sortie sont rejouées en graphes autour du cœur exécuté normalement.
        for changes in ({"ssm_state_dim": 8, "ttt_state_dim": 8}, {"depth_routing_capacity": 0.6},
                        {"residual_streams": 4, "latent_reasoning_steps": 2},
                        # Petites fenêtres et petite marge : compactage et doublement des caches KV de capacité fixe.
                        {"sliding_window": 3, "global_every": 2, "static_kv_slack": 2},
                        {"kv_lora_rank": 16, "differential_attention": True, "attention_sinks": 2,
                         "forgetting_attention": True, "attn_logit_softcap": 30.0, "gated_value_attention": True,
                         "head_confidence_gate": True, "nsa_block_size": 4, "value_residual": True}):
            captured_once = []
            torch.manual_seed(0)
            slack = changes.pop("static_kv_slack", decode_graphs.STATIC_KV_SLACK)
            model = Blue(replace(BlueConfig.preset("tiny"), **changes)).cuda().eval()
            batch = synthetic_batch(model.config, batch_size=2, device="cuda")
            prompt = torch.randint(4, 200, (2, 6), device="cuda")
            context = dict(images=batch["images"], series=batch["series"])
            # Guidage sans contexte et décodage spéculatif : un second cache traverse les mêmes blocs. Padding à
            # gauche : clés invalides dans le cache et positions RoPE décalées par ligne.
            padded = torch.ones_like(prompt, dtype=torch.bool)
            padded[1, :2] = False
            for kwargs in (dict(temperature=0.0), dict(temperature=0.9), dict(temperature=0.0, beam_width=3),
                           dict(temperature=0.9, context_guidance_scale=1.5), dict(temperature=0.9, speculative=True),
                           dict(temperature=0.0, attention_mask=padded)):
                with self.subTest(changes=changes, **{k: v for k, v in kwargs.items() if k != "attention_mask"},
                                  padded="attention_mask" in kwargs):
                    outputs = []
                    for use in (True, False):
                        captures.clear()
                        torch.manual_seed(3)
                        with mock.patch.object(decode_graphs, "USE_DECODE_GRAPHS", use), \
                                mock.patch.object(decode_graphs, "STATIC_KV_SLACK", slack), \
                                mock.patch.object(decode_graphs, "DECODE_GRAPH_MIN_TOKENS", 1), \
                                mock.patch.object(decode_graphs.DecodeGraphs, "_capture", counted):
                            first = model.generate(prompt[:1] if "beam_width" in kwargs else prompt,
                                                   max_new_tokens=8, eos_id=None, **kwargs,
                                                   **({k: v[:1] for k, v in context.items()} if "beam_width" in kwargs
                                                      else context))
                            second = model.generate(prompt[:1], max_new_tokens=5, eos_id=None, temperature=0.0,
                                                    images=context["images"][:1], series=context["series"][:1])
                        outputs.append((first, second))
                        if use:
                            self.assertTrue(all(captures))  # Aucune capture retombée en exécution normale.
                            captured_once.extend(captures)
                        else:
                            self.assertFalse(captures)
                    self.assertTrue(torch.equal(outputs[0][0], outputs[1][0]))
                    self.assertTrue(torch.equal(outputs[0][1], outputs[1][1]))
            self.assertTrue(captured_once)
        # Génération courte sur un nouveau modèle : sous DECODE_GRAPH_MIN_TOKENS, aucune capture.
        captures.clear()
        fresh = Blue(BlueConfig.preset("tiny")).cuda().eval()
        with mock.patch.object(decode_graphs.DecodeGraphs, "_capture", counted):
            fresh.generate(prompt[:1], max_new_tokens=decode_graphs.DECODE_GRAPH_MIN_TOKENS - 1, eos_id=None,
                           images=context["images"][:1], series=context["series"][:1])
        self.assertFalse(captures)

    def test_beam_search_reorders_fixed_capacity_kv_in_place(self):
        # Faisceaux réordonnés dans les tampons de capacité fixe (pas rejoués en graphes), avec compactage des
        # couches à fenêtre et doublement des couches globales : même recherche qu'en exécution normale.
        from unittest import mock
        import blue.decode_graphs as decode_graphs
        torch.manual_seed(0)
        model = Blue(replace(BlueConfig.preset("tiny"), sliding_window=4, global_every=2)).cuda().eval()
        ids = torch.randint(4, 200, (1, 10), device="cuda")
        for options in (dict(beam_width=3, eos_id=None), dict(beam_width=4, eos_id=7, repetition_penalty=1.2)):
            with self.subTest(**options), mock.patch.object(decode_graphs, "STATIC_KV_SLACK", 3):
                original, reordered = decode_graphs.DecodeGraphs.reorder_kv, []

                def record(graphs, cache, index):
                    reordered.append(original(graphs, cache, index))
                    return reordered[-1]

                with mock.patch.object(decode_graphs.DecodeGraphs, "reorder_kv", record):
                    graphed = model.generate(ids, max_new_tokens=30, temperature=0.0, **options)
                self.assertTrue(any(reordered))
                with mock.patch.object(decode_graphs, "USE_DECODE_GRAPHS", False):
                    eager = model.generate(ids, max_new_tokens=30, temperature=0.0, **options)
                self.assertTrue(torch.equal(graphed, eager))

    def test_fixed_capacity_kv_decoding_matches_eager_logits(self):
        # Pas forcés sur caches KV de capacité fixe, lot avec padding à gauche (clés invalides, positions RoPE
        # décalées par ligne), petites fenêtres et petite marge (compactages, doublement des couches globales).
        from unittest import mock
        import blue.decode_graphs as decode_graphs
        torch.manual_seed(0)
        model = Blue(replace(BlueConfig.preset("tiny"), sliding_window=3, global_every=2)).cuda().eval()
        ids = torch.randint(4, 200, (2, 16), device="cuda")
        mask = torch.ones(2, 6, dtype=torch.bool, device="cuda")
        mask[1, :2] = False

        def run(use):
            graphs = decode_graphs.DecodeGraphs()
            with torch.inference_mode(), mock.patch.object(decode_graphs, "STATIC_KV_SLACK", 2), \
                    decode_graphs.decode_graphs(use, graphs):
                graphs.static_kv = use
                out = model(ids[:, :6], attention_mask=mask, use_cache=True)
                cache, logits = out.cache, []
                for i in range(6, 16):
                    out = model(ids[:, i:i + 1], cache=cache, use_cache=True)
                    cache = out.cache
                    logits.append(out.logits)
            return torch.cat(logits, 1), graphs

        (graphed, graphs), (eager, _) = run(True), run(False)
        self.assertTrue(any(key[0][2] == "block" and entry != "eager" for key, entry in graphs.entries.items()))
        torch.testing.assert_close(graphed, eager, rtol=0.0, atol=1e-5)

    def test_decode_graphs_are_reused_until_parameters_change(self):
        import copy
        from unittest import mock
        import blue.decode_graphs as decode_graphs
        captures = []
        capture = decode_graphs.DecodeGraphs._capture

        def counted(self, *args):
            captures.append(1)
            return capture(self, *args)

        torch.manual_seed(0)
        model = Blue(BlueConfig.preset("tiny")).cuda().eval()
        batch = synthetic_batch(model.config, batch_size=1, device="cuda")
        prompts = [torch.randint(4, 200, (1, 6), device="cuda") for _ in range(3)]
        context = dict(images=batch["images"], series=batch["series"])
        with mock.patch.object(decode_graphs.DecodeGraphs, "_capture", counted):
            model.generate(prompts[0], max_new_tokens=40, eos_id=None, **context)
            first = len(captures)
            reused = model.generate(prompts[1], max_new_tokens=40, eos_id=None, temperature=0.0, **context)
            self.assertEqual(len(captures), first)  # Nouveau prompt et nouveau contexte : graphes rejoués.
            short = model.generate(prompts[2], max_new_tokens=4, eos_id=None, temperature=0.0, **context)
            self.assertEqual(len(captures), first)  # Génération courte : rejoués aussi, sans capture.
            parameter = model.blocks[0].moe.router.weight
            parameter.data = parameter.data.clone()  # Nouvelle adresse : les graphes doivent être recapturés.
            model.generate(prompts[0], max_new_tokens=40, eos_id=None, **context)
            self.assertGreater(len(captures), first)
        with mock.patch.object(decode_graphs, "USE_DECODE_GRAPHS", False):
            self.assertTrue(torch.equal(reused, model.generate(prompts[1], max_new_tokens=40, eos_id=None,
                                                               temperature=0.0, **context)))
            self.assertTrue(torch.equal(short, model.generate(prompts[2], max_new_tokens=4, eos_id=None,
                                                              temperature=0.0, **context)))
        copy.deepcopy(model)  # Les graphes restent hors du modèle.

    def test_graphed_decoding_keeps_exact_logits_with_recurrent_state(self):
        # Logits de 12 pas imposés, avec convolution, Gated DeltaNet, TTT et mémoire : un état du cache
        # relu au pas suivant ne doit pas être écrasé par un autre graphe (ancienne mémoire partagée).
        # Deux itérations latentes : chaque bloc passe deux fois par token, avec deux emplacements de cache.
        import blue.decode_graphs as decode_graphs
        # Routage en profondeur, hyper-connexions et MLA (valeurs croisées None) : graphes sans chemin rapide d'attention.
        variants = ((1, {}), (2, {}), (1, dict(depth_routing_capacity=0.6, residual_streams=2, kv_lora_rank=16)))
        for steps, extra in variants:
            with self.subTest(latent_reasoning_steps=steps, **extra):
                torch.manual_seed(0)
                # Fenêtre de 8 tokens : 6 + 12 positions traversent le masque de fenêtre et l'éviction du cache
                # du chemin rapide de l'attention.
                model = Blue(replace(BlueConfig.preset("tiny"), ssm_state_dim=8, ttt_state_dim=8, memory_slots=4,
                                     latent_reasoning_steps=steps, sliding_window=8, **extra)).cuda().eval()
                self.assertTrue(any(block.attn.window for block in model.blocks))
                self.assertEqual(all(block.attn._plain_decode() for block in model.blocks), not extra)
                batch = synthetic_batch(model.config, batch_size=2, device="cuda")
                prompt = torch.randint(4, 200, (2, 6), device="cuda")
                forced = torch.randint(4, 200, (2, 12), device="cuda")
                runs = []
                for use in (True, False):
                    logits = []
                    with torch.inference_mode(), decode_graphs.decode_graphs(use):
                        output = model(prompt, use_cache=True, images=batch["images"], series=batch["series"])
                        for step in range(forced.size(1)):
                            output = model(forced[:, step:step + 1], cache=output.cache, use_cache=True)
                            logits.append(output.logits[:, -1].clone())
                    runs.append(torch.stack(logits))
                torch.testing.assert_close(runs[0], runs[1], rtol=0.0, atol=0.0)

    def test_failed_capture_falls_back_to_eager_execution(self):
        import blue.decode_graphs as decode_graphs
        graphs = decode_graphs.DecodeGraphs()

        def segment(x):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("opération non capturable")
            return (x * 2,)

        x = torch.ones(3, device="cuda")
        self.assertEqual(graphs.run(("segment",), segment, (x,), ())[0].tolist(), [2.0, 2.0, 2.0])
        self.assertEqual(graphs.run(("segment",), segment, (x + 1,), ())[0].tolist(), [4.0, 4.0, 4.0])
        self.assertFalse(torch.cuda.is_current_stream_capturing())

    def test_graphed_decoding_matches_eager_with_extended_attention_options(self):
        from unittest import mock
        import blue.decode_graphs as decode_graphs
        torch.manual_seed(0)
        config = replace(
            BlueConfig.preset("tiny"),
            sliding_window=16,
            attention_sinks=4,
            value_residual=True,
            qk_residual=True,
            latent_reasoning_steps=2,
            attn_logit_softcap=30.0,
            qk_norm_temperature=True,
            dynamic_attn_scale=True,
            gated_value_attention=True,
            talking_heads=True,
            head_confidence_gate=True,
            source_gated_fusion=True,
        )
        model = Blue(config).cuda().eval()
        self.assertTrue(all(block.attn._plain_decode() for block in model.blocks))
        with torch.no_grad():
            for block in model.blocks:
                block.attn.qk_log_scale.normal_(std=0.3)
                block.attn.pos_temp_alpha.normal_(std=0.3)
                block.attn.head_mix.weight.normal_(std=0.1)
                block.attn.head_gate_proj.weight.normal_(std=0.1)
                block.attn.sink_k.normal_(std=0.3)
                block.attn.sink_v.normal_(std=0.3)
                if block.attn.v_res_gate is not None:
                    block.attn.v_res_gate.normal_(std=0.5)
                if block.attn.q_res_gate is not None:
                    block.attn.q_res_gate.normal_(std=0.5)
        batch = synthetic_batch(config, batch_size=2, device="cuda")
        ids = torch.randint(4, 200, (2, 12), device="cuda")
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[1, :3] = False
        ctx_batch = dict(images=batch["images"], series=batch["series"], attention_mask=mask)
        ctx_single = dict(images=batch["images"][:1], series=batch["series"][:1])
        with torch.inference_mode():
            greedy_graph = model.generate(ids, max_new_tokens=32, temperature=0.0, eos_id=None, **ctx_batch)
            beam_graph = model.generate(ids[:1], max_new_tokens=20, beam_width=3, eos_id=None, **ctx_single)
            with mock.patch.object(decode_graphs, "USE_DECODE_GRAPHS", False):
                greedy_eager = model.generate(ids, max_new_tokens=32, temperature=0.0, eos_id=None, **ctx_batch)
                beam_eager = model.generate(ids[:1], max_new_tokens=20, beam_width=3, eos_id=None, **ctx_single)
        self.assertTrue(torch.equal(greedy_graph, greedy_eager))
        self.assertTrue(torch.equal(beam_graph, beam_eager))

    def test_triton_decode_attention_matches_pytorch_with_sinks_and_softcap(self):
        from blue.attention_triton import decode_attention, triton
        if triton is None:
            self.skipTest("Triton indisponible")
        for num_sinks, softcap, window, dtype in (
            (1, 0.0, 0, torch.float32),
            (4, 30.0, 16, torch.float32),
            (20, 50.0, 32, torch.bfloat16),
        ):
            with self.subTest(num_sinks=num_sinks, softcap=softcap, window=window, dtype=dtype):
                torch.manual_seed(7)
                b, h, kv, cap, d = 2, 8, 2, 128, 32
                q = torch.randn(b, h, 1, d, device="cuda", dtype=dtype)
                key_buf = torch.randn(b, kv, cap, d, device="cuda", dtype=dtype)
                val_buf = torch.randn(b, kv, cap, d, device="cuda", dtype=dtype)
                valid_buf = torch.ones(b, cap, device="cuda", dtype=torch.bool)
                valid_buf[1, :5] = False
                sink_k = torch.randn(1, kv, num_sinks, d, device="cuda", dtype=dtype)
                sink_v = torch.randn(1, kv, num_sinks, d, device="cuda", dtype=dtype)
                start = torch.tensor([10], device="cuda", dtype=torch.long)
                pos = torch.tensor([100], device="cuda", dtype=torch.long)
                tri = decode_attention(
                    q, key_buf, val_buf, valid_buf, start, pos, window,
                    softcap=softcap, sink_k=sink_k, sink_v=sink_v,
                )
                key_pos = start + torch.arange(cap, device="cuda")
                visible = key_pos <= pos
                if window:
                    visible = visible & (key_pos > pos - window)
                mask = valid_buf[:, None, None, :] & visible[None, None, None, :]
                mask = torch.cat((torch.ones((b, 1, 1, num_sinks), dtype=torch.bool, device="cuda"), mask), dim=-1)
                kf = torch.cat((sink_k.float().expand(b, -1, -1, -1), key_buf.float()), dim=-2)
                vf = torch.cat((sink_v.float().expand(b, -1, -1, -1), val_buf.float()), dim=-2)
                scores = torch.matmul(q.float().reshape(b, kv, -1, d), kf.transpose(-2, -1)) * (d ** -0.5)
                if softcap > 0.0:
                    scores = softcap * torch.tanh(scores / softcap)
                scores = scores.masked_fill(~mask, -torch.inf)
                ref = torch.matmul(torch.softmax(scores, dim=-1), vf).to(dtype).reshape(b, h, 1, d).transpose(1, 2).reshape(b, 1, -1)
                tol = dict(rtol=2e-2, atol=2e-2) if dtype == torch.bfloat16 else dict(rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(tri, ref, **tol)


class StaticDecodeSinksAndResFormerCpuTests(unittest.TestCase):
    def test_static_decode_path_matches_eager_on_cpu(self):
        torch.manual_seed(0)
        cfg = replace(
            BlueConfig.preset("tiny"),
            sliding_window=8,
            attention_sinks=4,
            value_residual=True,
            qk_residual=True,
            attn_logit_softcap=30.0,
            qk_norm_temperature=True,
            dynamic_attn_scale=True,
        )
        model = Blue(cfg).eval()
        self.assertTrue(all(block.attn._plain_decode() for block in model.blocks))
        with torch.no_grad():
            for block in model.blocks:
                block.attn.sink_k.normal_(std=0.3)
                block.attn.sink_v.normal_(std=0.3)
                if block.attn.v_res_gate is not None:
                    block.attn.v_res_gate.normal_(std=0.5)
                if block.attn.q_res_gate is not None:
                    block.attn.q_res_gate.normal_(std=0.5)
        b, prompt_len = 2, 6
        ids = torch.randint(4, 128, (b, prompt_len + 1))
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[1, :2] = False
        with torch.no_grad():
            # Passe de référence incrémentale via forward standard.
            p = model(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
            eager_next = model(ids[:, -1:], cache=p.cache, use_cache=True)
            # Vérification couche par couche du chemin statique (_decode_project + _decode_attend_static).
            x_cur = model.embedding(ids[:, -1:])
            valid_one = torch.ones(b, 1, dtype=torch.bool)
            offset = prompt_len
            positions = torch.tensor([offset], dtype=torch.long)
            shift = p.cache.position_shift
            v0 = q0 = None
            for idx, block in enumerate(model.blocks):
                lc = p.cache.layers[idx]
                cap = lc.key.size(2) + 4
                key_buf = torch.zeros(b, lc.key.size(1), cap, lc.key.size(3))
                val_buf = torch.zeros_like(key_buf)
                val_mask = torch.zeros(b, cap, dtype=torch.bool)
                key_buf[:, :, :lc.key.size(2)] = lc.key
                val_buf[:, :, :lc.value.size(2)] = lc.value
                val_mask[:, :lc.valid.size(1)] = lc.valid
                start = torch.tensor([lc.start_pos], dtype=torch.long)
                block.attn.rope._phase_tables(0, offset + 1, x_cur.device, x_cur.dtype)
                x_cur, *_, v_first, q_first, _, _, _, _, _ = block._decode_block_static(
                    x_cur, lc.conv_state, lc.ssm_state, lc.ttt_state, v0, q0,
                    *block.attn.rope._tables[2:], key_buf, val_buf, val_mask, start, positions, valid_one,
                    p.cache.latents, lc.context_key, lc.context_value, shift,
                )
                if idx == 0:
                    v0, q0 = v_first, q_first
            static_logits = model._lm_logits(model.norm(x_cur))
        torch.testing.assert_close(static_logits, eager_next.logits, rtol=1e-4, atol=1e-4)

    def test_decode_step_compute_with_reasoning_steps_sinks_and_resformer_on_cpu(self):
        torch.manual_seed(3)
        cfg = replace(
            BlueConfig.preset("tiny"),
            sliding_window=8,
            attention_sinks=4,
            value_residual=True,
            qk_residual=True,
            latent_reasoning_steps=2,
            attn_logit_softcap=30.0,
        )
        model = Blue(cfg).eval()
        with torch.no_grad():
            for block in model.blocks:
                block.attn.sink_k.normal_(std=0.25)
                block.attn.sink_v.normal_(std=0.25)
                if block.attn.v_res_gate is not None:
                    block.attn.v_res_gate.normal_(std=0.4)
                if block.attn.q_res_gate is not None:
                    block.attn.q_res_gate.normal_(std=0.4)
        b, prompt_len = 2, 7
        ids = torch.randint(4, 128, (b, prompt_len + 1))
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[1, :2] = False
        with torch.no_grad():
            p = model(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
            eager_next = model(ids[:, -1:], cache=p.cache, use_cache=True)
            offset = prompt_len
            positions = torch.tensor([offset], dtype=torch.long)
            ones = torch.ones(b, 1, dtype=torch.bool)
            states = [s for lc in p.cache.layers for s in (lc.conv_state, lc.ssm_state, lc.ttt_state)]
            states += [p.cache.episodic_memory, p.cache.ngram_tail, p.cache.ngram_tail_valid]
            fixed = [ones]
            layer_inputs = []
            for slot, lc in enumerate(p.cache.layers):
                block = model.blocks[slot % len(model.blocks)]
                cap = lc.key.size(2) + 4
                kb = torch.zeros(b, lc.key.size(1), cap, lc.key.size(3))
                vb = torch.zeros_like(kb)
                mb = torch.zeros(b, cap, dtype=torch.bool)
                kb[:, :, :lc.key.size(2)] = lc.key
                vb[:, :, :lc.value.size(2)] = lc.value
                mb[:, :lc.valid.size(1)] = lc.valid
                start = torch.tensor([lc.start_pos], dtype=torch.long)
                block.attn.rope._phase_tables(0, offset + 1, kb.device, kb.dtype)
                lf = (
                    *block.attn.rope._tables[2:], kb, vb, mb, start, positions, ones,
                    p.cache.latents, lc.context_key, lc.context_value, p.cache.position_shift,
                )
                fixed.extend(lf)
                layer_inputs.append(len(lf))
            out = model._decode_step_compute(ids[:, -1:], *states, *fixed, layer_inputs=tuple(layer_inputs))
        torch.testing.assert_close(out[0], eager_next.logits, rtol=1e-4, atol=1e-4)



@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponible")
class TritonProbeTests(unittest.TestCase):
    def test_broken_triton_disables_the_kernels(self):
        from unittest import mock
        import blue.triton_support as support
        if support.triton is None:
            self.skipTest("Triton indisponible")
        x = torch.zeros(1, device="cuda")
        self.assertTrue(support.triton_device(x))
        with mock.patch.dict(support._CAPABLE, clear=True), \
                mock.patch.object(support, "_probe_kernel", mock.MagicMock(side_effect=RuntimeError("cc absent"))), \
                self.assertWarns(RuntimeWarning):
            self.assertFalse(support.triton_device(x))
            self.assertFalse(support.triton_device(x))  # Résultat mémorisé : une seule sonde.
        self.assertTrue(support.triton_device(x))
