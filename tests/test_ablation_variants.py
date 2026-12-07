"""Numerical invariants and offline tiny-model ablations; no checkpoint downloads."""

import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import LlamaConfig

import prune
import pruners.cope as solvers
from custom_modelings.modeling_llama import LlamaForCausalLM
from pruners.cope import CoPEPruner
from utils.cli import build_run_configs, parse_pruning_args
from utils.common import find_layers


def tiny_llama(kv_heads=2):
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=kv_heads,
        head_dim=4,
        max_position_embeddings=32,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config)
    for name, parameter in model.named_parameters():
        if parameter.ndim > 1:
            parameter.data.copy_(torch.randn_like(parameter) * 0.1)
        else:
            parameter.data.fill_(1 if "norm" in name and "weight" in name else 0)
    model.eval()
    model.seqlen = 8
    return model


class AblationVariantTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        torch.manual_seed(124)
        cache = Path(__file__).resolve().parents[1] / "cache"
        cache.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=cache, prefix="ablation-test-")
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        self.enterContext(patch("prune.cleanup_memory"))
        self.enterContext(patch("utils.model_utils.cleanup_memory"))
        self.enterContext(redirect_stdout(io.StringIO()))

    def args(self, *extra):
        return parse_pruning_args(
            [
                "--llm_path",
                "tiny",
                "--nsamples",
                "3",
                "--seqlen",
                "8",
                "--prune_blocksize",
                "8",
                "--no_lm_eval",
                "--cache_dir",
                str(self.directory),
                *extra,
            ]
        )

    def run_model(self, template, *extra):
        model = copy.deepcopy(template)
        data = [(torch.arange(8).reshape(1, -1) + index * 8,) for index in range(3)]
        args = self.args(*extra)
        prune.prune_model(model, data, build_run_configs(args), args)
        self.assertTrue(model.config.use_cache)
        for block in model.model.layers:
            for layer in find_layers(block).values():
                self.assertTrue(torch.isfinite(layer.weight).all())
                self.assertTrue(((layer.weight.reshape(-1, 4) != 0).sum(-1) <= 2).all())
                self.assertFalse(layer._forward_hooks)
                self.assertFalse(layer._forward_pre_hooks)
        return model

    def test_four_cells_both_directions_and_refresh_modes_on_mha_gqa(self):
        for heads in (2, 4):
            dense = tiny_llama(heads)
            for cope in (False, True):
                for cr in (False, True):
                    for sequential in (False, True):
                        for order in ("q_first", "k_first") if cope else ("q_first",):
                            flags = ["--shift_center", "Conditional_QK_Shift" if cope else "none"]
                            if cope:
                                flags.extend(["--qk_order", order])
                            if cr:
                                flags.append("--cross_row")
                            if sequential:
                                flags.append("--true_sequential")
                            with self.subTest(
                                heads=heads, cope=cope, cr=cr, seq=sequential, order=order
                            ):
                                self.run_model(dense, *flags)

    def test_stats_batches_and_zero_beta_preserve_baseline(self):
        dense = tiny_llama()
        for extra in (
            [],
            ["--no-cope", "--cross_row"],
            ["--shift_center", "Conditional_QK_Shift", "--true_sequential"],
            ["--cross_row", "--shift_center", "Conditional_QK_Shift", "--qk_order", "k_first"],
        ):
            one = self.run_model(dense, *extra)
            two = self.run_model(dense, *extra, "--stats_batch_size", "2")
            for a, b in zip(one.parameters(), two.parameters()):
                # FP32 batch reductions differ slightly; support must still match.
                self.assertTrue(torch.equal(a == 0, b == 0))
                self.assertLess(
                    float((a.detach() - b.detach()).norm() / a.detach().norm().clamp(min=1e-12)),
                    1e-5,
                )
                torch.testing.assert_close(a, b, rtol=1e-4, atol=3e-6)
        base = self.run_model(dense)
        zero = self.run_model(dense, "--cross_row", "--row_compensation_beta", "0")
        for a, b in zip(base.parameters(), zero.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_magnitude_baseline_does_not_collect_calibration(self):
        model = tiny_llama()
        args = self.args("--method", "Magnitude", "--no-cope")
        with patch(
            "prune.cache_first_transformer_input", side_effect=AssertionError("weight-only")
        ):
            prune.prune_model(model, None, build_run_configs(args), args)

    def test_skip_mlp_disables_only_shift_and_retains_plain_pruning(self):
        original = CoPEPruner.prune
        template = tiny_llama()
        names = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
        for cross_row in (False, True):
            calls = []

            def solve(item, *args, **kwargs):
                if item.layer.weight.shape[0] == 32 or item.layer.weight.shape[1] == 32:
                    self.assertEqual(args[3], "SparseGPT")
                    self.assertEqual(args[8], "none")
                    self.assertFalse(hasattr(item.layer, "_residual_shift_cross_covariance"))
                    calls.append(item)
                return original(item, *args, **kwargs)

            extra = ["--shift_center", "Conditional_QK_Shift", "--shift_skip_layers", *names]
            if cross_row:
                extra.append("--cross_row")
            with patch.object(CoPEPruner, "prune", solve):
                # run_model also verifies every linear's actual N:M sparsity.
                self.run_model(template, *extra)
            self.assertEqual(len(calls), 6)

    def test_cope_shifts_all_mlp_centers_for_every_backend_and_direction(self):
        original_prune = CoPEPruner.prune
        original_center = solvers._solve_shifted_center
        dense = tiny_llama()
        for method in ("SparseGPT", "Wanda", "OBR", "Magnitude", "ADMM"):
            for order in ("q_first", "k_first"):
                for sequential in (False, True):
                    model = copy.deepcopy(dense)
                    identities = {
                        id(layer): (index, name)
                        for index, block in enumerate(model.model.layers)
                        for name, layer in find_layers(block).items()
                    }
                    active, routes, shifts = {}, {}, {}

                    def solve(item, *args, **kwargs):
                        key = identities[id(item.layer)]
                        active["key"] = key
                        routes[key] = args[8]
                        return original_prune(item, *args, **kwargs)

                    def center(weight, *args, **kwargs):
                        result = original_center(weight, *args, **kwargs)
                        shifts[active["key"]] = float((result - weight).norm())
                        return result

                    flags = [
                        "--shift_scope",
                        "all",
                        "--method",
                        method,
                        "--shift_center",
                        "Conditional_QK_Shift",
                        "--qk_order",
                        order,
                        "--admm_iters",
                        "3",
                        "--admm_sparsify_steps",
                        "2",
                    ]
                    if sequential:
                        flags.append("--true_sequential")
                    args = self.args(*flags)
                    data = [(torch.arange(8).reshape(1, -1) + 8 * i,) for i in range(3)]
                    with (
                        self.subTest(method=method, order=order, seq=sequential),
                        patch.object(CoPEPruner, "prune", solve),
                        patch.object(solvers, "_solve_shifted_center", center),
                    ):
                        prune.prune_model(model, data, build_run_configs(args), args)
                        for name in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                            for block in (0, 1):
                                self.assertEqual(routes[(block, name)], "residual_shift")
                            # Later blocks have propagated input error even in blockwise mode.
                            self.assertGreater(shifts[(1, name)], 1e-10)

    def test_default_scope_skips_mlp_shifts_and_statistics_for_all_cope_backends(self):
        dense = tiny_llama()
        original_prune = CoPEPruner.prune
        original_stats = prune.cache_residual_shift_block_stats
        original_hessian = prune.compute_hessian_statistics
        for method in ("SparseGPT", "Wanda", "OBR", "ADMM", "Magnitude"):
            for order in ("q_first", "k_first"):
                for sequential in (False, True):
                    seen = []

                    def solve(item, *args, **kwargs):
                        is_mlp = 32 in item.layer.weight.shape
                        if is_mlp:
                            self.assertEqual(args[8], "none")
                            self.assertEqual(args[3], method)
                            self.assertFalse(
                                hasattr(item.layer, "_residual_shift_cross_covariance")
                            )
                            if method == "Magnitude":
                                self.assertIsNone(item.H_col)
                            else:
                                self.assertIsNotNone(item.H_col)
                            seen.append(item)
                        return original_prune(item, *args, **kwargs)

                    def residual_stats(*args, **kwargs):
                        self.assertTrue(all(name.startswith("self_attn.") for name in args[7]))
                        return original_stats(*args, **kwargs)

                    def hessians(*args, **kwargs):
                        if method == "Magnitude":
                            self.assertTrue(all(name.startswith("self_attn.") for name in args[4]))
                        return original_hessian(*args, **kwargs)

                    extra = [
                        "--method",
                        method,
                        "--qk_order",
                        order,
                        "--admm_iters",
                        "3",
                        "--admm_sparsify_steps",
                        "2",
                    ]
                    if sequential:
                        extra.append("--true_sequential")
                    with (
                        self.subTest(method=method, order=order, seq=sequential),
                        patch.object(CoPEPruner, "prune", solve),
                        patch.object(prune, "cache_residual_shift_block_stats", residual_stats),
                        patch.object(prune, "compute_hessian_statistics", hessians),
                    ):
                        self.run_model(dense, *extra)
                        self.assertEqual(len(seen), 6)

    def test_default_scope_matches_historical_explicit_mlp_skip(self):
        dense = tiny_llama()
        for method in ("SparseGPT", "ADMM", "Magnitude"):
            extra = [
                "--method",
                method,
                "--shift_center",
                "Conditional_QK_Shift",
                "--admm_iters",
                "3",
                "--admm_sparsify_steps",
                "2",
            ]
            default = self.run_model(dense, *extra)
            explicit = self.run_model(
                dense,
                *extra,
                "--shift_scope",
                "all",
                "--shift_skip_layers",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            )
            for a, b in zip(default.parameters(), explicit.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_skip_typo_fails_instead_of_silently_enabling_shift(self):
        with self.assertRaisesRegex(ValueError, "Unknown shift_skip_layers"):
            self.run_model(
                tiny_llama(),
                "--shift_center",
                "Conditional_QK_Shift",
                "--shift_skip_layers",
                "mlp.down_projj",
            )

    def test_scope_default_also_protects_programmatic_configs(self):
        model = tiny_llama()
        args = self.args(
            "--method",
            "ADMM",
            "--shift_center",
            "Conditional_QK_Shift",
            "--admm_iters",
            "3",
            "--admm_sparsify_steps",
            "2",
        )
        config = build_run_configs(args)
        config["pruning"].pop("shift_scope")
        original = prune.cache_residual_shift_block_stats

        def collect(*values, **kwargs):
            self.assertTrue(all(name.startswith("self_attn.") for name in values[7]))
            return original(*values, **kwargs)

        with patch.object(prune, "cache_residual_shift_block_stats", collect):
            prune.prune_model(model, [(torch.arange(8).reshape(1, -1),)], config, args)

    def test_shared_statistics_split_when_inputs_diverge(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(4, 4)
                self.b = torch.nn.Linear(4, 4)
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return (self.a(x) + self.b(x if self.calls == 1 else 2 * x),)

        block = Block()
        inputs = torch.randn(3, 5, 4)
        items = {name: SimpleNamespace(H_col=None, H_row=None) for name in ("a", "b")}
        prune.compute_hessian_statistics(
            block, 1, 1, 4, items, inputs, {}, None, compute_row_metrics=False
        )
        x = inputs.reshape(-1, 4)
        y = torch.cat([inputs[0], 2 * inputs[1], 2 * inputs[2]])
        torch.testing.assert_close(items["a"].H_col, 2 / len(x) * x.T @ x)
        torch.testing.assert_close(items["b"].H_col, 2 / len(y) * y.T @ y)
        self.assertFalse(block.a._forward_hooks)

    def test_chunked_rope_average_matches_full_tensor(self):
        moment = torch.randn(3, 4, 4)
        rotations = torch.randn(65, 4, 4)
        expected = (rotations.transpose(-1, -2)[:, None] @ moment[None] @ rotations[:, None]).mean(
            0
        )
        actual = prune._apply_rotary_to_head_moment(moment, rotations)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-6)

    def test_cache_policy_and_hooks_restored_on_failure(self):
        model = tiny_llama()
        args = self.args("--method", "SparseGPT")
        with patch("prune.compute_hessian_statistics", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                prune.prune_model(
                    model, [(torch.arange(8).reshape(1, -1),)], build_run_configs(args), args
                )
        self.assertTrue(model.config.use_cache)
        self.assertIsInstance(model.model.layers[0], torch.nn.Module)
        self.assertNotEqual(type(model.model.layers[0]).__name__, "Catcher")

    def test_conditional_directions_match_independent_linear_algebra_oracle(self):
        heads, kv, dim, width = 4, 2, 3, 8
        teacher, student = {}, {}
        for name, count in ((prune.QKV_NAMES["query"], heads), (prune.QKV_NAMES["key"], kv)):
            for layers in (teacher, student):
                layer = torch.nn.Linear(width, count * dim, bias=False)
                layer.weight.data.copy_(torch.randn_like(layer.weight))
                layers[name] = layer
        x = torch.randn(width, 30)
        h = x @ x.T + torch.eye(width)
        c = torch.randn_like(h) * 0.2
        alpha, damp = 0.1, 0.01
        for order in ("q_first", "k_first"):
            first, second = prune._qk_projection_order(order)
            count_first, count_second = (heads, kv) if order == "q_first" else (kv, heads)
            fixed = student[first].weight.double().reshape(count_first, dim, width)
            ref = teacher[first].weight.double().reshape_as(fixed)
            target = student[second].weight.double().reshape(count_second, dim, width)
            dense = teacher[second].weight.double().reshape_as(target)
            right, cross = h.double(), (h + c).double()
            left = fixed @ right @ fixed.transpose(-1, -2)
            mixed = fixed @ cross.T @ ref.transpose(-1, -2)
            if order == "q_first":
                left = left.reshape(kv, heads // kv, dim, dim).mean(1)
                mixed = mixed.reshape(kv, heads // kv, dim, dim).mean(1)
            else:
                left = left.repeat_interleave(heads // kv, 0)
                mixed = mixed.repeat_interleave(heads // kv, 0)
            right_damped = right + damp * right.diagonal().abs().mean() * torch.eye(width)
            expected = []
            for index in range(count_second):
                rhs = mixed[index] @ dense[index] @ cross - left[index] @ target[index] @ right
                ld = left[index] + damp * left[index].diagonal().abs().mean() * torch.eye(dim)
                expected.append(
                    alpha * torch.linalg.solve(right_damped.T, torch.linalg.solve(ld, rhs).T).T
                )
            actual, metric = prune.compute_conditional_qk_shift(
                teacher, student, h, c, heads, kv, dim, alpha, damp, 0, qk_order=order
            )
            torch.testing.assert_close(metric.double(), left, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(
                actual.double().reshape_as(target), torch.stack(expected), rtol=3e-4, atol=3e-5
            )

    def test_cr_is_head_local_and_beta_zero_is_exact_sparsegpt(self):
        weight = torch.randn(3, 4, 12)
        a, b = torch.randn(12, 12), torch.randn(3, 4, 4)
        h = (a @ a.T + torch.eye(12)).unsqueeze(0)
        left = b @ b.transpose(-1, -2) + torch.eye(4)

        def solve(w, metric, method, beta):
            layer = torch.nn.Linear(12, w.numel() // 12, bias=False)
            layer.weight.data.copy_(w.reshape_as(layer.weight))
            item = CoPEPruner(
                layer,
                {"act_order_col": False, "act_order_row": False},
                {"replace": 1 / 8},
            )
            item.H_col, item.H_row = h.clone(), metric.clone()
            item.prune(method=method, blocksize=4, row_compensation_beta=beta)
            return layer.weight.reshape_as(w)

        torch.testing.assert_close(
            solve(weight, left, "SparseGPT", 1),
            solve(weight, left, "CoupledOBS", 0),
            rtol=0,
            atol=0,
        )
        full = solve(weight, left, "CoupledOBS", 1)
        independent = torch.cat(
            [solve(weight[i : i + 1], left[i : i + 1], "CoupledOBS", 1) for i in range(3)]
        )
        torch.testing.assert_close(full, independent, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
