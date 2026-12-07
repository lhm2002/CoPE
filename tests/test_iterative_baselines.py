"""Run with: python -m unittest discover -s tests -v (from CoPE)."""

import unittest

import torch

from pruners.cope import CoPEPruner
from pruners.iterative import prune_admm
from pruners.sparsity import gradual_prune_mask, make_prune_mask


class BaselineTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        torch.manual_seed(7)
        self.center = torch.randn(3, 8)
        data = torch.randn(40, 8)
        self.hessian = data.T @ data / 40 + 0.1 * torch.eye(8)

    def make_pruner(self, center):
        layer = torch.nn.Linear(center.shape[-1], center.shape[0], bias=False)
        layer.weight.data.copy_(center)
        pruner = CoPEPruner(
            layer,
            {"act_order_col": False, "act_order_row": False},
            {"replace": 1 / 2048},
        )
        pruner.H_col = self.hessian.unsqueeze(0)
        return pruner

    def test_original_masks_and_gradual_nm(self):
        for keep, group in [(2, 4), (4, 8), (1, 4)]:
            for progress in [0.1, 0.5, 1.0]:
                mask = gradual_prune_mask(self.center.abs(), 0.5, keep, group, progress)
                self.assertTrue(torch.all((~mask).reshape(3, -1, group).sum(-1) >= keep))
            self.assertTrue(torch.all((~mask).reshape(3, -1, group).sum(-1) == keep))

    def test_magnitude_is_weight_only_even_for_dead_inputs(self):
        pruner = self.make_pruner(self.center)
        pruner.H_col[0, 0, :] = 0
        pruner.H_col[0, :, 0] = 0
        result = pruner.prune(method="Magnitude", prunen=2, prunem=4)
        expected = self.center.masked_fill(make_prune_mask(self.center.abs(), 0.5, 2, 4), 0)
        torch.testing.assert_close(result.reshape_as(expected), expected)

    def test_conditional_center_applied_before_magnitude_selection(self):
        pruner = self.make_pruner(self.center)
        shift = torch.randn_like(self.center) * 0.2
        pruner.layer._conditional_qk_shift = shift
        result = pruner.prune(
            method="Magnitude", shift_center="conditional_qk_shift", prunen=2, prunem=4
        )
        target = self.center + shift
        expected = target.masked_fill(make_prune_mask(target.abs(), 0.5, 2, 4), 0)
        torch.testing.assert_close(result.reshape_as(expected), expected)

    def test_admm_diagonal_curvature_is_exact_projection(self):
        for keep, group in [(0, 0), (2, 4)]:
            result = prune_admm(
                self.center,
                torch.eye(8),
                0.5,
                keep,
                group,
                iterations=30,
                sparsify_steps=1,
            )
            expected = self.center.masked_fill(
                make_prune_mask(self.center.abs(), 0.5, keep, group), 0
            )
            torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)

    def test_fixed_mask_converges_to_independent_kkt_solution(self):
        mask = make_prune_mask(self.center.abs() * self.hessian.diagonal().sqrt(), 0.5, 2, 4)
        expected = self.center.clone().masked_fill(mask, 0)
        for row in range(3):
            kept, removed = ~mask[row], mask[row]
            rhs = self.hessian[kept][:, removed] @ self.center[row, removed]
            expected[row, kept] += torch.linalg.solve(self.hessian[kept][:, kept], rhs)
        result = prune_admm(
            self.center,
            self.hessian,
            0.5,
            2,
            4,
            iterations=400,
            sparsify_steps=1,
        )
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
        self.assertLessEqual(
            ((result - self.center) @ self.hessian * (result - self.center)).sum(),
            (
                (self.center.masked_fill(mask, 0) - self.center)
                @ self.hessian
                * (self.center.masked_fill(mask, 0) - self.center)
            ).sum()
            + 1e-5,
        )

    def test_target_changes_admm_rhs_and_outputs(self):
        first = prune_admm(self.center, self.hessian, 0.5, 2, 4)
        shifted = prune_admm(self.center + 0.4, self.hessian, 0.5, 2, 4)
        self.assertFalse(torch.allclose(first, shifted))
        self.assertTrue(torch.all((first.reshape(3, 2, 4) != 0).sum(-1) == 2))
        self.assertTrue(torch.isfinite(shifted).all())

    def test_invalid_admm_budget_rejected(self):
        with self.assertRaises(ValueError):
            prune_admm(self.center, self.hessian, 0.5, iterations=3, sparsify_steps=5)


if __name__ == "__main__":
    unittest.main()
