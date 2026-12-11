import unittest

import torch

from pruners.cope import CoPEPruner


def reference(weight, upper, sparsity, blocksize):
    """Reference the upstream sorted threshold and subsequent OBS updates."""
    weight = weight.clone()
    for start in range(0, weight.shape[1], blocksize):
        end = min(start + blocksize, weight.shape[1])
        block = weight[:, start:end].clone()
        inverse = upper[start:end, start:end]
        scores = block.square() / inverse.diagonal().square()
        threshold = torch.sort(scores.flatten()).values[int(scores.numel() * sparsity)]
        mask = scores <= threshold
        errors = torch.zeros_like(block)
        for column in range(end - start):
            value = block[:, column].clone()
            pruned = value.masked_fill(mask[:, column], 0)
            weight[:, start + column] = pruned
            error = (value - pruned) / inverse[column, column]
            errors[:, column] = error
            block[:, column:] -= error[:, None] @ inverse[column, column:][None, :]
        weight[:, end:] -= errors @ upper[start:end, end:]
    return weight


class SparseGPTUnstructuredMaskTests(unittest.TestCase):
    def test_threshold_is_shared_across_rows_and_includes_ties(self):
        weight = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 4.0, 11.0, 12.0]])
        expected = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 11.0, 12.0]])
        actual = CoPEPruner.prune_block_col(None, weight.clone(), torch.eye(4), 0.5, 4)
        torch.testing.assert_close(actual, expected)

    def test_matches_upstream_after_inter_block_compensation(self):
        rng = torch.Generator().manual_seed(71)
        weight = torch.randn(7, 19, generator=rng, dtype=torch.float64)
        upper = torch.randn(19, 19, generator=rng, dtype=torch.float64).triu(1)
        upper += torch.diag(torch.linspace(1, 3, 19, dtype=torch.float64))
        for sparsity in (0.0, 0.25, 0.5, 0.8):
            for size in (4, 8, 128):
                with self.subTest(sparsity=sparsity, blocksize=size):
                    actual = CoPEPruner.prune_block_col(None, weight.clone(), upper, sparsity, size)
                    expected = reference(weight, upper, sparsity, size)
                    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_full_sparsity_is_supported_and_cross_row_budget_is_unchanged(self):
        weight = torch.tensor([[1.0, 2.0, 3.0, 4.0], [9.0, 10.0, 11.0, 12.0]])
        full = CoPEPruner.prune_block_col(None, weight.clone(), torch.eye(4), 1.0, 4)
        torch.testing.assert_close(full, torch.zeros_like(weight))
        per_row = CoPEPruner.prune_block_col(
            None, weight.clone(), torch.eye(4), 0.5, 4, unstructured_per_row=True
        )
        torch.testing.assert_close(per_row, weight.masked_fill(torch.arange(4) < 2, 0))
