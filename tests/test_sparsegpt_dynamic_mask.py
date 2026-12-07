"""Independent SparseGPT N:M loop oracle, not measured model-quality results."""

import unittest

import torch

from pruners.cope import CoPEPruner


def reference(weight, upper, blocksize, survivors, width):
    weight = weight.clone()
    output = torch.zeros_like(weight)
    for start in range(0, weight.shape[1], blocksize):
        end = min(start + blocksize, weight.shape[1])
        current = weight[:, start:end].clone()
        errors = torch.zeros_like(current)
        inverse = upper[start:end, start:end]
        mask = torch.zeros_like(current, dtype=torch.bool)
        for column in range(end - start):
            if column % width == 0:
                score = (
                    current[:, column : column + width] ** 2
                    / inverse.diagonal()[column : column + width] ** 2
                )
                mask.scatter_(
                    1,
                    column + torch.topk(score, width - survivors, dim=1, largest=False).indices,
                    True,
                )
            value = current[:, column].clone()
            pruned = value.masked_fill(mask[:, column], 0)
            output[:, start + column] = pruned
            error = (value - pruned) / inverse[column, column]
            errors[:, column] = error
            current[:, column:] -= error[:, None] @ inverse[column, column:][None, :]
        weight[:, end:] -= errors @ upper[start:end, end:]
    return output


class SparseGPTDynamicMaskTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_group_selection_matches_reference_with_intra_and_inter_block_compensation(self):
        for survivors, width in ((2, 4), (4, 8), (1, 4)):
            for blocksize in (8, 16, 128):
                with self.subTest(survivors=survivors, width=width, blocksize=blocksize):
                    torch.manual_seed(11)
                    weight = torch.randn(3, 32, dtype=torch.float64)
                    data = torch.randn(64, 32, dtype=torch.float64)
                    hessian = data.T @ data + torch.eye(32, dtype=torch.float64)
                    upper = torch.linalg.cholesky(
                        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
                    )
                    actual = CoPEPruner.prune_block_col(
                        None, weight.clone(), upper, 0.5, blocksize, survivors, width
                    )
                    expected = reference(weight, upper, blocksize, survivors, width)
                    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
                    self.assertTrue(((actual.reshape(-1, width) != 0).sum(-1) == survivors).all())

    def test_masks_are_chosen_after_prior_compensation_not_at_block_start(self):
        torch.manual_seed(0)
        weight = torch.randn(8, 16, dtype=torch.float64)
        data = torch.randn(64, 16, dtype=torch.float64)
        data[:, 4:] += 0.8 * data[:, :4].repeat(1, 3)
        hessian = 2 / 64 * data.T @ data
        hessian += 0.01 * hessian.diagonal().mean() * torch.eye(16, dtype=hessian.dtype)
        upper = torch.linalg.cholesky(
            torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
        )
        initial_scores = weight.square() / upper.diagonal().square()
        initial_mask = torch.zeros_like(weight, dtype=torch.bool).reshape(8, 4, 4)
        initial_mask.scatter_(
            -1, initial_scores.reshape(8, 4, 4).topk(2, dim=-1, largest=False).indices, True
        )
        actual = CoPEPruner.prune_block_col(None, weight.clone(), upper, 0.5, 128, 2, 4)
        self.assertGreater(int(((actual == 0) != initial_mask.reshape_as(weight)).sum()), 0)


if __name__ == "__main__":
    unittest.main()
