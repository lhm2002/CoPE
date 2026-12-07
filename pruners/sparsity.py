"""Sparse budgets: prunen denotes survivors per contiguous N:M group."""

import torch


def make_prune_mask(score, sparsity, prunen=0, prunem=0, scope="row"):
    if not 0.0 <= sparsity <= 1.0 or scope not in {"row", "layer"}:
        raise ValueError("Require sparsity in [0, 1] and mask scope row or layer.")
    columns = score.shape[-1]
    if prunen:
        if not 0 < prunen < prunem or columns % prunem:
            raise ValueError("Invalid N:M pattern or input width.")
        grouped = score.reshape(-1, columns // prunem, prunem)
        keep = torch.topk(grouped, prunen, dim=-1, largest=True).indices
        mask = torch.ones_like(grouped, dtype=torch.bool)
        mask.scatter_(-1, keep, False)
        return mask.reshape_as(score)
    flat = score.reshape(1, -1) if scope == "layer" else score.reshape(-1, columns)
    count = int(flat.shape[-1] * sparsity)
    mask = torch.zeros_like(flat, dtype=torch.bool)
    if count:
        mask.scatter_(-1, torch.topk(flat, count, dim=-1, largest=False).indices, True)
    return mask.reshape_as(score)


def gradual_prune_mask(score, sparsity, prunen, prunem, progress, scope="row"):
    """CoPE's cubic ADMM schedule, respecting the final N:M survivor budget."""
    if progress >= 1:
        return make_prune_mask(score, sparsity, prunen, prunem, scope)
    if not prunen:
        return make_prune_mask(score, sparsity * progress**3, scope=scope)
    eligible = make_prune_mask(score, sparsity, prunen, prunem)
    candidates = score.masked_fill(~eligible, float("inf"))
    return make_prune_mask(candidates, (1 - prunen / prunem) * progress**3, scope=scope)
