"""CoPE's preconditioned gradual ADMM adaptation for a fixed corrected center.

This solves a row-separable right-curvature objective, not a full two-sided
ADMM reproduction. Support updates stop after sparsify_steps iterations.
"""

import math

import torch

from .sparsity import gradual_prune_mask


@torch.no_grad()
def prune_admm(
    center,
    curvature,
    sparsity,
    prunen=0,
    prunem=0,
    *,
    iterations=20,
    sparsify_steps=15,
    rho=1.0,
    mask_scope="row",
):
    if (
        iterations < 1
        or not 1 <= sparsify_steps <= iterations
        or not math.isfinite(rho)
        or rho <= 0
    ):
        raise ValueError("Require iterations >= sparsify_steps >= 1 and finite rho > 0.")
    if not torch.isfinite(center).all() or not torch.isfinite(curvature).all():
        raise ValueError("ADMM inputs must be finite.")
    shape = center.shape
    target = center.float().reshape(-1, shape[-1])
    hessian = curvature.float().squeeze(0)
    if hessian.shape != (shape[-1], shape[-1]):
        raise ValueError("ADMM requires one shared input curvature matrix.")
    hessian = 0.5 * (hessian + hessian.T)
    scale = hessian.diagonal().clamp(min=1e-12).sqrt()
    scaled_h = hessian / scale[:, None] / scale[None, :]
    target_scaled = target * scale
    system = scaled_h + rho * torch.eye(shape[-1], device=target.device)
    chol = torch.linalg.cholesky(system)
    rhs_target = target_scaled @ scaled_h
    current = target_scaled.clone()
    dual = torch.zeros_like(current)
    for step in range(1, iterations + 1):
        shifted = current + dual
        if step <= sparsify_steps:
            mask = gradual_prune_mask(
                shifted.abs(), sparsity, prunen, prunem, step / sparsify_steps, mask_scope
            )
        sparse = shifted.masked_fill(mask, 0)
        dual.add_(current - sparse)
        current = torch.cholesky_solve((rhs_target + rho * (sparse - dual)).T, chol).T
    sparse = (current + dual).masked_fill(mask, 0)
    return (sparse / scale).reshape(shape)
