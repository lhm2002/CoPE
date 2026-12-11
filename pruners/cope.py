import math

import torch

from pruners.iterative import prune_admm
from pruners.matrix_utils import (
    damping,
    filter_dead_neuron,
    get_cholesky_of_inverse,
    reorder_col,
    reverse_reorder_col,
)
from pruners.sparsity import make_prune_mask as _make_prune_mask
from utils.cli import DEFAULT_ALPHA

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _wanda_score(W: torch.Tensor, H_mat: torch.Tensor) -> torch.Tensor:
    scaler = torch.sqrt(H_mat.diagonal().clamp(min=1e-12))
    view_shape = [1] * (W.dim() - 1) + [-1]
    return W.abs() * scaler.reshape(view_shape)


def _sparsegpt_score(W: torch.Tensor, U_col: torch.Tensor) -> torch.Tensor:
    u_diag = U_col.diagonal().abs().clamp(min=1e-12)
    view_shape = [1] * (W.dim() - 1) + [-1]
    return W.square() / u_diag.square().reshape(view_shape)


def _resolve_metrics_score(method: str, metrics_score: str) -> str:
    score = (metrics_score or "auto").lower()
    if score == "auto":
        if method == "OBR":
            return "wanda"
        return "sparsegpt"
    if score == "obs":
        return "sparsegpt"
    if score in {"wanda", "sparsegpt"}:
        return score
    raise ValueError(f"Unknown metrics_score: {metrics_score}")


def _row_prune_score(
    W: torch.Tensor,
    H_mat: torch.Tensor,
    U_col: torch.Tensor,
    method: str,
    metrics_score: str,
) -> torch.Tensor:
    score = _resolve_metrics_score(method, metrics_score)
    if score == "wanda":
        return _wanda_score(W, H_mat)
    if score == "sparsegpt":
        return _sparsegpt_score(W, U_col)
    raise ValueError(f"Unknown metrics_score: {metrics_score}")


def _obs_compensate_row_general(
    W_row: torch.Tensor,
    H_mat: torch.Tensor,
    prune_mask: torch.Tensor,
    U_col: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct one output row and return its pruning error.

    When ``U_col`` is provided, the error is returned in the normalized
    Cholesky coordinates used by ``prune_block_col``. Multiplying that error
    by ``U_col`` recovers the weight-space error ``W_row - q_row``.
    """
    q_row = W_row.clone()

    for h in range(W_row.shape[0]):
        keep = torch.where(~prune_mask[h])[0]
        prune = torch.where(prune_mask[h])[0]
        if prune.numel() > 0:
            q_row[h, prune] = 0.0
        if keep.numel() == 0 or prune.numel() == 0:
            continue

        H_kk = H_mat[keep][:, keep]
        H_ks = H_mat[keep][:, prune]
        rhs = H_ks @ W_row[h, prune]
        chol = torch.linalg.cholesky(H_kk)
        delta = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
        q_row[h, keep] = W_row[h, keep] + delta

    weight_error = W_row - q_row
    if U_col is None:
        return q_row, weight_error

    # Solve error_coeff @ U_col = weight_error without forming U_col^{-1}.
    error_coeff = torch.linalg.solve_triangular(
        U_col.transpose(-1, -2),
        weight_error.transpose(-1, -2),
        upper=False,
    ).transpose(-1, -2)
    return q_row, error_coeff


def _solve_residual_shift(
    W: torch.Tensor,
    H_mat: torch.Tensor,
    C: torch.Tensor,
    shift_ridge: float = 0.0,
) -> torch.Tensor:
    C = C.to(device=H_mat.device, dtype=torch.float32)
    H_mat = 0.5 * (H_mat.float() + H_mat.float().transpose(-1, -2))
    eye = torch.eye(H_mat.shape[-1], device=H_mat.device, dtype=H_mat.dtype)
    if shift_ridge > 0.0:
        ridge = float(shift_ridge) * H_mat.diagonal().abs().mean().clamp(min=1e-12)
        H_mat = H_mat + ridge * eye
    damp = 0.0

    for _ in range(6):
        try:
            H_used = H_mat if damp == 0.0 else H_mat + damp * eye
            chol = torch.linalg.cholesky(H_used)
            M = torch.cholesky_solve(C.transpose(-1, -2), chol).transpose(-1, -2)
            break
        except RuntimeError:
            scale = H_mat.diagonal().abs().mean().clamp(min=1e-12)
            damp = max(damp * 10.0, 1e-6 * float(scale.item()))
    else:
        M = (torch.linalg.pinv(H_mat) @ C.transpose(-1, -2)).transpose(-1, -2)

    return torch.matmul(W.float(), M)


def _solve_shifted_center(
    W: torch.Tensor,
    H_mat: torch.Tensor,
    C: torch.Tensor,
    alpha: float,
    shift_ridge: float = 0.0,
) -> torch.Tensor:
    alpha = float(alpha)
    if alpha == 0.0:
        return W

    shift = alpha * _solve_residual_shift(W, H_mat, C, shift_ridge=shift_ridge)
    return (W.float() + shift).to(dtype=W.dtype)


def _reorder_square_from_invperm(mat: torch.Tensor, invperm: torch.Tensor) -> torch.Tensor:
    if mat is None:
        return None
    perm = torch.argsort(invperm.reshape(-1)).to(device=mat.device)
    return mat[perm][:, perm]


def _reorder_weight_cols(W: torch.Tensor, invperm: torch.Tensor) -> torch.Tensor:
    perm = torch.argsort(invperm.reshape(-1)).to(device=W.device)
    return W[..., perm]


def prune_wanda(
    W: torch.Tensor,
    H_col: torch.Tensor,
    sparsity: float,
    prunen: int,
    prunem: int,
) -> torch.Tensor:
    scaler = torch.sqrt(H_col[0].diagonal().clamp(min=1e-12))
    n_heads, head_dim, c_in = W.shape
    W_flat = W.reshape(-1, c_in)
    score = W_flat.abs() * scaler.unsqueeze(0)
    W_pruned = W_flat.clone()
    W_pruned[_make_prune_mask(score, sparsity, prunen, prunem)] = 0.0
    return W_pruned.reshape(n_heads, head_dim, c_in)


class CoPEPruner:
    def __init__(self, layer, solver_options, numerical_options):
        self.layer = layer
        W = self.layer.weight.data
        self.org_shape, self.org_dtype = W.shape, W.dtype

        self.H_col = None
        self.H_row = None

        self.act_order_col = solver_options["act_order_col"]
        self.act_order_row = solver_options["act_order_row"]
        self.numerical_options = numerical_options

    def preprocess(self, preserve_dead_weights=False):
        W = self.layer.weight.data.clone().float()
        H_col = self.H_col.clone()
        H_row = self.H_row.clone() if self.H_row is not None else None

        if preserve_dead_weights:
            # Magnitude must rank the actual center, even on dead input channels.
            H_col = H_col.unsqueeze(0) if H_col.ndim == 2 else H_col
            dead = H_col.diagonal(dim1=-2, dim2=-1) == 0
            H_col.diagonal(dim1=-2, dim2=-1)[dead] = self.numerical_options["replace"]
            H_col = damping(H_col)
        else:
            W, H_col = filter_dead_neuron(W, H_col, replace=self.numerical_options["replace"])
        if H_row is not None:
            H_row = 0.5 * (H_row + H_row.transpose(-1, -2))
            H_row = damping(H_row)
        if len(H_col.shape) == 2:
            H_col = H_col.unsqueeze(0)

        n_heads = H_row.shape[0] if H_row is not None else H_col.shape[0]
        hidden_size = W.shape[-1]
        if W.shape[0] % n_heads != 0:
            raise ValueError(
                f"Output rows ({W.shape[0]}) must be divisible by row-Hessian heads ({n_heads})."
            )
        head_dim = W.shape[0] // n_heads
        if H_row is not None and H_row.shape[-2:] != (head_dim, head_dim):
            raise ValueError(
                f"H_row has shape {tuple(H_row.shape)}, expected "
                f"({n_heads}, {head_dim}, {head_dim})."
            )
        W = W.view(n_heads, head_dim, hidden_size)

        self.H_col = None
        self.H_row = None
        return W, H_col, H_row

    def prune_block_col(
        self,
        W_slice,
        U_col,
        sparsity,
        blocksize,
        prunen=0,
        prunem=0,
        return_err=False,
        *,
        unstructured_per_row=False,
    ):
        columns = W_slice.shape[-1]
        if prunen != 0:
            assert columns % prunem == 0, f"C_in={columns} must be divisible by prunem={prunem}"
            assert blocksize % prunem == 0, (
                f"prune_blocksize={blocksize} must be divisible by prunem={prunem} "
                "for SparseGPT-style N:M pruning."
            )
        elif not 0.0 <= sparsity <= 1.0:
            raise ValueError("Require sparsity in [0, 1].")
        Q_slice = torch.zeros_like(W_slice)
        Err_all = torch.zeros_like(W_slice)

        for col_start in range(0, columns, blocksize):
            col_end = min(col_start + blocksize, columns)
            W1 = W_slice[..., col_start:col_end].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)

            U1 = U_col[col_start:col_end, col_start:col_end]
            if prunen:
                mask = torch.zeros_like(W1, dtype=torch.bool)
            elif unstructured_per_row:
                # The cross-row solver processes one row per head at a time.
                score = W1.square() / U1.diagonal().square().clamp(min=1e-12)
                mask = _make_prune_mask(score, sparsity)
            else:
                score = W1.square() / U1.diagonal().square()
                # Upstream SparseGPT uses a zero-based rank and includes all ties.
                # Clamp the rank only at 100% sparsity, where upstream indexes past the end.
                k = min(int(score.numel() * sparsity) + 1, score.numel())
                mask = score <= score.flatten().kthvalue(k).values

            for idx in range(col_end - col_start):
                if prunen and idx % prunem == 0:
                    # Select from compensated weights at this group, not block entry.
                    score = W1[..., idx : idx + prunem].square() / (
                        U1.diagonal()[idx : idx + prunem].square().clamp(min=1e-12)
                    )
                    removed = torch.topk(score, prunem - prunen, dim=-1, largest=False).indices
                    mask[..., idx : idx + prunem].scatter_(-1, removed, True)
                w = W1[..., idx]
                q = w.masked_fill(mask[..., idx], 0.0)
                Q1[..., idx] = q

                d = U1[idx, idx].clamp(min=1e-12)
                err = (w - q) / d
                Err1[..., idx] = err
                W1[..., idx:] -= err.unsqueeze(-1) * U1[idx, idx:].unsqueeze(0)

            Q_slice[..., col_start:col_end] = Q1
            Err_all[..., col_start:col_end] = Err1
            if col_end < columns:
                W_slice[..., col_end:] -= Err1 @ U_col[col_start:col_end, col_end:]

        if return_err:
            return Q_slice, Err_all
        return Q_slice

    def prune(
        self,
        sparsity: float = 0.5,
        prunen: int = 2,
        prunem: int = 4,
        method: str = "SparseGPT",
        blocksize: int = 128,
        row_compensation_beta: float = 1.0,
        shift_alpha: float = DEFAULT_ALPHA,
        metrics_score: str = "auto",
        shift_center: str = "none",
        shift_ridge: float = 0.0,
        *,
        admm_iters: int = 20,
        admm_sparsify_steps: int = 15,
        admm_rho: float = 1.0,
        admm_mask_scope: str = "row",
    ):
        if method == "Magnitude" and (shift_center or "none").lower() == "none":
            # Unshifted MLPs in Magnitude+CoPE need no calibration curvature.
            weight = self.layer.weight.detach().float()
            output = weight.masked_fill(_make_prune_mask(weight.abs(), sparsity, prunen, prunem), 0)
            self.layer.weight.data = output.to(self.org_dtype)
            return output.reshape(1, -1, output.shape[-1])
        assert self.H_col is not None, "Hessian should be computed first."
        beta = float(row_compensation_beta)
        if beta < 0 or not math.isfinite(beta):
            raise ValueError("row_compensation_beta must be finite and non-negative.")
        if method != "CoupledOBS" or beta == 0:
            self.H_row = None
        W, H_col, H_row = self.preprocess(preserve_dead_weights=method == "Magnitude")

        invperm_col = None
        if self.act_order_col:
            W, H_col, invperm_col = reorder_col(W, H_col)

        U_col = (
            None if method in {"Magnitude", "ADMM", "Wanda"} else get_cholesky_of_inverse(H_col)[0]
        )

        invperm_row = None
        perm_row = None
        if H_row is not None:
            for idx_head in range(H_row.shape[0]):
                diag_min = H_row[idx_head].diagonal().min()
                if diag_min <= 0:
                    H_row[idx_head] += (-diag_min + 1e-5) * torch.eye(
                        H_row.shape[-1], device=H_row.device, dtype=H_row.dtype
                    )
            U_row = get_cholesky_of_inverse(H_row)

            if self.act_order_row:
                h_row_diag = H_row.diagonal(dim1=-2, dim2=-1)
                perm_row = torch.argsort(h_row_diag.mean(dim=0), descending=True)
                invperm_row = torch.argsort(perm_row)
                W = W[:, perm_row, :]
                H_row = H_row[:, perm_row, :][:, :, perm_row]
                U_row = get_cholesky_of_inverse(H_row)
        else:
            U_row = None

        shift_center = (shift_center or "none").lower()
        conditional = shift_center == "conditional_qk_shift"
        conditional_shift = (
            getattr(self.layer, "_conditional_qk_shift", None) if conditional else None
        )
        if conditional:
            if conditional_shift is None:
                raise RuntimeError("CoPE conditional shift was not computed for this projection.")
            conditional_shift = conditional_shift.to(
                device=W.device,
                dtype=W.dtype,
            ).reshape(W.shape)
            if invperm_col is not None:
                conditional_shift = _reorder_weight_cols(
                    conditional_shift,
                    invperm_col,
                )
            if perm_row is not None:
                conditional_shift = conditional_shift[:, perm_row, :]
            W = (W.float() + conditional_shift.float()).to(dtype=W.dtype)
        elif shift_center == "residual_shift":
            C = getattr(self.layer, "_residual_shift_cross_covariance", None)
            if C is None:
                raise RuntimeError(
                    "CoPE residual statistics were not collected for this projection."
                )
            if invperm_col is not None:
                C = _reorder_square_from_invperm(C, invperm_col)
            W = _solve_shifted_center(W, H_col.squeeze(0), C, shift_alpha, shift_ridge=shift_ridge)
        if method == "Magnitude":
            Q = W.masked_fill(_make_prune_mask(W.abs(), sparsity, prunen, prunem), 0)
        elif method == "ADMM":
            Q = prune_admm(
                W,
                H_col,
                sparsity,
                prunen,
                prunem,
                iterations=admm_iters,
                sparsify_steps=admm_sparsify_steps,
                rho=admm_rho,
                mask_scope=admm_mask_scope,
            )
        elif method == "SparseGPT":
            W_flat = W.reshape(-1, W.shape[-1])
            Q = self.prune_block_col(
                W_flat,
                U_col,
                sparsity,
                blocksize,
                prunen,
                prunem,
            ).reshape(W.shape)
        elif method == "Wanda":
            Q = prune_wanda(W, H_col, sparsity, prunen, prunem)
        elif method == "OBR":
            Q = torch.zeros_like(W)
            H_mat = H_col.squeeze(0)
            for idx_row in range(W.shape[1]):
                W_row = W[:, idx_row, :]
                score = _row_prune_score(W_row, H_mat, U_col, method, metrics_score)
                mask = _make_prune_mask(score, sparsity, prunen, prunem)
                Q[:, idx_row, :], _ = _obs_compensate_row_general(W_row, H_mat, mask)
        elif method == "CoupledOBS":
            Q = torch.zeros_like(W)
            if U_row is None:
                W_flat = W.reshape(-1, W.shape[-1])
                Q = self.prune_block_col(
                    W_flat,
                    U_col,
                    sparsity,
                    blocksize,
                    prunen,
                    prunem,
                ).reshape(W.shape)
            else:
                for idx_row in range(W.shape[1]):
                    W_row = W[:, idx_row, :].clone()
                    Q_row, row_err_coeff = self.prune_block_col(
                        W_row,
                        U_col,
                        sparsity,
                        blocksize,
                        prunen,
                        prunem,
                        return_err=True,
                        unstructured_per_row=True,
                    )
                    Q[:, idx_row, :] = Q_row

                    if beta > 0 and idx_row < W.shape[1] - 1:
                        diag_r = U_row[:, idx_row, idx_row].unsqueeze(-1)
                        u_vec = U_row[:, idx_row, idx_row + 1 :] / diag_r
                        propagated_err = row_err_coeff @ U_col
                        W[:, idx_row + 1 :, :] -= (
                            beta * u_vec.unsqueeze(-1) * propagated_err.unsqueeze(1)
                        )
        else:
            raise NotImplementedError(f"Unsupported pruning method: {method}")

        if invperm_row is not None:
            Q = Q[:, invperm_row, :]
        if invperm_col is not None:
            Q = reverse_reorder_col(Q, invperm_col)

        self.layer.weight.data = Q.reshape(self.org_shape).to(self.org_dtype)
        return Q

    def clear_statistics(self):
        self.H_col = None
        self.H_row = None
        for attr in (
            "_residual_shift_cross_covariance",
            "_conditional_qk_shift",
        ):
            if hasattr(self.layer, attr):
                delattr(self.layer, attr)
