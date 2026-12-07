import torch


def damping(H, percdamp=0.01):
    diagonal = H.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(diagonal.mean(dim=-1, keepdim=True), alpha=percdamp)
    return H


def filter_dead_neuron(W, H_col, replace):
    if H_col.ndim == 2:
        H_col = H_col.unsqueeze(0)
    diagonal = H_col.diagonal(dim1=-2, dim2=-1)
    dead = diagonal == 0
    W = W.view(H_col.shape[0], -1, H_col.shape[-1])
    W *= ~dead.unsqueeze(-2)
    diagonal[dead] = replace
    return W.view(-1, H_col.shape[-1]), damping(H_col)


def get_cholesky_of_inverse(H, max_retries=8):
    U = torch.zeros_like(H)
    for i in range(len(H)):
        last_error = None
        hessian = 0.5 * (H[i] + H[i].transpose(-1, -2))
        for _ in range(max_retries):
            if not torch.isfinite(hessian).all():
                raise RuntimeError("Hessian contains NaN or Inf; cannot compute inverse Cholesky.")
            try:
                chol = torch.linalg.cholesky(hessian)
                inverse = torch.cholesky_inverse(chol)
                inverse = 0.5 * (inverse + inverse.transpose(-1, -2))
                U[i] = torch.linalg.cholesky(
                    inverse,
                    upper=True,
                )
                H[i] = hessian
                break
            except RuntimeError as exc:
                last_error = exc
                hessian = damping(hessian.unsqueeze(0)).squeeze(0)
        else:
            raise RuntimeError(
                f"Failed to compute inverse Cholesky after {max_retries} damping retries."
            ) from last_error

    return U


def reorder_col(W, H_col):
    org_shape = W.shape
    hidden_size = org_shape[-1]
    if H_col.shape[0] == 1:  # Common Hessian for all heads
        W = W.view(1, -1, hidden_size)

    perm = torch.argsort(torch.diagonal(H_col, dim1=-2, dim2=-1), dim=-1, descending=True)
    W = torch.gather(W, dim=-1, index=perm.unsqueeze(-2).expand(-1, W.shape[-2], -1))
    H_col = torch.gather(
        torch.gather(H_col, dim=-2, index=perm.unsqueeze(-1).expand(-1, -1, H_col.shape[-1])),
        dim=-1,
        index=perm.unsqueeze(-2).expand(-1, H_col.shape[-2], -1),
    )
    invperm = torch.argsort(perm, dim=-1)

    W = W.view(org_shape)

    return W, H_col, invperm


def reverse_reorder_col(W, invperm):
    org_shape = W.shape
    hidden_size = W.shape[-1]

    W = W.reshape(invperm.shape[0], -1, hidden_size)
    W = torch.gather(W, dim=-1, index=invperm.unsqueeze(-2).expand(-1, W.shape[-2], -1))
    W = W.reshape(org_shape)

    return W
