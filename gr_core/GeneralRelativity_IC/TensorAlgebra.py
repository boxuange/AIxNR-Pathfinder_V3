import torch


def _compute_christoffel_reference(d1_metric: torch.Tensor, h_UU: torch.Tensor):
    """Original loop implementation kept as an FP64 regression reference."""
    LLL = torch.zeros_like(d1_metric)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                LLL[..., i, j, k] = 0.5 * (
                        d1_metric[..., j, i, k]
                        + d1_metric[..., k, i, j]
                        - d1_metric[..., j, k, i]
                )
    ULL = torch.einsum("...il,...ljk->...ijk", h_UU, LLL)
    return {"LLL": LLL, "ULL": ULL}


def compute_christoffel(d1_metric: torch.Tensor, h_UU: torch.Tensor):
    """Vectorised Christoffel symbols with the project's index convention.

    ``d1_metric[..., a,b,c] = partial_c h_ab`` and
    ``LLL[...,i,j,k] = 1/2 (D[j,i,k] + D[k,i,j] - D[j,k,i])``.
    """
    if d1_metric.shape[-3:] != (3, 3, 3):
        raise ValueError(
            f"d1_metric must end in (3,3,3), got {tuple(d1_metric.shape)}"
        )
    if h_UU.shape[-2:] != (3, 3):
        raise ValueError(f"h_UU must end in (3,3), got {tuple(h_UU.shape)}")

    # output(i,j,k) <- source(j,i,k), source(k,i,j), source(j,k,i)
    term_a = d1_metric.transpose(-3, -2)
    term_b = d1_metric.permute(*range(d1_metric.dim() - 3), -2, -1, -3)
    term_c = d1_metric.permute(*range(d1_metric.dim() - 3), -1, -3, -2)
    LLL = 0.5 * (term_a + term_b - term_c)
    ULL = torch.einsum("...il,...ljk->...ijk", h_UU, LLL)
    return {"LLL": LLL, "ULL": ULL}


# Keep the historical public name, now pointing to the verified implementation.
def compute_christoffel_fast(d1_metric: torch.Tensor, h_UU: torch.Tensor):
    return compute_christoffel(d1_metric, h_UU)


def compute_trace(tensor_LL, inverse_metric):
    return torch.einsum("...ij,...ij->...", inverse_metric, tensor_LL)


def raise_all_vector(tensor_L: torch.Tensor, inverse_metric: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...ij,...j->...i", inverse_metric, tensor_L)


def raise_all_metric(tensor_LL: torch.Tensor, inverse_metric: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...ik,...jl,...kl->...ij", inverse_metric, inverse_metric, tensor_LL)


def raise_all(tensor: torch.Tensor, inverse_metric: torch.Tensor) -> torch.Tensor:
    if len(tensor.shape) == 4:
        return tensor
    if len(tensor.shape) == 5:
        return raise_all_vector(tensor, inverse_metric)
    if len(tensor.shape) == 6:
        return raise_all_metric(tensor, inverse_metric)
    raise ValueError("raise_all only supports scalar, vector or rank-2 tensor fields.")
