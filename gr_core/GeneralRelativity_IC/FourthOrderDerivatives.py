import numpy as np
from tqdm.auto import tqdm, trange
import glob
import torch


def diff1(tensor: torch.Tensor, one_over_dx: float) -> torch.Tensor:
    """
    Optimized: Compute the first derivative along all spatial dimensions (x, y, z) for a PyTorch tensor
    using vectorized operations. Returns a tensor of shape (batchsize, x-4, y-4, z-4, num_variables, 3).
    """
    weight_far = tensor.new_tensor(8.333333333333333e-2)
    weight_near = tensor.new_tensor(6.666666666666667e-1)
    # Vectorized: compute all three spatial derivatives at once
    # Prepare slices for each dimension
    # For each dim, we want to keep the other dims in [2:-2]
    slices = [slice(None)] * tensor.ndim
    results = []
    for dim in range(1, 4):
        # Narrow along the current dimension
        d = (
                weight_far * tensor.narrow(dim, 0, tensor.size(dim) - 4)
                - weight_near * tensor.narrow(dim, 1, tensor.size(dim) - 4)
                + weight_near * tensor.narrow(dim, 3, tensor.size(dim) - 4)
                - weight_far * tensor.narrow(dim, 4, tensor.size(dim) - 4)
        )
        # For the other two spatial dims, also narrow to [2:-2]
        for other_dim in [1, 2, 3]:
            if other_dim != dim:
                d = d.narrow(other_dim, 2, tensor.size(other_dim) - 4)
        results.append(d * one_over_dx)
    # Stack along the last axis (spatial derivative direction)
    all_derivatives = torch.stack(results, dim=-1)
    return all_derivatives


def mixed_diff2_tensor(
        tensor: torch.tensor, i: int, j: int, one_over_dx2: float
) -> torch.tensor:
    """
    Optimized: Calculate the mixed second derivative for a PyTorch tensor along the specified spatial dimensions (i, j).
    """
    weight_far_far = tensor.new_tensor(6.94444444444444444444e-3)
    weight_near_far = tensor.new_tensor(5.55555555555555555556e-2)
    weight_near_near = tensor.new_tensor(4.44444444444444444444e-1)
    dim1 = i + 1
    dim2 = j + 1
    # Vectorized: apply all narrowings in one go
    mixed_derivative = (
            weight_far_far * tensor.narrow(dim1, 0, tensor.size(dim1) - 4).narrow(dim2, 0, tensor.size(dim2) - 4)
            - weight_near_far * tensor.narrow(dim1, 0, tensor.size(dim1) - 4).narrow(dim2, 1, tensor.size(dim2) - 4)
            + weight_near_far * tensor.narrow(dim1, 0, tensor.size(dim1) - 4).narrow(dim2, 3, tensor.size(dim2) - 4)
            - weight_far_far * tensor.narrow(dim1, 0, tensor.size(dim1) - 4).narrow(dim2, 4, tensor.size(dim2) - 4)
            - weight_near_far * tensor.narrow(dim1, 1, tensor.size(dim1) - 4).narrow(dim2, 0, tensor.size(dim2) - 4)
            + weight_near_near * tensor.narrow(dim1, 1, tensor.size(dim1) - 4).narrow(dim2, 1, tensor.size(dim2) - 4)
            - weight_near_near * tensor.narrow(dim1, 1, tensor.size(dim1) - 4).narrow(dim2, 3, tensor.size(dim2) - 4)
            + weight_near_far * tensor.narrow(dim1, 1, tensor.size(dim1) - 4).narrow(dim2, 4, tensor.size(dim2) - 4)
            + weight_near_far * tensor.narrow(dim1, 3, tensor.size(dim1) - 4).narrow(dim2, 0, tensor.size(dim2) - 4)
            - weight_near_near * tensor.narrow(dim1, 3, tensor.size(dim1) - 4).narrow(dim2, 1, tensor.size(dim2) - 4)
            + weight_near_near * tensor.narrow(dim1, 3, tensor.size(dim1) - 4).narrow(dim2, 3, tensor.size(dim2) - 4)
            - weight_near_far * tensor.narrow(dim1, 3, tensor.size(dim1) - 4).narrow(dim2, 4, tensor.size(dim2) - 4)
            - weight_far_far * tensor.narrow(dim1, 4, tensor.size(dim1) - 4).narrow(dim2, 0, tensor.size(dim2) - 4)
            + weight_near_far * tensor.narrow(dim1, 4, tensor.size(dim1) - 4).narrow(dim2, 1, tensor.size(dim2) - 4)
            - weight_near_far * tensor.narrow(dim1, 4, tensor.size(dim1) - 4).narrow(dim2, 3, tensor.size(dim2) - 4)
            + weight_far_far * tensor.narrow(dim1, 4, tensor.size(dim1) - 4).narrow(dim2, 4, tensor.size(dim2) - 4)
    )
    mixed_derivative *= one_over_dx2
    # For the remaining spatial dim, narrow to [2:-2]
    indices = [x for x in [1, 2, 3] if (x != dim1) and (x != dim2)]
    for ind in indices:
        mixed_derivative = mixed_derivative.narrow(ind, 2, tensor.size(ind) - 4)
    return mixed_derivative


def diff2_multidim(tensor: torch.tensor, i: int, one_over_dx2: float) -> torch.tensor:
    """
    Optimized: Calculate the second derivative for a multi-dimensional PyTorch tensor along the specified spatial dimension.
    """
    weight_far = tensor.new_tensor(8.33333333333333333333e-2)
    weight_near = tensor.new_tensor(1.33333333333333333333e0)
    weight_local = tensor.new_tensor(2.50000000000000000000e0)
    dim = i + 1
    # Vectorized: apply all narrowings in one go
    second_derivative = (
            -weight_far * tensor.narrow(dim, 0, tensor.size(dim) - 4)
            + weight_near * tensor.narrow(dim, 1, tensor.size(dim) - 4)
            - weight_local * tensor.narrow(dim, 2, tensor.size(dim) - 4)
            + weight_near * tensor.narrow(dim, 3, tensor.size(dim) - 4)
            - weight_far * tensor.narrow(dim, 4, tensor.size(dim) - 4)
    )
    indices = [x for x in [1, 2, 3] if x != dim]
    for ind in indices:
        second_derivative = second_derivative.narrow(ind, 2, tensor.size(ind) - 4)
    return second_derivative * one_over_dx2


def diff2(tensor: torch.Tensor, one_over_dx2: float) -> torch.Tensor:
    """Compute the symmetric Hessian using six independent components.

    The previous implementation evaluated all nine (i,j) pairs even though
    mixed derivatives satisfy d_ij=d_ji.  We evaluate the three diagonal and
    three unique mixed components once, then mirror the latter.
    """
    batch_size, x_dim, y_dim, z_dim, num_var = tensor.shape
    derivative_tensor = torch.empty(
        (batch_size, x_dim - 4, y_dim - 4, z_dim - 4, num_var, 3, 3),
        dtype=tensor.dtype,
        device=tensor.device,
    )

    for i in range(3):
        derivative_tensor[..., i, i] = diff2_multidim(tensor, i, one_over_dx2)

    for i in range(3):
        for j in range(i + 1, 3):
            mixed = mixed_diff2_tensor(tensor, i, j, one_over_dx2)
            derivative_tensor[..., i, j] = mixed
            derivative_tensor[..., j, i] = mixed

    return derivative_tensor


def diff1_selected(
        tensor: torch.Tensor,
        one_over_dx: float,
        channel_indices,
) -> torch.Tensor:
    """First derivatives for only the requested field channels."""
    idx = torch.as_tensor(channel_indices, dtype=torch.long, device=tensor.device)
    selected = torch.index_select(tensor, dim=-1, index=idx)
    return diff1(selected, one_over_dx)


def diff2_selected(
        tensor: torch.Tensor,
        one_over_dx2: float,
        channel_indices,
) -> torch.Tensor:
    """Second derivatives for only the requested field channels."""
    idx = torch.as_tensor(channel_indices, dtype=torch.long, device=tensor.device)
    selected = torch.index_select(tensor, dim=-1, index=idx)
    return diff2(selected, one_over_dx2)
