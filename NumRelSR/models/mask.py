"""Mask generation utilities for residual modulation."""

import torch
import numpy as np

def create_mask(tensor, zero_percentage):
    """Create a random binary mask with a given zero ratio.

    Args:
        tensor: reference tensor for shape/device
        zero_percentage: fraction of elements to zero out

    Returns:
        Mask tensor of the same shape as ``tensor`` with 0/1 entries.
    """
    tensor_shape = tensor.shape
    device = tensor.device
    num_elements = tensor.numel()
    num_zeros = int(num_elements * zero_percentage)
    mask = torch.ones(num_elements, device=device)
    mask[:num_zeros] = 0
    mask = mask[torch.randperm(num_elements)]
    mask = mask.reshape(tensor_shape)
    return mask 