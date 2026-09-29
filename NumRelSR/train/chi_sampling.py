"""Chi-based box sampling utilities for NumRelSR.

This module implements helper functions to:

- compute per-box chi statistics from a tensor of shape (N, C, D, H, W)
- select training indices based on chi_mad quantiles

The goal is to allow focusing training on high-information regions near
black holes while keeping validation on the full dataset.

Usage outline (example):

    from NumRelSR.train.chi_sampling import (
        compute_chi_mad,
        select_indices_by_chi_mad,
        select_topk_indices_by_chi_mad,
    )

    # dataX: (N, C, D, H, W)
    chi_mad = compute_chi_mad(dataX, chi_channel=0)
    train_indices = select_indices_by_chi_mad(
        chi_mad,
        q_mid=0.8,
        q_high=0.95,
        keep_mid=0.5,
        keep_low=0.1,
        seed=0,
    )

    # build loaders:
    from torch.utils.data import TensorDataset, Subset, DataLoader

    full_dataset = TensorDataset(dataX)
    train_dataset = Subset(full_dataset, train_indices.tolist())
    train_loader = DataLoader(train_dataset, batch_size=..., shuffle=True)
    val_loader = DataLoader(full_dataset, batch_size=..., shuffle=False)

This keeps code changes in the training script minimal: only an
additional call to these utilities and using Subset for training.
"""

from __future__ import annotations

from typing import Tuple

import torch



@torch.no_grad()
def compute_chi_mad(
    dataX: torch.Tensor,
    chi_channel: int = 0,
) -> torch.Tensor:
    """Compute per-box chi median absolute deviation (MAD) from dataX.

    Args:
        dataX: Tensor of shape (N, C, D, H, W).
        chi_channel: Index of the chi variable along the channel dimension.

    Returns:
        chi_mad: Tensor of shape (N,) containing the median absolute deviation
            of chi over spatial dimensions for each box.
    """
    if dataX.ndim != 5:
        raise ValueError(f"dataX must have shape (N, C, D, H, W), got {tuple(dataX.shape)}")

    # Select chi channel: (N, D, H, W)
    chi = dataX[:, chi_channel]
    N = chi.shape[0]

    # Flatten spatial dimensions and compute std per box
    chi_flat = chi.reshape(N, -1)
    chi_med = chi_flat.median(dim=1).values

    # Median Absolute Deviation
    chi_mad = (chi_flat - chi_med[:, None]).abs().median(dim=1).values
    return chi_mad


@torch.no_grad()
def select_indices_by_chi_mad(
    chi_mad: torch.Tensor,
    q_mid: float = 0.8,
    q_high: float = 0.95,
    keep_mid: float = 0.5,
    keep_low: float = 0.1,
    seed: int | None = 0,
) -> torch.Tensor:
    """Select training indices based on chi_mad quantiles.

    The boxes are divided into three bands according to chi_mad:

    - high-variance:  chi_mad >= q_high-quantile  -> all kept
    - mid-variance:   q_mid-quantile <= chi_mad < q_high-quantile -> keep_mid fraction
    - low-variance:   chi_mad < q_mid-quantile -> keep_low fraction

    Args:
        chi_mad: Tensor of shape (N,), per-box chi MAD.
        q_mid: Quantile for mid / low split (e.g. 0.8).
        q_high: Quantile for high / mid split (e.g. 0.95).
        keep_mid: Fraction of mid-variance boxes to keep (0-1).
        keep_low: Fraction of low-variance boxes to keep (0-1).
        seed: Random seed for reproducibility. If None, do not set seed.

    Returns:
        indices: Long tensor of selected indices (1D).
    """
    if chi_mad.ndim != 1:
        raise ValueError(f"chi_mad must be 1D, got shape {tuple(chi_mad.shape)}")
    if not (0.0 <= q_mid < q_high <= 1.0):
        raise ValueError(f"Require 0 <= q_mid < q_high <= 1, got {q_mid}, {q_high}")
    if not (0.0 <= keep_mid <= 1.0 and 0.0 <= keep_low <= 1.0):
        raise ValueError(f"keep_mid/keep_low must be in [0,1], got {keep_mid}, {keep_low}")

    N = chi_mad.shape[0]
    device = chi_mad.device

    # Compute quantile thresholds directly on chi_mad, ensuring matching dtypes
    q_tensor = torch.tensor([q_mid, q_high], dtype=chi_mad.dtype, device=device)
    q_mid_val, q_high_val = chi_mad.quantile(q_tensor).tolist()

    high_mask = chi_mad >= q_high_val
    mid_mask = (chi_mad >= q_mid_val) & (chi_mad < q_high_val)
    low_mask = chi_mad < q_mid_val

    high_idx = torch.nonzero(high_mask, as_tuple=False).squeeze(1)
    mid_idx = torch.nonzero(mid_mask, as_tuple=False).squeeze(1)
    low_idx = torch.nonzero(low_mask, as_tuple=False).squeeze(1)

    if seed is not None:
        g = torch.Generator(device=device)
        g.manual_seed(seed)
    else:
        g = None

    # Shuffle and subsample mid / low bands
    def _subsample(idx: torch.Tensor, keep: float) -> torch.Tensor:
        if idx.numel() == 0:
            return idx
        if keep >= 1.0:
            return idx
        num_keep = max(1, int(round(keep * idx.numel()))) if keep > 0.0 else 0
        if num_keep == 0:
            return idx.new_empty((0,), dtype=idx.dtype)
        perm = idx[torch.randperm(idx.numel(), generator=g)] if g is not None else idx[torch.randperm(idx.numel())]
        return perm[:num_keep]

    mid_keep = _subsample(mid_idx, keep_mid)
    low_keep = _subsample(low_idx, keep_low)

    selected = torch.cat([high_idx, mid_keep, low_keep], dim=0)
    # Optionally shuffle final indices for better mixing
    if selected.numel() > 0:
        if g is not None:
            selected = selected[torch.randperm(selected.numel(), generator=g)]
        else:
            selected = selected[torch.randperm(selected.numel())]

    return selected


@torch.no_grad()
def select_topk_indices_by_chi_mad(
    chi_mad: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Select indices of the top-K boxes by chi_mad (largest first).

    Args:
        chi_mad: Tensor of shape (N,), per-box chi MAD.
        k: Number of boxes to keep (clipped to [1, N]).

    Returns:
        indices: Long tensor of shape (K,) with indices of the largest-K
            chi_mad entries, sorted in descending chi_mad order.
    """
    if chi_mad.ndim != 1:
        raise ValueError(f"chi_mad must be 1D, got shape {tuple(chi_mad.shape)}")
    N = chi_mad.shape[0]
    if N == 0 or k <= 0:
        return torch.zeros(0, dtype=torch.long, device=chi_mad.device)
    k_eff = min(int(k), int(N))
    # torch.topk returns values and indices sorted in descending order
    _, topk_idx = torch.topk(chi_mad, k_eff, largest=True, sorted=True)
    return topk_idx
