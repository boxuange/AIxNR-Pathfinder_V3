"""Utility for instantaneous gradient-based loss normalization.

This module implements a lightweight version of gradient normalization for
combining multiple loss components (e.g. data / relative / absolute) by
normalizing their gradient magnitudes with respect to a shared set of
parameters. It follows the high-level spirit of GradNorm (Chen et al.,
ICML 2018) but does *not* introduce additional learnable weights; instead,
it rescales losses on-the-fly based on current gradient norms.

Typical usage (inside a training step)::

    from NumRelSR.utils.gradient_normalization import gradient_normalized_loss

    # Forward
    y_pred = net(X)
    L_data = data_loss_fn(y_pred, y_true)
    L_rel  = rel_loss_fn(...)
    L_abs  = abs_loss_fn(...)

    # Choose a small shared-parameter set, e.g. last shared layer
    shared_params = list(net.shared.parameters())

    L_total, weights, grad_norms = gradient_normalized_loss(
        losses=[L_data, L_rel, L_abs],
        shared_parameters=shared_params,
    )

    optimizer.zero_grad()
    L_total.backward()
    optimizer.step()

The returned ``weights`` and ``grad_norms`` can be logged to TensorBoard or
wandb for analysis.
"""

from typing import Sequence, Tuple

import torch
import torch.distributed as dist
from torch import nn


def gradient_normalized_loss(
        losses: Sequence[torch.Tensor],
        shared_parameters: Sequence[nn.Parameter],
        eps: float = 1e-8,
        min_grad_norm: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine multiple scalar losses via instantaneous gradient normalization.

    This function computes per-loss gradient norms with respect to a set of
    shared parameters, uses their inverses to form normalized weights, and
    returns the weighted sum as the combined loss. It is a simplified,
    *non-learned* variant of GradNorm that is suitable for scenarios where
    we only want to match gradient magnitudes between several loss
    components.

    Args:
        losses:
            Iterable of scalar tensors (each must have ``requires_grad=True``),
            e.g. ``[L_data, L_rel, L_abs]``.
        shared_parameters:
            Iterable of parameters w.r.t. which gradient norms are measured,
            typically chosen as the last shared layer of the network to
            reduce compute.
        eps:
            Small constant for numerical stability when computing norms and
            inverses.
        min_grad_norm:
            Clamp value for gradient norms to avoid extremely small values
            leading to huge inverse weights.

    Returns:
        combined_loss:
            Scalar tensor equal to ``sum_i w_i * L_i``.
        weights:
            1D tensor of shape ``(K,)`` with the effective weights ``w_i``
            (sum to 1). Detached from the graph, suitable for logging.
        grad_norms:
            1D tensor of shape ``(K,)`` with the raw L2 gradient norms for
            each loss component (on the same device/dtype as ``losses[0]``).
    """
    if len(losses) == 0:
        raise ValueError("gradient_normalized_loss: 'losses' must be non-empty")

    device = losses[0].device
    dtype = losses[0].dtype
    K = len(losses)

    grad_norms_list = []
    has_any_grad = []

    # 1) Compute gradient norms for each loss w.r.t. shared_parameters
    for L in losses:
        if L.dim() != 0:
            raise ValueError("Each loss in 'losses' must be a scalar tensor")

        grads = torch.autograd.grad(
            L,
            shared_parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )

        sq_sum = torch.tensor(0.0, device=device, dtype=dtype)
        found_grad = False
        for g in grads:
            if g is None:
                continue
            if g.numel() == 0:
                continue
            found_grad = True
            sq_sum = sq_sum + g.pow(2).sum()

        if not found_grad:
            # No gradient contribution from this loss -> mark as inf so that
            # its inverse weight becomes zero in the next step.
            grad_norms_list.append(torch.tensor(float("inf"), device=device, dtype=dtype))
            has_any_grad.append(False)
        else:
            gn = torch.sqrt(sq_sum + eps)
            gn = torch.clamp(gn, min=min_grad_norm)
            grad_norms_list.append(gn)
            has_any_grad.append(True)

    grad_norms = torch.stack(grad_norms_list)  # shape: (K,)

    # In DDP use the same balancing weights on every rank.  Only K scalars are
    # communicated, and with grad_norm_update_every>1 this happens infrequently.
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        finite = torch.isfinite(grad_norms)
        safe = torch.where(finite, grad_norms, torch.zeros_like(grad_norms))
        counts = finite.to(dtype=grad_norms.dtype)
        dist.all_reduce(safe, op=dist.ReduceOp.SUM)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        grad_norms = torch.where(
            counts > 0,
            safe / torch.clamp_min(counts, 1.0),
            torch.full_like(safe, float("inf")),
            )

    # 2) Convert gradient norms to inverse weights, ignoring no-grad entries
    with torch.no_grad():
        finite_mask = torch.isfinite(grad_norms)
        inv = torch.zeros_like(grad_norms)
        inv[finite_mask] = 1.0 / (grad_norms[finite_mask] + eps)
        inv_sum = inv.sum()
        # Device-side branch avoids a CUDA synchronisation at every GradNorm
        # refresh. In the degenerate case use uniform weights.
        normalized = inv / torch.clamp_min(inv_sum, eps)
        uniform = torch.ones_like(inv) / float(K)
        weights = torch.where(inv_sum > 0, normalized, uniform)

    weights_detached = weights.detach()

    # 3) Form the combined loss using detached weights (constants for backward)
    combined = torch.zeros((), device=device, dtype=dtype)
    for w, L in zip(weights_detached, losses):
        combined = combined + w * L

    return combined, weights_detached, grad_norms
