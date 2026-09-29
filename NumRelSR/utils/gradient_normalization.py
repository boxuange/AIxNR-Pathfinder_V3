"""Bounded gradient-based balancing for composite physics losses.

The original AIxNR helper used instantaneous inverse-gradient weights,
``w_i \\propto 1 / ||\\nabla L_i||``.  That can be useful for preventing one
branch from dominating, but near a good minimum a temporarily small gradient
can make one branch acquire a very large relative weight and kick the model
out of its current basin.

This module instead computes *bounded correction multipliers* around unity.
The fixed physics coefficients (data / relative / absolute / Momentum weights)
remain authoritative; gradient balancing only makes a limited correction to
those coefficients.
"""

from typing import Sequence, Tuple

import torch
import torch.distributed as dist
from torch import nn


def _ddp_average_finite(values: torch.Tensor) -> torch.Tensor:
    """Average finite scalar entries across DDP ranks, preserving ``inf`` for missing entries."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return values

    finite = torch.isfinite(values)
    safe = torch.where(finite, values, torch.zeros_like(values))
    counts = finite.to(dtype=values.dtype)
    dist.all_reduce(safe, op=dist.ReduceOp.SUM)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    return torch.where(
        counts > 0,
        safe / torch.clamp_min(counts, 1.0),
        torch.full_like(safe, float("inf")),
        )


def gradient_balance_multipliers(
        losses: Sequence[torch.Tensor],
        shared_parameters: Sequence[nn.Parameter],
        *,
        alpha: float = 0.5,
        multiplier_min: float = 0.5,
        multiplier_max: float = 2.0,
        eps: float = 1e-12,
        min_grad_norm: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Measure branch gradients and return bounded multiplicative corrections.

    For branch ``i`` with gradient norm ``G_i`` we form

    ``m_i = (mean(G) / (G_i + eps))**alpha``

    followed by clipping to ``[multiplier_min, multiplier_max]`` and a final
    normalization so that active multipliers have mean one.  The returned
    multipliers are detached constants; callers may additionally smooth them
    in time (EMA) before applying them to the fixed loss coefficients.

    Importantly, ``losses`` should be the *unweighted physical branches*.
    This preserves externally specified coefficients such as ``rel_weight``
    and ``mom_abs_weight`` instead of cancelling them through inverse-gradient
    normalization.
    """
    if len(losses) == 0:
        raise ValueError("gradient_balance_multipliers: 'losses' must be non-empty")
    if alpha < 0.0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")
    if multiplier_min <= 0.0 or multiplier_max <= 0.0:
        raise ValueError("GradNorm multipliers must be positive")
    if multiplier_min > multiplier_max:
        raise ValueError(
            f"multiplier_min={multiplier_min} exceeds multiplier_max={multiplier_max}"
        )

    device = losses[0].device
    dtype = losses[0].dtype
    grad_norms_list = []

    for loss in losses:
        if loss.dim() != 0:
            raise ValueError("Each loss in 'losses' must be a scalar tensor")

        grads = torch.autograd.grad(
            loss,
            shared_parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )

        sq_sum = torch.zeros((), device=device, dtype=dtype)
        found_grad = False
        for grad in grads:
            if grad is None or grad.numel() == 0:
                continue
            found_grad = True
            sq_sum = sq_sum + grad.pow(2).sum()

        if found_grad:
            norm = torch.sqrt(sq_sum + eps)
            norm = torch.clamp(norm, min=min_grad_norm)
            grad_norms_list.append(norm)
        else:
            grad_norms_list.append(torch.tensor(float("inf"), device=device, dtype=dtype))

    grad_norms = torch.stack(grad_norms_list)
    grad_norms = _ddp_average_finite(grad_norms)

    with torch.no_grad():
        finite = torch.isfinite(grad_norms)
        finite_count = finite.to(dtype=dtype).sum()
        safe_sum = torch.where(finite, grad_norms, torch.zeros_like(grad_norms)).sum()
        mean_grad = safe_sum / torch.clamp_min(finite_count, 1.0)

        candidate = torch.pow(
            mean_grad / torch.clamp_min(grad_norms, eps),
            float(alpha),
            )
        candidate = torch.clamp(candidate, min=multiplier_min, max=multiplier_max)
        raw = torch.where(finite, candidate, torch.ones_like(candidate))

        # Keep the balancing operation centered around one so that it does
        # not globally rescale the effective learning rate.
        active_sum = torch.where(finite, raw, torch.zeros_like(raw)).sum()
        active_mean = active_sum / torch.clamp_min(finite_count, 1.0)
        normalized = raw / torch.clamp_min(active_mean, eps)
        raw = torch.where(finite, normalized, torch.ones_like(normalized))
        raw = torch.clamp(raw, min=multiplier_min, max=multiplier_max)

    return raw.detach(), grad_norms.detach()


# Backward-compatible name retained for any external scripts.  It now uses
# bounded multipliers around unity rather than unconstrained inverse weights.
def gradient_normalized_loss(
        losses: Sequence[torch.Tensor],
        shared_parameters: Sequence[nn.Parameter],
        eps: float = 1e-12,
        min_grad_norm: float = 1e-12,
        alpha: float = 0.5,
        multiplier_min: float = 0.5,
        multiplier_max: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    multipliers, grad_norms = gradient_balance_multipliers(
        losses,
        shared_parameters,
        alpha=alpha,
        multiplier_min=multiplier_min,
        multiplier_max=multiplier_max,
        eps=eps,
        min_grad_norm=min_grad_norm,
    )
    combined = torch.zeros((), device=losses[0].device, dtype=losses[0].dtype)
    for multiplier, loss in zip(multipliers, losses):
        combined = combined + multiplier * loss
    return combined, multipliers, grad_norms
