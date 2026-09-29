from __future__ import annotations

from typing import Sequence

import torch

from NumRelSR.utils.hdf5_io import get_var_index, get_var_names
from NumRelSR.utils.symmetric3x3 import symmetric3x3_det, symmetric3x3_inverse


def resolve_channel_indices(
        names: Sequence[str] | None,
        variable_set: str = "gr",
) -> list[int]:
    if names is None:
        return []

    registry = get_var_index(variable_set)
    known_names = get_var_names(variable_set)

    idx: list[int] = []
    for n in names:
        if n is None:
            continue
        key = str(n).strip()
        if key == "":
            continue
        if key not in registry:
            raise KeyError(
                f"Unknown variable name {key!r} for variable_set={variable_set!r}. "
                f"Known keys: {known_names}"
            )
        idx.append(int(registry[key]))
    idx = sorted(set(idx))
    return idx


def apply_channel_selection(
        pred: torch.Tensor,
        ref: torch.Tensor,
        train_channel_indices: Sequence[int] | None,
) -> torch.Tensor:
    """
    Keep only selected trainable channels from pred; all other channels are
    clamped back to the reference tensor.

    Parameters
    ----------
    pred, ref : torch.Tensor
        Shape (B, C, D, H, W)
    train_channel_indices : Sequence[int] | None
        Channels allowed to differ from ref.
    """
    if train_channel_indices is None:
        return pred
    if len(train_channel_indices) == 0:
        return ref.detach()
    if pred.shape != ref.shape:
        raise ValueError(
            f"pred/ref shape mismatch: pred={tuple(pred.shape)} ref={tuple(ref.shape)}"
        )
    if pred.dim() != 5:
        raise ValueError(f"Expected pred/ref shape (B,C,D,H,W), got {tuple(pred.shape)}")

    C = int(pred.size(1))
    keep = torch.zeros((C,), device=pred.device, dtype=pred.dtype)
    for i in train_channel_indices:
        ii = int(i)
        if ii < 0 or ii >= C:
            raise IndexError(
                f"Channel index out of range: {ii} (C={C}); "
                f"train_channel_indices={list(train_channel_indices)}, "
                f"pred_shape={tuple(pred.shape)}, ref_shape={tuple(ref.shape)}"
            )
        keep[ii] = 1.0
    keep = keep.view(1, C, 1, 1, 1)

    ref_detached = ref.detach()
    return pred * keep + ref_detached * (1.0 - keep)


def _build_symmetric_tensor(
        y: torch.Tensor,
        channels: Sequence[int],
) -> torch.Tensor:
    """
    Build a symmetric 3x3 tensor from 6 independent channels.

    Channel order:
        (11, 12, 13, 22, 23, 33)

    Input
    -----
    y : tensor of shape (B, C, D, H, W)

    Output
    ------
    T : tensor of shape (B, D, H, W, 3, 3)
    """
    if len(channels) != 6:
        raise ValueError(f"channels must contain exactly 6 entries, got {channels}")

    c11, c12, c13, c22, c23, c33 = [int(v) for v in channels]

    T = torch.zeros(
        (*y.shape[0:1], *y.shape[2:5], 3, 3),
        dtype=y.dtype,
        device=y.device,
    )

    T[..., 0, 0] = y[:, c11, ...]
    T[..., 0, 1] = y[:, c12, ...]
    T[..., 1, 0] = y[:, c12, ...]
    T[..., 0, 2] = y[:, c13, ...]
    T[..., 2, 0] = y[:, c13, ...]
    T[..., 1, 1] = y[:, c22, ...]
    T[..., 1, 2] = y[:, c23, ...]
    T[..., 2, 1] = y[:, c23, ...]
    T[..., 2, 2] = y[:, c33, ...]

    return T


def _write_symmetric_tensor(
        y: torch.Tensor,
        T: torch.Tensor,
        channels: Sequence[int],
) -> torch.Tensor:
    """
    Write a symmetric 3x3 tensor back into 6 independent channels.

    Channel order:
        (11, 12, 13, 22, 23, 33)
    """
    if len(channels) != 6:
        raise ValueError(f"channels must contain exactly 6 entries, got {channels}")

    c11, c12, c13, c22, c23, c33 = [int(v) for v in channels]

    out = y.clone()
    out[:, c11, ...] = T[..., 0, 0]
    out[:, c12, ...] = T[..., 0, 1]
    out[:, c13, ...] = T[..., 0, 2]
    out[:, c22, ...] = T[..., 1, 1]
    out[:, c23, ...] = T[..., 1, 2]
    out[:, c33, ...] = T[..., 2, 2]
    return out


def apply_unit_det_projection(
        y: torch.Tensor,
        *,
        h_channels: Sequence[int] = (1, 2, 3, 4, 5, 6),
        det_eps: float = 1e-12,
) -> torch.Tensor:
    r"""
    Enforce det(h) = 1 by a uniform conformal rescaling of the full metric h_ij:

        h_ij <- alpha * h_ij,
        alpha = det(h)^(-1/3)

    This is exact in 3D whenever det(h) > 0.

    Notes
    -----
    - This assumes the channels store the full conformal metric h_ij, not
      perturbations around delta_ij.
    - If det(h) is non-positive or extremely small at some grid points, the
      projection is skipped there (alpha = 1) instead of introducing huge
      numerical noise. Such points indicate the network prediction has become
      unphysical.
    """
    if y.dim() != 5:
        raise ValueError(f"Expected y with shape (B,C,D,H,W), got {tuple(y.shape)}")
    if len(h_channels) != 6:
        raise ValueError(f"h_channels must contain exactly 6 entries, got {h_channels}")

    C = int(y.size(1))
    for ch in h_channels:
        ch = int(ch)
        if ch < 0 or ch >= C:
            raise IndexError(f"Unit-det projection channel out of range: {ch} (C={C})")

    h = _build_symmetric_tensor(y, h_channels)

    det_h = symmetric3x3_det(h)

    # Only project at points where det(h) is safely positive.
    good = det_h > float(det_eps)
    alpha = torch.ones_like(det_h)
    alpha[good] = torch.pow(det_h[good], -1.0 / 3.0)

    h_unit = alpha[..., None, None] * h
    out = _write_symmetric_tensor(y, h_unit, h_channels)
    return out


def apply_traceless_projection(
        y: torch.Tensor,
        *,
        A_channels: Sequence[int] = (8, 9, 10, 11, 12, 13),
        h_channels: Sequence[int] = (1, 2, 3, 4, 5, 6),
        inv_eps: float = 1e-20,
) -> torch.Tensor:
    r"""
    Metric-aware traceless projection for the conformal extrinsic curvature A_ij.

    Enforces the full geometric condition

        h^{ij} A_{ij} = 0

    by projecting

        A_ij <- A_ij - (tau / 3) h_ij,

    where

        tau = h^{ij} A_{ij},

    and h^{ij} is obtained by pointwise inversion of the symmetric metric h_ij.

    Notes
    -----
    - This is the correct traceless projection for a general conformal metric.
    - It reduces to A11 + A22 + A33 = 0 only in the flat limit h_ij = δ_ij.
    - The full matrix contraction automatically includes the off-diagonal terms
      with the correct factor of 2 for symmetric tensors.
    """
    if y.dim() != 5:
        raise ValueError(f"Expected y with shape (B,C,D,H,W), got {tuple(y.shape)}")
    if len(A_channels) != 6:
        raise ValueError(f"A_channels must contain exactly 6 entries, got {A_channels}")
    if len(h_channels) != 6:
        raise ValueError(f"h_channels must contain exactly 6 entries, got {h_channels}")

    C = int(y.size(1))
    for ch in list(A_channels) + list(h_channels):
        ch = int(ch)
        if ch < 0 or ch >= C:
            raise IndexError(f"Traceless projection channel out of range: {ch} (C={C})")

    h = _build_symmetric_tensor(y, h_channels)
    A = _build_symmetric_tensor(y, A_channels)

    h_UU = symmetric3x3_inverse(
        h,
        diagonal_regularization=float(inv_eps),
        determinant_floor=max(float(inv_eps), 1e-30),
        fallback_to_pinv=False,
    )

    # tau = h^{ij} A_ij
    tau = torch.einsum("...ij,...ij->...", h_UU, A)

    # A_ij <- A_ij - (tau/3) h_ij
    A_tf = A - (tau[..., None, None] / 3.0) * h

    out = _write_symmetric_tensor(y, A_tf, A_channels)
    return out


def apply_physical_postprocess(
        pred: torch.Tensor,
        ref: torch.Tensor,
        train_channel_indices: Sequence[int] | None,
        *,
        use_unit_det_projection: bool = False,
        use_traceless_projection: bool = False,
        unit_det_h_channels: Sequence[int] = (1, 2, 3, 4, 5, 6),
        traceless_A_channels: Sequence[int] = (8, 9, 10, 11, 12, 13),
        traceless_h_channels: Sequence[int] = (1, 2, 3, 4, 5, 6),
        det_eps: float = 1e-12,
        inv_eps: float = 1e-20,
        traceless_diag_channels: Sequence[int] = (8, 11, 13),  # legacy arg, ignored
) -> torch.Tensor:
    """
    Apply all physical output post-processing in one place.

    Current order:
      1) clamp non-trained channels back to the reference data;
      2) optionally enforce det(h) = 1;
      3) optionally enforce h^{ij} A_{ij} = 0.

    Notes
    -----
    - The legacy argument `traceless_diag_channels` is kept only to avoid
      breaking old call sites. It is ignored by the new full projection.
    - If use_unit_det_projection=True, all six h_ij channels are rescaled
      together. In your current boson-star symmetric setup this is fine even if
      h12, h13, h23 are frozen at zero, because zero stays zero under rescaling.
    - If in the future you want a fully general non-diagonal metric and also
      want strict train/freeze consistency, then all six h_ij channels should
      be trainable when unit-det projection is enabled.
    """
    out = apply_channel_selection(
        pred=pred,
        ref=ref,
        train_channel_indices=train_channel_indices,
    )

    if use_unit_det_projection:
        out = apply_unit_det_projection(
            out,
            h_channels=unit_det_h_channels,
            det_eps=det_eps,
        )

    if not use_traceless_projection:
        return out

    if train_channel_indices is not None:
        keep = {int(i) for i in train_channel_indices}
        needed_A = {int(v) for v in traceless_A_channels}
        if not needed_A.issubset(keep):
            raise ValueError(
                "use_traceless_projection=True requires all A_ij channels "
                f"{sorted(needed_A)} to be trainable, but got "
                f"train_channel_indices={sorted(keep)}"
            )

    out = apply_traceless_projection(
        out,
        A_channels=traceless_A_channels,
        h_channels=traceless_h_channels,
        inv_eps=inv_eps,
    )
    return out