"""Fast differentiable helpers for symmetric 3x3 matrices.

The NR conformal spatial metric is symmetric and always 3x3.  Calling a
fully-general batched linear algebra kernel for every grid point is therefore
unnecessarily expensive.  These helpers use the closed-form determinant and
cofactor inverse while preserving PyTorch autograd.
"""
from __future__ import annotations

import torch


def symmetric3x3_det(a: torch.Tensor) -> torch.Tensor:
    """Return det(a) for ``a[...,3,3]`` assuming symmetry."""
    if a.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (...,3,3), got {tuple(a.shape)}")
    a00 = a[..., 0, 0]
    a01 = a[..., 0, 1]
    a02 = a[..., 0, 2]
    a11 = a[..., 1, 1]
    a12 = a[..., 1, 2]
    a22 = a[..., 2, 2]
    return (
            a00 * (a11 * a22 - a12 * a12)
            - a01 * (a01 * a22 - a02 * a12)
            + a02 * (a01 * a12 - a02 * a11)
    )


def symmetric3x3_inverse(
        a: torch.Tensor,
        *,
        diagonal_regularization: float = 0.0,
        determinant_floor: float = 1e-30,
        fallback_to_pinv: bool = True,
) -> torch.Tensor:
    """Closed-form inverse for a symmetric 3x3 matrix field.

    Parameters
    ----------
    diagonal_regularization:
        Add this value to each diagonal component before inversion.  This
        mirrors the small regularisation previously used before
        ``torch.linalg.inv`` in the constraint/projection paths.
    determinant_floor:
        Matrices with non-finite or too-small determinant use the pinv fallback
        when requested.
    fallback_to_pinv:
        Preserve the previous robust behaviour on pathological points.
    """
    if a.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (...,3,3), got {tuple(a.shape)}")

    if diagonal_regularization != 0.0:
        eye = torch.eye(3, dtype=a.dtype, device=a.device)
        m = a + float(diagonal_regularization) * eye
    else:
        m = a

    a00 = m[..., 0, 0]
    a01 = m[..., 0, 1]
    a02 = m[..., 0, 2]
    a11 = m[..., 1, 1]
    a12 = m[..., 1, 2]
    a22 = m[..., 2, 2]

    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01

    det = a00 * c00 + a01 * c01 + a02 * c02
    floor = float(determinant_floor)
    good = torch.isfinite(det) & (det.abs() > floor)
    safe_det = torch.where(good, det, torch.ones_like(det))
    inv_det = safe_det.reciprocal()

    out = torch.empty_like(m)
    out[..., 0, 0] = c00 * inv_det
    out[..., 0, 1] = c01 * inv_det
    out[..., 0, 2] = c02 * inv_det
    out[..., 1, 0] = c01 * inv_det
    out[..., 1, 1] = c11 * inv_det
    out[..., 1, 2] = c12 * inv_det
    out[..., 2, 0] = c02 * inv_det
    out[..., 2, 1] = c12 * inv_det
    out[..., 2, 2] = c22 * inv_det

    if fallback_to_pinv and not bool(good.all()):
        # Pathological matrices are rare in healthy NR states, so paying for
        # pinv only on those entries is much cheaper than using a generic
        # inverse on every voxel.
        flat_m = m.reshape(-1, 3, 3)
        flat_out = out.reshape(-1, 3, 3)
        flat_good = good.reshape(-1)
        bad_idx = torch.nonzero(~flat_good, as_tuple=False).squeeze(-1)
        if bad_idx.numel() > 0:
            bad_inv = torch.linalg.pinv(flat_m.index_select(0, bad_idx))
            flat_out = flat_out.index_copy(0, bad_idx, bad_inv)
            out = flat_out.reshape_as(out)
    return out
