"""Constraint visualization utilities (simplified).

This module is intentionally minimal. It keeps only the public functions used
by ``NumRelSR/train/main.py`` and provides lightweight outputs (slices and
histograms) to reduce maintenance burden.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from NumRelSR.utils.symmetric3x3 import symmetric3x3_inverse

from NumRelSR.train.data import build_neighbor_index_map, build_neighbor_map_from_hdf5_paths
from NumRelSR.utils.constraints import build_halo_patches_from_boxes, compute_constraints_physical_region
from NumRelSR.utils.hdf5_io import build_constraint_masks, load_level_volume
from NumRelSR.utils.channel_utils import apply_physical_postprocess

from gr_core.GeneralRelativity_IC.Utils import TensorDict, keys, keys_boson
from gr_core.GeneralRelativity_IC.FourthOrderDerivatives import diff1, diff2
from gr_core.GeneralRelativity_IC.TensorAlgebra import compute_christoffel
from gr_core.GeneralRelativity_IC.Constraints import (
    constraint_equations,
    complex_scalar_field_matter_terms_mini_boson,
)


def _slice_center(arr3: np.ndarray, axis: int) -> np.ndarray:
    if arr3.ndim != 3:
        raise ValueError(f"Expected 3D array, got {arr3.shape}")
    idx = arr3.shape[axis] // 2
    slc = [slice(None)] * 3
    slc[axis] = idx
    out = arr3[tuple(slc)]
    return out


def _make_box_indices(N: int, num_boxes: int, box_indices: Optional[list[int]] = None) -> list[int]:
    if box_indices is None:
        return list(range(min(int(num_boxes), int(N))))
    indices = [int(i) for i in box_indices]
    if num_boxes is not None:
        indices = indices[: min(int(num_boxes), len(indices))]
    return indices


def _select_device(device: Optional[torch.device] = None) -> torch.device:
    """Select a compute device (CUDA if available, otherwise CPU)."""
    if device is not None:
        return device
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _ensure_neighbor_map(
        neighbor_map: dict[int, dict[str, int | None]] | None,
        data: torch.Tensor,
        hdf5_paths: str | list[str] | None,
        level_name: str,
        x_range=None,
        y_range=None,
        z_range=None,
) -> dict[int, dict[str, int | None]]:
    if neighbor_map is not None:
        return neighbor_map

    if hdf5_paths is None:
        raise ValueError("neighbor_map is required unless hdf5_paths is provided for fallback.")
    neighbor_map = build_neighbor_map_from_hdf5_paths(
        hdf5_paths,
        level_name=level_name,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
        expected_boxes=data.shape[0],
    )
    if neighbor_map is None:
        raise ValueError("Failed to rebuild neighbor_map: no HDF5 positions found.")
    return neighbor_map


def _predict_all_boxes(
        net: torch.nn.Module,
        data: torch.Tensor,
        downsample: int,
        device: torch.device,
        batch_size: int = 8,
        train_channel_indices: Optional[list[int]] = None,
        use_unit_det_projection: bool = False,
        use_traceless_projection: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run inference on a set of boxes.

    Returns CPU tensors ``(y_pred_all, y_interp_all)`` with shape (N, C, D, H, W).
    """
    if data.ndim != 5:
        raise ValueError(f"Expected data (N,C,D,H,W), got {tuple(data.shape)}")
    net_was_training = net.training
    net.eval()
    N = int(data.shape[0])
    y_pred_list: list[torch.Tensor] = []
    y_interp_list: list[torch.Tensor] = []
    bs = max(int(batch_size), 1)
    with torch.no_grad():
        for s in range(0, N, bs):
            y = data[s: s + bs].to(device=device, dtype=torch.double)
            x = y[:, :, ::downsample, ::downsample, ::downsample].clone()
            y_pred, y_interp = net(x)
            y_pred = apply_physical_postprocess(
                pred=y_pred,
                ref=y,
                train_channel_indices=train_channel_indices,
                use_unit_det_projection=bool(use_unit_det_projection),
                use_traceless_projection=bool(use_traceless_projection),
            )
            y_pred_list.append(y_pred.detach().cpu())
            y_interp_list.append(y_interp.detach().cpu())
    if net_was_training:
        net.train()
    return torch.cat(y_pred_list, dim=0), torch.cat(y_interp_list, dim=0)


def _compute_constraints_full_volume(
        vol_dhwc: torch.Tensor,
        oneoverdx: float,
        device: torch.device,
        *,
        variable_set: str | None = None,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute |Ham| and ||Mom|| on a full (ghost-free) volume.

    Args:
        vol_dhwc: (D, H, W, C) tensor (no ghost cells).
        oneoverdx: inverse grid spacing.
        device: torch device.
        variable_set: "gr" or "bosonstar"; if None, inferred from channel count.
        G_Newton: Newton constant for boson-star matter terms.
        scalar_mass: Scalar mass in V = m^2 |phi|^2 for mini boson star.

    Returns:
        ham_abs: (D-4, H-4, W-4)
        mom_norm: (D-4, H-4, W-4)
    """
    if vol_dhwc.dim() != 4:
        raise ValueError(f"Expected vol_dhwc with shape (D,H,W,C), got {tuple(vol_dhwc.shape)}")

    n_channels = int(vol_dhwc.size(-1))
    if variable_set is None:
        variable_set = "bosonstar" if n_channels >= 29 else "gr"
    variable_set = str(variable_set).strip().lower()

    if variable_set == "gr":
        active_keys = keys
    elif variable_set == "bosonstar":
        active_keys = keys_boson
    else:
        raise ValueError(f"Unknown variable_set={variable_set!r}; expected 'gr' or 'bosonstar'.")

    required_channels = len(active_keys)
    if n_channels < required_channels:
        raise ValueError(
            f"Full volume has {n_channels} channels but variable_set={variable_set!r} "
            f"requires at least {required_channels} channels."
        )

    # Keep exactly the channels required by the active variable set.
    vol_use = vol_dhwc[..., :required_channels]

    data = vol_use.to(device=device, dtype=torch.double).unsqueeze(0)  # (1, D, H, W, C)
    D, H, W, _ = vol_use.shape
    if D <= 4 or H <= 4 or W <= 4:
        raise ValueError(f"Full volume too small for 4th-order stencils: {(D, H, W)}")

    data_cut = data[:, 2:-2, 2:-2, 2:-2, :]
    vars_td = TensorDict(data_cut, active_keys)
    d1_td = TensorDict(diff1(data, oneoverdx), active_keys)
    d2_td = TensorDict(diff2(data, oneoverdx**2), active_keys)

    h = vars_td["h"]
    eps = h.new_tensor(1e-20)
    eye = torch.eye(3, device=h.device, dtype=h.dtype)
    h = h + eps * eye
    try:
        h_UU = symmetric3x3_inverse(
            h, diagonal_regularization=0.0, determinant_floor=1e-30, fallback_to_pinv=False
        )
    except RuntimeError:
        h_UU = torch.linalg.pinv(h)
    chris = compute_christoffel(d1_td["h"], h_UU)

    matter_terms = None
    if variable_set == "bosonstar":
        matter_terms = complex_scalar_field_matter_terms_mini_boson(
            vars_td,
            d1_td,
            h_UU,
            scalar_mass=float(scalar_mass),
        )

    constraints = constraint_equations(
        vars_td,
        d1_td,
        d2_td,
        h_UU,
        chris,
        matter_terms=matter_terms,
        G_Newton=float(G_Newton),
    )
    ham = constraints["Ham"][0]
    mom = constraints["Mom"][0]
    ham_abs = torch.abs(ham).double()
    mom_norm = torch.linalg.norm(mom, dim=-1).double()
    return ham_abs, mom_norm


def _save_constraint_slices(
        out_png: str,
        ham_true: np.ndarray,
        ham_pred: np.ndarray,
        mom_true: np.ndarray,
        mom_pred: np.ndarray,
        title: str,
) -> None:
    """Save a lightweight 2x2 slice panel for Ham/Mom at the center plane."""
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    ham_t = _slice_center(ham_true, axis=0)
    ham_p = _slice_center(ham_pred, axis=0)
    mom_t = _slice_center(mom_true, axis=0)
    mom_p = _slice_center(mom_pred, axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle(title)
    im00 = axes[0, 0].imshow(np.log10(np.abs(ham_t) + 1e-30), cmap="viridis")
    axes[0, 0].set_title("log10|Ham| true")
    fig.colorbar(im00, ax=axes[0, 0], shrink=0.8)
    im01 = axes[0, 1].imshow(np.log10(np.abs(ham_p) + 1e-30), cmap="viridis")
    axes[0, 1].set_title("log10|Ham| pred")
    fig.colorbar(im01, ax=axes[0, 1], shrink=0.8)
    im10 = axes[1, 0].imshow(np.log10(np.abs(mom_t) + 1e-30), cmap="magma")
    axes[1, 0].set_title("log10||Mom|| true")
    fig.colorbar(im10, ax=axes[1, 0], shrink=0.8)
    im11 = axes[1, 1].imshow(np.log10(np.abs(mom_p) + 1e-30), cmap="magma")
    axes[1, 1].set_title("log10||Mom|| pred")
    fig.colorbar(im11, ax=axes[1, 1], shrink=0.8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def _compute_constraint_fields(
        output: torch.Tensor,
        oneoverdx: float,
        device: torch.device,
        *,
        variable_set: str | None = None,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-point |Ham| and ||Mom|| on the physical region.

    This uses the shared compute_constraints_physical_region helper so that
    visualization is consistent with training.

    Args:
        output: prediction tensor of shape (B, C, D, H, W)
        oneoverdx: inverse grid spacing
        device: computation device
        variable_set: "gr" or "bosonstar"; if None, inferred from channel count.
        G_Newton: Newton constant for boson-star matter terms.
        scalar_mass: Scalar mass in V = m^2 |phi|^2 for mini boson star.

    Returns:
        Tuple (ham_abs, mom_norm) with shape (B, D_phys, H_phys, W_phys),
        both on the same device as ``output``.
    """
    out = output.to(device=device, dtype=torch.double)
    ham_phys, mom_phys = compute_constraints_physical_region(
        out,
        oneoverdx=oneoverdx,
        precision=torch.float64,
        variable_set=variable_set,
        G_Newton=float(G_Newton),
        scalar_mass=float(scalar_mass),
    )

    ham_abs = torch.abs(ham_phys).double()
    mom_norm = torch.linalg.norm(mom_phys, dim=-1).double()
    return ham_abs, mom_norm


def _blend_prediction_seams_inplace(
        preds: torch.Tensor,
        neighbor_map: dict[int, dict[str, int | None]],
        width: int,
) -> None:
    width = int(width)
    if width <= 0:
        return
    if preds.ndim != 5:
        raise ValueError(f"Expected preds with shape (N,C,D,H,W), got {tuple(preds.shape)}")
    n, c, d, h, w = preds.shape
    if width * 2 > min(d, h, w):
        raise ValueError(f"blend width {width} too large for box size {(d, h, w)}")

    ramp = torch.linspace(0.0, 1.0, steps=width, dtype=preds.dtype, device=preds.device)
    ramp_rev = 1.0 - ramp

    for i in range(int(n)):
        neigh = neighbor_map.get(int(i), {})

        j = neigh.get("xp")
        if j is not None:
            j = int(j)
            a = preds[i, :, -width:, :, :]
            b = preds[j, :, :width, :, :]
            wa = ramp_rev.view(1, width, 1, 1)
            wb = ramp.view(1, width, 1, 1)
            blended = a * wa + b * wb
            preds[i, :, -width:, :, :] = blended
            preds[j, :, :width, :, :] = blended

        j = neigh.get("yp")
        if j is not None:
            j = int(j)
            a = preds[i, :, :, -width:, :]
            b = preds[j, :, :, :width, :]
            wa = ramp_rev.view(1, 1, width, 1)
            wb = ramp.view(1, 1, width, 1)
            blended = a * wa + b * wb
            preds[i, :, :, -width:, :] = blended
            preds[j, :, :, :width, :] = blended

        j = neigh.get("zp")
        if j is not None:
            j = int(j)
            a = preds[i, :, :, :, -width:]
            b = preds[j, :, :, :, :width]
            wa = ramp_rev.view(1, 1, 1, width)
            wb = ramp.view(1, 1, 1, width)
            blended = a * wa + b * wb
            preds[i, :, :, :, -width:] = blended
            preds[j, :, :, :, :width] = blended


def _blend_volume_seams_np(field: np.ndarray, block: int, width: int) -> np.ndarray:
    """Overlap-tile-like seam blending on a full 3D field.

    This operates on the *assembled* full-volume field (e.g. box-wise
    constraints) and smooths discontinuities at box boundaries by blending a
    small slab on both sides of each boundary.
    """
    if field.ndim != 3:
        raise ValueError(f"Expected 3D field (D,H,W), got {field.ndim}D")
    block = int(block)
    width = int(width)
    if block <= 0 or width <= 0:
        return field

    D, H, W = field.shape
    if width * 2 >= block:
        raise ValueError(f"blend width {width} must satisfy 2*width < block={block}")

    out = field.copy()
    ramp = np.linspace(0.0, 1.0, num=width, dtype=np.float64)
    ramp_rev = 1.0 - ramp

    def _blend_axis(axis: int) -> None:
        n = out.shape[axis]
        boundaries = [b for b in range(block, n, block)]
        for b in boundaries:
            if b - width < 0 or b + width > n:
                continue
            slL = [slice(None)] * 3
            slR = [slice(None)] * 3
            slL[axis] = slice(b - width, b)
            slR[axis] = slice(b, b + width)
            A = out[tuple(slL)].astype(np.float64, copy=False)
            B = out[tuple(slR)].astype(np.float64, copy=False)

            if axis == 0:
                wa = ramp_rev[:, None, None]
                wb = ramp[:, None, None]
            elif axis == 1:
                wa = ramp_rev[None, :, None]
                wb = ramp[None, :, None]
            else:
                wa = ramp_rev[None, None, :]
                wb = ramp[None, None, :]

            blended = A * wa + B * wb
            out[tuple(slL)] = blended
            out[tuple(slR)] = blended

    _blend_axis(0)
    _blend_axis(1)
    _blend_axis(2)
    return out


def _make_starts(n: int, patch: int, stride: int) -> list[int]:
    if n <= patch:
        return [0]
    starts = list(range(0, n - patch + 1, stride))
    if starts[-1] != (n - patch):
        starts.append(n - patch)
    return starts


def _make_starts_offset(n: int, patch: int, stride: int, offset: int) -> list[int]:
    """Like _make_starts but with a non-negative starting offset.

    Ensures coverage of the last patch ending at n-patch.
    """
    if n <= patch:
        return [0]
    offset = int(offset)
    stride = int(stride)
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    if offset >= stride:
        offset = offset % stride

    starts = list(range(offset, n - patch + 1, stride))
    if len(starts) == 0:
        starts = [0]
    if starts[0] != 0:
        starts = [0] + starts
    if starts[-1] != (n - patch):
        starts.append(n - patch)
    starts = sorted(set(int(s) for s in starts if 0 <= s <= (n - patch)))
    return starts


def _hann_1d(p: int, dtype: np.dtype = np.float64) -> np.ndarray:
    p = int(p)
    if p <= 1:
        return np.ones((p,), dtype=dtype)
    n = np.arange(p, dtype=dtype)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (p - 1))
    return w.astype(dtype, copy=False)


def _weight_3d_hann(p: int, dtype: np.dtype = np.float64) -> np.ndarray:
    w = _hann_1d(p, dtype=dtype)
    # Avoid exact zeros at window endpoints.
    w_floor = np.array(1e-3, dtype=dtype)
    w = np.maximum(w, w_floor)
    w = w / np.max(w)
    W = (w[:, None, None] * w[None, :, None] * w[None, None, :]).astype(dtype, copy=False)
    return W


def _constraint_quantiles(
        field: np.ndarray,
        qs: tuple[float, ...],
        mask: Optional[np.ndarray] = None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if mask is not None:
        if mask.shape != field.shape:
            raise ValueError(f"mask shape {mask.shape} does not match field shape {field.shape}")
        data = field[mask.astype(bool)]
    else:
        data = field.reshape(-1)
    if data.size == 0:
        for q in qs:
            out[f"q{int(round(q*100)):02d}"] = float("nan")
        out["mean"] = float("nan")
        out["max"] = float("nan")
        return out

    def _q_label(q: float) -> str:
        pct = 100.0 * float(q)
        s = f"{pct:.1f}"
        if s.endswith(".0"):
            s = s[:-2]
        return f"q{s}"

    for q in qs:
        out[_q_label(q)] = float(np.quantile(data, q))
    out["mean"] = float(np.mean(data))
    out["max"] = float(np.max(data))
    return out


def _save_constraint_histograms(
        out_png: str,
        ham_true: np.ndarray,
        ham_pred: np.ndarray,
        mom_true: np.ndarray,
        mom_pred: np.ndarray,
        title: str,
        mask: Optional[np.ndarray] = None,
) -> None:
    eps = 1e-30
    if mask is not None:
        if mask.shape != ham_true.shape:
            raise ValueError(f"mask shape {mask.shape} does not match constraints shape {ham_true.shape}")
        m = mask.astype(bool)
        ham_t = np.log10(np.abs(ham_true[m]) + eps)
        ham_p = np.log10(np.abs(ham_pred[m]) + eps)
        mom_t = np.log10(np.abs(mom_true[m]) + eps)
        mom_p = np.log10(np.abs(mom_pred[m]) + eps)
    else:
        ham_t = np.log10(np.abs(ham_true).ravel() + eps)
        ham_p = np.log10(np.abs(ham_pred).ravel() + eps)
        mom_t = np.log10(np.abs(mom_true).ravel() + eps)
        mom_p = np.log10(np.abs(mom_pred).ravel() + eps)

    def _auto_range(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        lo = float(np.quantile(np.concatenate([a, b]), 0.001))
        hi = float(np.quantile(np.concatenate([a, b]), 0.999))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
            lo, hi = float(np.min(np.concatenate([a, b]))), float(np.max(np.concatenate([a, b])))
        pad = 0.05 * max(1e-6, hi - lo)
        return lo - pad, hi + pad

    ham_lo, ham_hi = _auto_range(ham_t, ham_p)
    mom_lo, mom_hi = _auto_range(mom_t, mom_p)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(ham_t, bins=80, range=(ham_lo, ham_hi), alpha=0.35, label="true")
    axes[0].hist(ham_p, bins=80, range=(ham_lo, ham_hi), alpha=0.35, label="pred")
    axes[0].set_xlabel("log10(|Ham|)")
    axes[0].set_ylabel("count")
    axes[0].legend()
    axes[0].set_title("Ham")

    axes[1].hist(mom_t, bins=80, range=(mom_lo, mom_hi), alpha=0.35, label="true")
    axes[1].hist(mom_p, bins=80, range=(mom_lo, mom_hi), alpha=0.35, label="pred")
    axes[1].set_xlabel("log10(||Mom||)")
    axes[1].set_ylabel("count")
    axes[1].legend()
    axes[1].set_title("Mom")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def _predict_volume_sliding_window(
        net: torch.nn.Module,
        vol_cdhw: torch.Tensor,
        patch: int,
        stride: int,
        device: torch.device,
        weight: np.ndarray | None,
        batch_size: int = 1,
        progress_every: int = 50,
        start_offsets: tuple[int, int, int] = (0, 0, 0),
        train_channel_indices: Optional[list[int]] = None,
        use_unit_det_projection: bool = False,
        use_traceless_projection: bool = False,
) -> torch.Tensor:
    if vol_cdhw.dim() != 4:
        raise ValueError(f"Expected vol_cdhw (C,D,H,W), got {tuple(vol_cdhw.shape)}")
    c, D, H, W = [int(x) for x in vol_cdhw.shape]
    patch = int(patch)
    stride = int(stride)
    if weight is None:
        weight_t = torch.ones((patch, patch, patch), dtype=torch.double, device="cpu")
    else:
        if weight.shape != (patch, patch, patch):
            raise ValueError(f"weight must have shape {(patch, patch, patch)}, got {weight.shape}")
        weight_t = torch.from_numpy(weight).to(dtype=torch.double, device="cpu")

    od, oh, ow = (int(start_offsets[0]), int(start_offsets[1]), int(start_offsets[2]))
    starts_d = _make_starts_offset(D, patch, stride, od)
    starts_h = _make_starts_offset(H, patch, stride, oh)
    starts_w = _make_starts_offset(W, patch, stride, ow)

    coords: list[tuple[int, int, int]] = []
    for sd in starts_d:
        for sh in starts_h:
            for sw in starts_w:
                coords.append((sd, sh, sw))
    total = len(coords)
    if total == 0:
        raise RuntimeError("No sliding-window coords generated")

    accum = torch.zeros((c, D, H, W), dtype=torch.double, device="cpu")
    wacc = torch.zeros((D, H, W), dtype=torch.double, device="cpu")

    net_was_training = net.training
    net.eval()

    batch_size = max(1, int(batch_size))
    progress_every = max(1, int(progress_every))
    t0 = time.time()
    done = 0

    with torch.no_grad():
        for i in range(0, total, batch_size):
            chunk = coords[i: i + batch_size]
            x_list = []
            for (sd, sh, sw) in chunk:
                patch_cpu = vol_cdhw[:, sd: sd + patch, sh: sh + patch, sw: sw + patch]
                x_list.append(patch_cpu)
            x = torch.stack(x_list, dim=0).to(device=device, dtype=torch.double)

            y_pred, _ = net(x)
            y_pred = apply_physical_postprocess(
                pred=y_pred,
                ref=x,
                train_channel_indices=train_channel_indices,
                use_unit_det_projection=bool(use_unit_det_projection),
                use_traceless_projection=bool(use_traceless_projection),
            )
            y_cpu = y_pred.detach().cpu()

            for b, (sd, sh, sw) in enumerate(chunk):
                y = y_cpu[b]
                accum[:, sd: sd + patch, sh: sh + patch, sw: sw + patch] += y * weight_t
                wacc[sd: sd + patch, sh: sh + patch, sw: sw + patch] += weight_t

            done += len(chunk)
            if done % progress_every == 0 or done == total:
                dt = max(1e-6, time.time() - t0)
                rate = done / dt
                eta = (total - done) / max(1e-9, rate)
                print(f"[sliding_window] done {done}/{total} patches | {rate:.2f} patch/s | ETA {eta/60.0:.1f} min")

    if net_was_training:
        net.train()

    eps = 1e-12
    wacc_safe = torch.clamp(wacc, min=eps)
    out = accum / wacc_safe.unsqueeze(0)
    return out


def _predict_volume_whole(
        net: torch.nn.Module,
        vol_cdhw: torch.Tensor,
        device: torch.device,
        train_channel_indices: Optional[list[int]] = None,
        use_unit_det_projection: bool = False,
        use_traceless_projection: bool = False,
) -> torch.Tensor:
    if vol_cdhw.dim() != 4:
        raise ValueError(f"Expected vol_cdhw (C,D,H,W), got {tuple(vol_cdhw.shape)}")

    net_was_training = net.training
    net.eval()
    with torch.no_grad():
        x = vol_cdhw.unsqueeze(0).to(device=device, dtype=torch.double)
        y_pred, _ = net(x)
        y_pred = apply_physical_postprocess(
            pred=y_pred,
            ref=x,
            train_channel_indices=train_channel_indices,
            use_unit_det_projection=bool(use_unit_det_projection),
            use_traceless_projection=bool(use_traceless_projection),
        )
        y = y_pred[0].detach().cpu()
    if net_was_training:
        net.train()
    return y


def _seam_jump_stats(
        field: np.ndarray,
        block: int,
        mask: Optional[np.ndarray] = None,
) -> dict[str, float]:
    if field.ndim != 3:
        raise ValueError(f"Expected 3D field, got {field.shape}")
    if mask is not None:
        if mask.shape != field.shape:
            raise ValueError(f"mask shape {mask.shape} does not match field shape {field.shape}")
    block = int(block)
    if block <= 0:
        return {"mean": float("nan"), "max": float("nan"), "count": 0.0}

    def _axis_stats(axis: int) -> tuple[float, float, int]:
        n = int(field.shape[axis])
        boundaries = [b for b in range(block, n, block)]
        if len(boundaries) == 0:
            return 0.0, 0.0, 0
        mean_list: list[float] = []
        max_list: list[float] = []
        for b in boundaries:
            sl0 = [slice(None)] * 3
            sl1 = [slice(None)] * 3
            sl0[axis] = slice(b - 1, b)
            sl1[axis] = slice(b, b + 1)
            a = field[tuple(sl0)]
            c = field[tuple(sl1)]
            d = np.abs(c - a)
            if mask is not None:
                m0 = mask[tuple(sl0)]
                m1 = mask[tuple(sl1)]
                md = (m0 & m1).astype(bool)
                if md.any():
                    dv = d[md]
                    mean_list.append(float(dv.mean()))
                    max_list.append(float(dv.max()))
            else:
                mean_list.append(float(d.mean()))
                max_list.append(float(d.max()))
        if len(mean_list) == 0:
            return 0.0, 0.0, len(boundaries)
        return float(np.mean(mean_list)), float(np.max(max_list)), len(boundaries)

    m0, x0, n0 = _axis_stats(0)
    m1, x1, n1 = _axis_stats(1)
    m2, x2, n2 = _axis_stats(2)
    return {
        "mean_axis0": m0,
        "max_axis0": x0,
        "count_axis0": float(n0),
        "mean_axis1": m1,
        "max_axis1": x1,
        "count_axis1": float(n1),
        "mean_axis2": m2,
        "max_axis2": x2,
        "count_axis2": float(n2),
    }


def visualize_constraints_and_gradients_for_boxes(
        net: torch.nn.Module,
        data: torch.Tensor,
        oneoverdx: float,
        downsample: int,
        output_dir: str,
        num_boxes: int = 10,
        device: Optional[torch.device] = None,
        prefix: str = "test",
        loss_fn: Optional[callable] = None,
        box_indices: Optional[list[int]] = None,
        neighbor_map: dict[int, dict[str, int | None]] | None = None,
        hdf5_paths: str | list[str] | None = None,
        level_name: str = "level_0",
        context_ghost: int = 3,
        x_range=None,
        y_range=None,
        z_range=None,
        blend_pred_seams: bool = False,
        blend_pred_seams_width: int = 2,
        train_channel_indices: Optional[list[int]] = None,
        use_unit_det_projection: bool = False,
        use_traceless_projection: bool = False,
        variable_set: str | None = None,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
) -> None:
    """Per-box constraint slices.

    Produces one lightweight PNG per box with central slices of log10|Ham| and
    log10||Mom|| (true vs pred).
    """
    if data.ndim != 5:
        raise ValueError(f"Expected data with shape (N,C,D,H,W), got {tuple(data.shape)}")

    device = _select_device(device)
    net = net.to(device=device, dtype=torch.double)
    net_was_training = net.training
    net.eval()

    os.makedirs(output_dir, exist_ok=True)

    neighbor_map = _ensure_neighbor_map(
        neighbor_map,
        data,
        hdf5_paths,
        level_name=level_name,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
    )

    y_pred_all, _ = _predict_all_boxes(
        net,
        data,
        downsample,
        device,
        batch_size=max(8, int(num_boxes)),
        train_channel_indices=train_channel_indices,
        use_unit_det_projection=bool(use_unit_det_projection),
        use_traceless_projection=bool(use_traceless_projection),
    )
    if bool(blend_pred_seams):
        _blend_prediction_seams_inplace(y_pred_all, neighbor_map, width=int(blend_pred_seams_width))

    indices = _make_box_indices(int(data.shape[0]), int(num_boxes), box_indices)
    for box_idx in indices:
        with torch.no_grad():
            halo_true = build_halo_patches_from_boxes(
                data,
                [int(box_idx)],
                neighbor_map,
                device=device,
                dtype=torch.double,
                ghost=3,
            )
            halo_pred = build_halo_patches_from_boxes(
                y_pred_all,
                [int(box_idx)],
                neighbor_map,
                device=device,
                dtype=torch.double,
                ghost=3,
            )
            ham_true, mom_true = _compute_constraint_fields(
                halo_true,
                oneoverdx,
                device,
                variable_set=variable_set,
                G_Newton=G_Newton,
                scalar_mass=scalar_mass,
            )
            ham_pred, mom_pred = _compute_constraint_fields(
                halo_pred,
                oneoverdx,
                device,
                variable_set=variable_set,
                G_Newton=G_Newton,
                scalar_mass=scalar_mass,
            )

        out_png = os.path.join(output_dir, f"{prefix}_box_{int(box_idx):03d}_constraints_slice.png")
        _save_constraint_slices(
            out_png,
            ham_true[0].detach().cpu().numpy(),
            ham_pred[0].detach().cpu().numpy(),
            mom_true[0].detach().cpu().numpy(),
            mom_pred[0].detach().cpu().numpy(),
            title=f"Box {int(box_idx)}",
        )

    if net_was_training:
        net.train()


def visualize_constraints_and_gradients_full_volume(
        net: torch.nn.Module,
        data: torch.Tensor,
        oneoverdx: float,
        downsample: int,
        positions,
        output_dir: str,
        device: Optional[torch.device] = None,
        prefix: str = "full",
        loss_fn: Optional[callable] = None,
        batch_size: int = 8,
        compute_gradients: bool = True,
        neighbor_map: dict[int, dict[str, int | None]] | None = None,
        hdf5_paths: str | list[str] | None = None,
        level_name: str = "level_0",
        context_ghost: int = 3,
        x_range=None,
        y_range=None,
        z_range=None,
        overlap_tile_smooth: bool = False,
        overlap_tile_smooth_width: int = 2,
        train_channel_indices: Optional[list[int]] = None,
        use_unit_det_projection: bool = False,
        use_traceless_projection: bool = False,
        variable_set: str | None = None,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
):
    """Lightweight full-volume constraint slices.

    This simplified version:
    - predicts all boxes;
    - assembles a full volume using ``positions``;
    - computes full-volume constraints for the assembled true/pred volumes;
    - saves central slices.
    """
    if data.ndim != 5:
        raise ValueError(f"Expected data with shape (N, C, D, H, W), got {tuple(data.shape)}")

    device = _select_device(device)
    net = net.to(device=device, dtype=torch.double)
    net_was_training = net.training
    net.eval()

    os.makedirs(output_dir, exist_ok=True)

    if isinstance(positions, torch.Tensor):
        positions_arr = positions.detach().cpu().numpy().astype(np.int64)
    else:
        positions_arr = np.asarray(positions, dtype=np.int64)
    if positions_arr.ndim != 2 or positions_arr.shape[1] != 6:
        raise ValueError(f"positions must have shape (N, 6), got {positions_arr.shape}")
    if positions_arr.shape[0] != int(data.shape[0]):
        raise ValueError("positions must have same first dimension as data")

    y_pred_all, _ = _predict_all_boxes(
        net,
        data,
        downsample,
        device,
        batch_size=max(int(batch_size), 1),
        train_channel_indices=train_channel_indices,
        use_unit_det_projection=bool(use_unit_det_projection),
        use_traceless_projection=bool(use_traceless_projection),
    )

    # Assemble full volumes (physical region only) in DHWC.
    # Positions are assumed to describe the physical block region.
    lo = positions_arr[:, 0:3]
    hi = positions_arr[:, 3:6]
    min_idx = lo.min(axis=0)
    max_idx = hi.max(axis=0)
    D_full = int(max_idx[0] - min_idx[0] + 1)
    H_full = int(max_idx[1] - min_idx[1] + 1)
    W_full = int(max_idx[2] - min_idx[2] + 1)

    vol_true = torch.zeros((D_full, H_full, W_full, int(data.shape[1])), dtype=torch.double)
    vol_pred = torch.zeros_like(vol_true)

    for bi in range(int(data.shape[0])):
        ilo, jlo, klo, ihi, jhi, khi = [int(v) for v in positions_arr[bi]]
        z0 = ilo - int(min_idx[0])
        y0 = jlo - int(min_idx[1])
        x0 = klo - int(min_idx[2])
        dz = ihi - ilo + 1
        dy = jhi - jlo + 1
        dx = khi - klo + 1
        block_true = data[bi].permute(1, 2, 3, 0).detach().cpu()  # (D,H,W,C)
        block_pred = y_pred_all[bi].permute(1, 2, 3, 0).detach().cpu()
        vol_true[z0: z0 + dz, y0: y0 + dy, x0: x0 + dx, :] = block_true
        vol_pred[z0: z0 + dz, y0: y0 + dy, x0: x0 + dx, :] = block_pred

    ham_true, mom_true = _compute_constraints_full_volume(
        vol_true,
        oneoverdx,
        device,
        variable_set=variable_set,
        G_Newton=G_Newton,
        scalar_mass=scalar_mass,
    )
    ham_pred, mom_pred = _compute_constraints_full_volume(
        vol_pred,
        oneoverdx,
        device,
        variable_set=variable_set,
        G_Newton=G_Newton,
        scalar_mass=scalar_mass,
    )

    out_png = os.path.join(output_dir, f"{prefix}_full_constraints_slice.png")
    _save_constraint_slices(
        out_png,
        ham_true.detach().cpu().numpy(),
        ham_pred.detach().cpu().numpy(),
        mom_true.detach().cpu().numpy(),
        mom_pred.detach().cpu().numpy(),
        title="Full volume",
    )

    if net_was_training:
        net.train()

    return None


def visualize_overlap_inference_from_hdf5(
        net: torch.nn.Module,
        h5_path: str,
        oneoverdx: float,
        output_dir: str,
        device: Optional[torch.device] = None,
        level_name: str = "level_0",
        patch: int = 16,
        stride_baseline: int = 16,
        prefix: str = "overlap",
        batch_size: int = 4,
        progress_every: int = 50,
        inference_mode: str = "sliding",
        x_range=None,
        y_range=None,
        z_range=None,
        train_channel_indices: Optional[list[int]] = None,
        use_unit_det_projection: bool = False,
        use_traceless_projection: bool = False,
        variable_set: str | None = None,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
) -> None:
    device = _select_device(device)
    net = net.to(device=device, dtype=torch.double)
    net_was_training = net.training
    net.eval()

    os.makedirs(output_dir, exist_ok=True)

    volume_np, dx_np, lo_np, hi_np, box_positions = load_level_volume(
        h5_path,
        level_name=level_name,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
    )
    # Keep all channels: for bosonstar this is typically 29, not 25.
    vol = torch.from_numpy(volume_np).permute(3, 0, 1, 2).contiguous().to(dtype=torch.double)

    # Build stencil-valid mask on the same global domain.
    _, _mask_domain_full, mask_valid_full = build_constraint_masks(
        box_positions,
        lo_np,
        hi_np,
        stencil_radius=2,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
    )

    ham_true, mom_true = _compute_constraints_full_volume(
        vol.permute(1, 2, 3, 0),
        oneoverdx,
        device,
        variable_set=variable_set,
        G_Newton=G_Newton,
        scalar_mass=scalar_mass,
    )
    ham_true_np = ham_true.detach().cpu().numpy()
    mom_true_np = mom_true.detach().cpu().numpy()

    # Crop mask to the constraint field shape (nx-4, ny-4, nz-4).
    mask_valid_core = mask_valid_full[2:-2, 2:-2, 2:-2].astype(bool)

    inference_mode = str(inference_mode).lower().strip()
    if inference_mode not in ("sliding", "whole", "auto"):
        raise ValueError("inference_mode must be one of: 'sliding', 'whole', 'auto'")

    W_ones = np.ones((int(patch), int(patch), int(patch)), dtype=np.float64)
    pred_base: torch.Tensor
    used_whole = False
    if inference_mode in ("whole", "auto"):
        try:
            pred_base = _predict_volume_whole(
                net,
                vol,
                device=device,
                train_channel_indices=train_channel_indices,
                use_unit_det_projection=bool(use_unit_det_projection),
                use_traceless_projection=bool(use_traceless_projection),
            )
            used_whole = True
        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" in msg and inference_mode == "auto" and device.type == "cuda":
                print("[whole_volume] CUDA OOM -> fallback to sliding-window baseline")
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                pred_base = _predict_volume_sliding_window(
                    net,
                    vol,
                    patch=patch,
                    stride=stride_baseline,
                    device=device,
                    weight=W_ones,
                    batch_size=int(batch_size),
                    progress_every=int(progress_every),
                    train_channel_indices=train_channel_indices,
                    use_unit_det_projection=bool(use_unit_det_projection),
                    use_traceless_projection=bool(use_traceless_projection),
                )
            else:
                raise
    else:
        pred_base = _predict_volume_sliding_window(
            net,
            vol,
            patch=patch,
            stride=stride_baseline,
            device=device,
            weight=W_ones,
            batch_size=int(batch_size),
            progress_every=int(progress_every),
            train_channel_indices=train_channel_indices,
            use_unit_det_projection=bool(use_unit_det_projection),
            use_traceless_projection=bool(use_traceless_projection),
        )
    ham_base, mom_base = _compute_constraints_full_volume(
        pred_base.permute(1, 2, 3, 0),
        oneoverdx,
        device,
        variable_set=variable_set,
        G_Newton=G_Newton,
        scalar_mass=scalar_mass,
    )
    ham_base_np = ham_base.detach().cpu().numpy()
    mom_base_np = mom_base.detach().cpu().numpy()

    qs = (0.5, 0.9, 0.99, 0.999)

    metrics_path = os.path.join(output_dir, f"{prefix}_seam_metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"h5_path={h5_path}\n")
        f.write(f"level_name={level_name}\n")
        f.write(f"patch={int(patch)} stride_baseline={int(stride_baseline)}\n")
        f.write(f"inference_mode={inference_mode} used_whole_baseline={bool(used_whole)}\n")
        f.write(f"volume_shape={tuple(vol.shape)}\n")
        f.write(f"dx={dx_np.tolist() if hasattr(dx_np,'tolist') else dx_np}\n")
        f.write(f"lo={lo_np.tolist() if hasattr(lo_np,'tolist') else lo_np} hi={hi_np.tolist() if hasattr(hi_np,'tolist') else hi_np}\n")

        _save_constraint_slices(
            os.path.join(output_dir, f"{prefix}_baseline_constraints_slice.png"),
            ham_true_np,
            ham_base_np,
            mom_true_np,
            mom_base_np,
            title=f"true vs baseline (S={int(stride_baseline)})",
        )
        _save_constraint_histograms(
            os.path.join(output_dir, f"{prefix}_baseline_constraints_hist.png"),
            ham_true_np,
            ham_base_np,
            mom_true_np,
            mom_base_np,
            title=f"true vs baseline (S={int(stride_baseline)})",
            mask=mask_valid_core,
        )

        block_p = int(patch)
        seam_ham_base_p = _seam_jump_stats(ham_base_np, block=block_p)
        seam_mom_base_p = _seam_jump_stats(mom_base_np, block=block_p)
        seam_ham_base_p_m = _seam_jump_stats(ham_base_np, block=block_p, mask=mask_valid_core)
        seam_mom_base_p_m = _seam_jump_stats(mom_base_np, block=block_p, mask=mask_valid_core)
        q_ham_base = _constraint_quantiles(ham_base_np, qs, mask=mask_valid_core)
        q_mom_base = _constraint_quantiles(mom_base_np, qs, mask=mask_valid_core)

        f.write("\n[BASELINE] (S=stride_baseline)\n")
        f.write(f"SEAM_JUMPS@P Ham: {seam_ham_base_p}\n")
        f.write(f"SEAM_JUMPS@P Mom: {seam_mom_base_p}\n")
        f.write(f"SEAM_JUMPS_MASKED@P Ham: {seam_ham_base_p_m}\n")
        f.write(f"SEAM_JUMPS_MASKED@P Mom: {seam_mom_base_p_m}\n")
        f.write(f"QUANTILES Ham: {q_ham_base}\n")
        f.write(f"QUANTILES Mom: {q_mom_base}\n")

    if net_was_training:
        net.train()

    return None


def visualize_constraint_distributions_for_boxes(
        net: torch.nn.Module,
        data: torch.Tensor,
        oneoverdx: float,
        downsample: int,
        output_dir: str,
        num_boxes: int = 10,
        device: Optional[torch.device] = None,
        prefix: str = "test",
        loss_fn: Optional[callable] = None,
        box_indices: Optional[list[int]] = None,
        neighbor_map: dict[int, dict[str, int | None]] | None = None,
        hdf5_paths: str | list[str] | None = None,
        level_name: str = "level_0",
        context_ghost: int = 3,
        x_range=None,
        y_range=None,
        z_range=None,
        blend_pred_seams: bool = False,
        blend_pred_seams_width: int = 2,
        train_channel_indices: Optional[list[int]] = None,
        use_unit_det_projection: bool = False,
        use_traceless_projection: bool = False,
        variable_set: str | None = None,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
) -> None:
    """Per-box pointwise constraint distributions.

    Saves two histograms per selected box:
      - log10(|Ham|)
      - log10(||Mom||)
    for true vs pred.
    """
    if data.ndim != 5:
        raise ValueError(f"Expected data with shape (N,C,D,H,W), got {tuple(data.shape)}")

    device = _select_device(device)
    net = net.to(device=device, dtype=torch.double)
    net_was_training = net.training
    net.eval()

    os.makedirs(output_dir, exist_ok=True)

    neighbor_map = _ensure_neighbor_map(
        neighbor_map,
        data,
        hdf5_paths,
        level_name=level_name,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
    )

    y_pred_all, _ = _predict_all_boxes(
        net,
        data,
        downsample,
        device,
        batch_size=max(8, int(num_boxes)),
        train_channel_indices=train_channel_indices,
        use_unit_det_projection=bool(use_unit_det_projection),
        use_traceless_projection=bool(use_traceless_projection),
    )
    if bool(blend_pred_seams):
        _blend_prediction_seams_inplace(y_pred_all, neighbor_map, width=int(blend_pred_seams_width))

    eps = 1e-30
    indices = _make_box_indices(int(data.shape[0]), int(num_boxes), box_indices)
    for box_idx in indices:
        with torch.no_grad():
            halo_true = build_halo_patches_from_boxes(
                data,
                [int(box_idx)],
                neighbor_map,
                device=device,
                dtype=torch.double,
                ghost=3,
            )
            halo_pred = build_halo_patches_from_boxes(
                y_pred_all,
                [int(box_idx)],
                neighbor_map,
                device=device,
                dtype=torch.double,
                ghost=3,
            )
            ham_true, mom_true = _compute_constraint_fields(
                halo_true,
                oneoverdx,
                device,
                variable_set=variable_set,
                G_Newton=G_Newton,
                scalar_mass=scalar_mass,
            )
            ham_pred, mom_pred = _compute_constraint_fields(
                halo_pred,
                oneoverdx,
                device,
                variable_set=variable_set,
                G_Newton=G_Newton,
                scalar_mass=scalar_mass,
            )

        ham_true_flat = np.log10(ham_true[0].detach().cpu().numpy().ravel() + eps)
        ham_pred_flat = np.log10(ham_pred[0].detach().cpu().numpy().ravel() + eps)
        mom_true_flat = np.log10(mom_true[0].detach().cpu().numpy().ravel() + eps)
        mom_pred_flat = np.log10(mom_pred[0].detach().cpu().numpy().ravel() + eps)

        # Ham histogram
        plt.figure(figsize=(6, 4))
        plt.hist(ham_true_flat, bins=60, alpha=0.35, label="true")
        plt.hist(ham_pred_flat, bins=60, alpha=0.35, label="pred")
        plt.xlabel("log10(|Ham|)")
        plt.ylabel("count")
        plt.legend()
        plt.tight_layout()
        ham_path = os.path.join(output_dir, f"{prefix}_box_{int(box_idx):03d}_Ham_dist.png")
        plt.savefig(ham_path, dpi=150)
        plt.close()

        # Mom histogram
        plt.figure(figsize=(6, 4))
        plt.hist(mom_true_flat, bins=60, alpha=0.35, label="true")
        plt.hist(mom_pred_flat, bins=60, alpha=0.35, label="pred")
        plt.xlabel("log10(||Mom||)")
        plt.ylabel("count")
        plt.legend()
        plt.tight_layout()
        mom_path = os.path.join(output_dir, f"{prefix}_box_{int(box_idx):03d}_Mom_dist.png")
        plt.savefig(mom_path, dpi=150)
        plt.close()

    if net_was_training:
        net.train()

    return None