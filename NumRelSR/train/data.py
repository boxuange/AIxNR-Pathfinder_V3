"""Data loading helpers for NumRelSR training/eval."""

from __future__ import annotations

import glob
from typing import Iterable, Sequence

import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader, random_split, Subset, Sampler

from NumRelSR.utils.hdf5_io import load_level_volume, build_constraint_masks
from NumRelSR.utils.utils import _resolve_hdf5_paths

__all__ = [
    "load_training_data",
    "load_training_data_with_masks",
    "split_dataset",
    "split_dataset_with_constraints",
    "split_dataset_with_constraints_and_masks",
    "build_neighbor_index_map",
    "build_neighbor_map_from_hdf5_paths",
    "build_hdf5_effective_keep_mask",
    "SpatialClusterBatchSampler",
]


def _parse_optional_int(v, *, name: str):
    """Parse values that might be int/None or stringified (YAML pitfalls).

    Accepts: int/np.integer, None, strings like "None"/"null", and integer-valued floats.
    """
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, float) and float(v).is_integer():
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        if s == "" or s.lower() in {"none", "null", "nil"}:
            return None
        return int(s)
    raise ValueError(f"{name} must be int or None, got {type(v).__name__}: {v!r}")



def _parse_optional_float(v, *, name: str):
    """Parse values that might be float/None or stringified (YAML pitfalls)."""
    if v is None:
        return None
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if s == "" or s.lower() in {"none", "null", "nil"}:
            return None
        return float(s)
    raise ValueError(f"{name} must be float or None, got {type(v).__name__}: {v!r}")



def _extract_hdf5_mask_config(config: dict | None) -> dict[str, object]:
    cfg = {} if config is None else dict(config)

    use_hdf5_percentile_mask = bool(cfg.get("use_hdf5_percentile_mask", False))
    hdf5_percentile_exclude_lowest_frac = float(
        cfg.get("hdf5_percentile_exclude_lowest_frac", 0.05)
    )
    hdf5_percentile_channel = int(cfg.get("hdf5_percentile_channel", 0))
    hdf5_percentile_use_abs = bool(cfg.get("hdf5_percentile_use_abs", False))

    use_hdf5_range_mask = bool(cfg.get("use_hdf5_range_mask", False))
    range_mask_min = _parse_optional_float(cfg.get("range_mask_min", None), name="range_mask_min")
    range_mask_max = _parse_optional_float(cfg.get("range_mask_max", None), name="range_mask_max")
    range_mask_channel = int(cfg.get("range_mask_channel", 0))

    hdf5_mask_combine_mode = str(cfg.get("hdf5_mask_combine_mode", "and")).strip().lower()

    if not (0.0 <= hdf5_percentile_exclude_lowest_frac < 1.0):
        raise ValueError(
            "hdf5_percentile_exclude_lowest_frac must be in [0, 1), got "
            f"{hdf5_percentile_exclude_lowest_frac}."
        )
    if (
            range_mask_min is not None
            and range_mask_max is not None
            and range_mask_min > range_mask_max
    ):
        raise ValueError(
            f"Invalid HDF5 range mask: min={range_mask_min} > max={range_mask_max}."
        )
    if hdf5_mask_combine_mode != "and":
        raise ValueError(
            f"Unsupported hdf5_mask_combine_mode={hdf5_mask_combine_mode!r}. Only 'and' is currently supported."
        )

    return {
        "use_hdf5_percentile_mask": use_hdf5_percentile_mask,
        "hdf5_percentile_exclude_lowest_frac": hdf5_percentile_exclude_lowest_frac,
        "hdf5_percentile_channel": hdf5_percentile_channel,
        "hdf5_percentile_use_abs": hdf5_percentile_use_abs,
        "use_hdf5_range_mask": use_hdf5_range_mask,
        "range_mask_min": range_mask_min,
        "range_mask_max": range_mask_max,
        "range_mask_channel": range_mask_channel,
        "hdf5_mask_combine_mode": hdf5_mask_combine_mode,
    }



def build_hdf5_effective_keep_mask(
        volume: np.ndarray,
        mask_valid_full: np.ndarray,
        config: dict | None,
) -> tuple[np.ndarray, dict[str, float | int | bool | None]]:
    """Build an HDF5-level keep mask shared by all boxes from one file.

    Semantics:
      1) percentile mask is computed on the full HDF5 valid region only;
      2) range mask is computed independently on the full HDF5 volume;
      3) the final keep mask is the logical AND of valid, percentile, and range masks.
    """
    if volume.ndim != 4:
        raise ValueError(f"Expected volume (X,Y,Z,C), got {volume.shape}")
    if mask_valid_full.ndim != 3:
        raise ValueError(f"Expected mask_valid_full (X,Y,Z), got {mask_valid_full.shape}")
    if tuple(volume.shape[:3]) != tuple(mask_valid_full.shape):
        raise ValueError(
            f"volume spatial shape {volume.shape[:3]} does not match mask_valid_full {mask_valid_full.shape}"
        )

    settings = _extract_hdf5_mask_config(config)
    mask_valid_full = mask_valid_full.astype(bool, copy=False)

    keep_full = mask_valid_full.copy()
    info: dict[str, float | int | bool | None] = {
        "use_hdf5_percentile_mask": bool(settings["use_hdf5_percentile_mask"]),
        "use_hdf5_range_mask": bool(settings["use_hdf5_range_mask"]),
        "hdf5_percentile_channel": int(settings["hdf5_percentile_channel"]),
        "range_mask_channel": int(settings["range_mask_channel"]),
        "hdf5_percentile_exclude_lowest_frac": float(settings["hdf5_percentile_exclude_lowest_frac"]),
        "hdf5_percentile_threshold": None,
        "range_mask_min": settings["range_mask_min"],
        "range_mask_max": settings["range_mask_max"],
        "valid_count": int(mask_valid_full.sum()),
        "kept_count": int(mask_valid_full.sum()),
        "masked_count": 0,
        "kept_fraction_of_valid": 1.0,
    }

    nx, ny, nz, ncomp = volume.shape

    if settings["use_hdf5_percentile_mask"]:
        ch = int(settings["hdf5_percentile_channel"])
        if not (0 <= ch < ncomp):
            raise ValueError(
                f"hdf5_percentile_channel={ch} is out of range for volume with {ncomp} channels."
            )

        frac = float(settings["hdf5_percentile_exclude_lowest_frac"])
        use_abs = bool(settings["hdf5_percentile_use_abs"])
        percentile_keep = mask_valid_full.copy()

        valid_flat_idx = np.flatnonzero(mask_valid_full.reshape(-1))
        n_valid = int(valid_flat_idx.size)
        n_drop = int(np.ceil(frac * n_valid))

        if n_drop > 0 and n_valid > 0:
            selected = volume[..., ch]
            if use_abs:
                selected = np.abs(selected)
            selected_flat = selected.reshape(-1)
            valid_values = selected_flat[valid_flat_idx]
            kth = min(n_drop - 1, n_valid - 1)
            part = np.argpartition(valid_values, kth)[:n_drop]
            drop_flat_idx = valid_flat_idx[part]
            percentile_keep_flat = percentile_keep.reshape(-1)
            percentile_keep_flat[drop_flat_idx] = False
            percentile_keep = percentile_keep_flat.reshape(mask_valid_full.shape)
            info["hdf5_percentile_threshold"] = float(np.max(valid_values[part]))

        keep_full &= percentile_keep

    if settings["use_hdf5_range_mask"]:
        ch = int(settings["range_mask_channel"])
        if not (0 <= ch < ncomp):
            raise ValueError(
                f"range_mask_channel={ch} is out of range for volume with {ncomp} channels."
            )

        selected = volume[..., ch]
        range_keep = np.ones(mask_valid_full.shape, dtype=bool)
        range_mask_min = settings["range_mask_min"]
        range_mask_max = settings["range_mask_max"]
        if range_mask_min is not None:
            range_keep &= (selected >= float(range_mask_min))
        if range_mask_max is not None:
            range_keep &= (selected <= float(range_mask_max))
        keep_full &= range_keep

    kept_count = int(keep_full.sum())
    valid_count = int(mask_valid_full.sum())
    if valid_count > 0 and kept_count == 0 and (
            settings["use_hdf5_percentile_mask"] or settings["use_hdf5_range_mask"]
    ):
        raise ValueError(
            "HDF5-level masks removed all valid points. Please relax the percentile/range mask settings."
        )

    info["kept_count"] = kept_count
    info["masked_count"] = int(valid_count - kept_count)
    info["kept_fraction_of_valid"] = (float(kept_count) / float(valid_count)) if valid_count > 0 else float("nan")

    return keep_full.astype(bool, copy=False), info


def _extract_patch_with_halo(
        volume: np.ndarray,
        box_bounds: Sequence[int],
        ghost: int = 3,
) -> np.ndarray:
    """Extract a single cubic patch with neighbor halos from the full volume.

    The returned patch has shape (C, D, H, W) with D=H=W=box_size+2*ghost.
    Halo cells outside the global domain are filled by replicating the nearest
    in-domain plane (simple extrapolation).
    """
    nx, ny, nz, nvar = volume.shape
    ilo, jlo, klo, ihi, jhi, khi = map(int, box_bounds)
    nx_box = ihi - ilo + 1
    ny_box = jhi - jlo + 1
    nz_box = khi - klo + 1

    if nx_box != ny_box or ny_box != nz_box:
        raise ValueError(
            f"Non-cubic box sizes detected: ({nx_box}, {ny_box}, {nz_box})."
        )

    patch_size = nx_box + 2 * ghost
    patch = np.zeros((nvar, patch_size, patch_size, patch_size), dtype=volume.dtype)

    gi_lo = ilo - ghost
    gi_hi = ihi + ghost
    gj_lo = jlo - ghost
    gj_hi = jhi + ghost
    gk_lo = klo - ghost
    gk_hi = khi + ghost

    gi0 = max(gi_lo, 0)
    gi1 = min(gi_hi, nx - 1)
    gj0 = max(gj_lo, 0)
    gj1 = min(gj_hi, ny - 1)
    gk0 = max(gk_lo, 0)
    gk1 = min(gk_hi, nz - 1)

    if gi0 <= gi1 and gj0 <= gj1 and gk0 <= gk1:
        pi0 = gi0 - gi_lo
        pj0 = gj0 - gj_lo
        pk0 = gk0 - gk_lo

        sub = volume[gi0 : gi1 + 1, gj0 : gj1 + 1, gk0 : gk1 + 1, :]
        sub_ch = np.transpose(sub, (3, 0, 1, 2))
        di, dj, dk = sub_ch.shape[1:4]
        patch[:, pi0 : pi0 + di, pj0 : pj0 + dj, pk0 : pk0 + dk] = sub_ch

        # Replicate nearest in-domain values when halo falls outside bounds.
        if gi_lo < 0 and pi0 > 0:
            patch[:, 0:pi0, :, :] = patch[:, pi0 : pi0 + 1, :, :]
        if gi_hi > nx - 1 and pi0 + di < patch_size:
            patch[:, pi0 + di : patch_size, :, :] = patch[:, pi0 + di - 1 : pi0 + di, :, :]

        if gj_lo < 0 and pj0 > 0:
            patch[:, :, 0:pj0, :] = patch[:, :, pj0 : pj0 + 1, :]
        if gj_hi > ny - 1 and pj0 + dj < patch_size:
            patch[:, :, pj0 + dj : patch_size, :] = patch[:, :, pj0 + dj - 1 : pj0 + dj, :]

        if gk_lo < 0 and pk0 > 0:
            patch[:, :, :, 0:pk0] = patch[:, :, :, pk0 : pk0 + 1]
        if gk_hi > nz - 1 and pk0 + dk < patch_size:
            patch[:, :, :, pk0 + dk : patch_size] = patch[:, :, :, pk0 + dk - 1 : pk0 + dk]

    return patch


def build_neighbor_index_map(positions: np.ndarray) -> dict[int, dict[str, int | None]]:
    """Build the complete 26-neighbor lookup table from per-box positions.

    The six face-neighbor keys keep their original names
    (xp/xm/yp/ym/zp/zm) for backwards compatibility.

    Edge and corner neighbors use concatenated direction names, for example
    ``xpyp``, ``xmzp``, and ``xpymzp``. Missing neighbors are stored as None.

    The routine assumes the same Cartesian box layout as the previous
    six-neighbor implementation.
    """
    if positions.ndim != 2 or positions.shape[1] != 6:
        raise ValueError(f"positions must have shape (N, 6), got {positions.shape}")

    def _direction_key(dx: int, dy: int, dz: int) -> str:
        parts: list[str] = []
        if dx < 0:
            parts.append("xm")
        elif dx > 0:
            parts.append("xp")
        if dy < 0:
            parts.append("ym")
        elif dy > 0:
            parts.append("yp")
        if dz < 0:
            parts.append("zm")
        elif dz > 0:
            parts.append("zp")
        if not parts:
            raise ValueError("The zero displacement is not a neighbor direction.")
        return "".join(parts)

    # Map each physical box lower corner to its local box index.
    pos_map: dict[tuple[int, int, int], int] = {}
    for idx, (ilo, jlo, klo, _ihi, _jhi, _khi) in enumerate(positions):
        pos_map[(int(ilo), int(jlo), int(klo))] = int(idx)

    neigh_map: dict[int, dict[str, int | None]] = {}
    for idx, (ilo, jlo, klo, ihi, jhi, khi) in enumerate(positions):
        ilo = int(ilo)
        jlo = int(jlo)
        klo = int(klo)
        ihi = int(ihi)
        jhi = int(jhi)
        khi = int(khi)

        nx = ihi - ilo + 1
        ny = jhi - jlo + 1
        nz = khi - klo + 1

        neigh: dict[str, int | None] = {}
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue

                    key = _direction_key(dx, dy, dz)
                    target_lower_corner = (
                        ilo + dx * nx,
                        jlo + dy * ny,
                        klo + dz * nz,
                    )
                    neigh[key] = pos_map.get(target_lower_corner)

        neigh_map[int(idx)] = neigh

    return neigh_map


def build_neighbor_map_from_hdf5_paths(
        filenamesX: str | Sequence[str],
        level_name: str = "level_0",
        x_range=None,
        y_range=None,
        z_range=None,
        expected_boxes: int | None = None,
        variable_set: str | None = None,
) -> dict[int, dict[str, int | None]] | None:
    """Build neighbor map from GRChombo HDF5 metadata.

    Returns None if no files match. Raises if expected_boxes is provided and
    does not match the number of positions.
    """
    paths = _resolve_hdf5_paths(filenamesX)
    if not paths:
        return None

    neighbor_map: dict[int, dict[str, int | None]] = {}
    total_boxes = 0
    for h5_path in paths:
        _, _, _, _, box_positions = load_level_volume(
            h5_path,
            level_name=level_name,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            variable_set=variable_set,
        )
        if box_positions.size == 0:
            continue

        local_map = build_neighbor_index_map(box_positions)
        for idx, neigh in local_map.items():
            global_idx = total_boxes + int(idx)
            neighbor_map[global_idx] = {
                k: (None if v is None else total_boxes + int(v))
                for k, v in neigh.items()
            }

        total_boxes += int(box_positions.shape[0])

    if total_boxes == 0:
        return None
    if expected_boxes is not None and total_boxes != expected_boxes:
        raise ValueError(
            "HDF5 positions count does not match expected boxes. "
            f"positions={total_boxes} expected={expected_boxes}"
        )
    return neighbor_map


def load_training_data(
        filenamesX,
        num_varsX=None,
        sample_size: int | None = None,
        ghost: int = 3,
        return_indices: bool = False,
        level_name: str = "level_0",
        x_range=None,
        y_range=None,
        z_range=None,
        variable_set: str | None = None,
):
    """Load physical boxes from GRChombo HDF5 into a single in-memory tensor.

    NOTE (engineering): this function loads *all* boxes into RAM. It is kept for
    backwards compatibility. For large runs / DDP, prefer a Dataset-based loader.

    Improvements vs the previous implementation:
      - avoids keeping a Python list of per-box arrays;
      - avoids np.stack (which duplicates memory);
      - uses torch.from_numpy (no extra copy) when possible.
    """
    paths = _resolve_hdf5_paths(filenamesX)
    if not paths:
        raise FileNotFoundError(f"No HDF5 files matched {filenamesX!r}")

    # YAML pitfall: user may write sample_size: None but it becomes "None" (str).
    sample_size = _parse_optional_int(sample_size, name="sample_size")
    if sample_size is not None and sample_size < len(paths):
        paths = paths[:sample_size]

    # ----- pass 1: count boxes + infer box size / channel count -----
    total_boxes = 0
    box_size = None
    num_channels = None
    for h5_path in paths:
        volume, dx, lo, hi, box_positions = load_level_volume(
            h5_path,
            level_name=level_name,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            variable_set=variable_set,
        )
        if num_channels is None:
            num_channels = int(volume.shape[-1])
        del volume

        if box_positions is None or len(box_positions) == 0:
            continue
        ilo0, jlo0, klo0, ihi0, jhi0, khi0 = map(int, box_positions[0])
        nx_box = int(ihi0 - ilo0 + 1)
        ny_box = int(jhi0 - jlo0 + 1)
        nz_box = int(khi0 - klo0 + 1)
        if nx_box != ny_box or ny_box != nz_box:
            raise ValueError(
                f"Non-cubic box sizes detected in {h5_path}: ({nx_box},{ny_box},{nz_box})."
            )
        if box_size is None:
            box_size = nx_box
        elif box_size != nx_box:
            raise ValueError(
                f"Inconsistent box sizes: previous={box_size} current={nx_box} in {h5_path}."
            )
        total_boxes += int(box_positions.shape[0])

    if total_boxes == 0 or box_size is None or num_channels is None:
        raise RuntimeError("No boxes were extracted from the provided HDF5 files.")

    # ----- preallocate contiguous arrays (float64) -----
    patches_arr = np.empty((total_boxes, num_channels, box_size, box_size, box_size), dtype=np.float64)
    idx = np.arange(total_boxes, dtype=np.int64)

    # ----- pass 2: fill arrays -----
    cursor = 0
    for h5_path in tqdm(paths, desc="Loading HDF5 volumes"):
        print(f"[INFO] Loading HDF5: {h5_path}")
        volume, dx, lo, hi, box_positions = load_level_volume(
            h5_path,
            level_name=level_name,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            variable_set=variable_set,
        )
        if box_positions is None or len(box_positions) == 0:
            del volume
            continue

        for b in box_positions:
            ilo, jlo, klo, ihi, jhi, khi = map(int, b)
            patch = volume[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1, :]  # (D,H,W,C)
            patches_arr[cursor] = np.transpose(patch, (3, 0, 1, 2))          # (C,D,H,W)
            cursor += 1

        del volume

    if cursor != total_boxes:
        # Defensive: if some files had empty positions unexpectedly.
        patches_arr = patches_arr[:cursor]
        idx = idx[:cursor]
        total_boxes = cursor

    print(f"[INFO] Total boxes loaded: {total_boxes}")

    # Use from_numpy to avoid an extra copy (patches_arr is contiguous float64)
    dataX = torch.from_numpy(patches_arr)

    if return_indices:
        return dataX, idx
    return dataX


def load_training_data_with_masks(
        filenamesX,
        num_varsX=None,
        sample_size: int | None = None,
        ghost: int = 3,
        return_indices: bool = False,
        return_box_to_h5: bool = False,
        level_name: str = "level_0",
        x_range=None,
        y_range=None,
        z_range=None,
        variable_set: str | None = None,
        config: dict | None = None,
):
    """Load physical boxes together with constraint masks into memory.

    NOTE (engineering): This function loads *all* boxes/masks into RAM. It is kept
    for compatibility. For large datasets / DDP, prefer a Dataset + DistributedSampler.

    Improvements vs the previous implementation:
      - avoids huge Python lists + np.stack (which duplicates memory);
      - preallocates arrays once, then fills them in a single pass;
      - uses torch.from_numpy to avoid additional copies when possible.
    """
    paths = _resolve_hdf5_paths(filenamesX)
    if not paths:
        raise FileNotFoundError(f"No HDF5 files matched {filenamesX!r}")

    sample_size = _parse_optional_int(sample_size, name="sample_size")
    if sample_size is not None and sample_size < len(paths):
        paths = paths[:sample_size]

    # ----- pass 1: count boxes + infer box size / channel count -----
    total_boxes = 0
    box_size = None
    num_channels = None
    boxes_per_file: list[int] = []
    for h5_path in paths:
        volume, dx, lo, hi, box_positions = load_level_volume(
            h5_path,
            level_name=level_name,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            variable_set=variable_set,
        )
        if num_channels is None:
            num_channels = int(volume.shape[-1])
        del volume

        if box_positions is None or len(box_positions) == 0:
            boxes_per_file.append(0)
            continue

        ilo0, jlo0, klo0, ihi0, jhi0, khi0 = map(int, box_positions[0])
        nx_box = int(ihi0 - ilo0 + 1)
        ny_box = int(jhi0 - jlo0 + 1)
        nz_box = int(khi0 - klo0 + 1)
        if nx_box != ny_box or ny_box != nz_box:
            raise ValueError(
                f"Non-cubic box sizes detected in {h5_path}: ({nx_box},{ny_box},{nz_box})."
            )
        if box_size is None:
            box_size = nx_box
        elif box_size != nx_box:
            raise ValueError(
                f"Inconsistent box sizes: previous={box_size} current={nx_box} in {h5_path}."
            )

        nloc = int(box_positions.shape[0])
        boxes_per_file.append(nloc)
        total_boxes += nloc

    if total_boxes == 0 or box_size is None or num_channels is None:
        raise RuntimeError("No boxes were extracted from the provided HDF5 files.")

    # ----- preallocate contiguous arrays -----
    boxes_all = np.empty((total_boxes, num_channels, box_size, box_size, box_size), dtype=np.float64)
    valid_all = np.empty((total_boxes, box_size, box_size, box_size), dtype=np.bool_)
    dom_arr = np.empty((total_boxes, box_size, box_size, box_size), dtype=np.bool_)
    idx = np.arange(total_boxes, dtype=np.int64)
    box_to_h5 = np.empty((total_boxes,), dtype=np.int64) if return_box_to_h5 else None

    # ----- pass 2: fill arrays -----
    cursor = 0
    for h5_i, h5_path in enumerate(paths):
        volume, dx, lo, hi, box_positions = load_level_volume(
            h5_path,
            level_name=level_name,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            variable_set=variable_set,
        )
        if box_positions is None or len(box_positions) == 0:
            del volume
            continue

        _, mask_domain_full, mask_valid_full = build_constraint_masks(
            box_positions,
            lo,
            hi,
            stencil_radius=2,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
        )
        effective_keep_full, mask_info = build_hdf5_effective_keep_mask(
            volume,
            mask_valid_full,
            config,
        )
        if bool(mask_info.get("use_hdf5_percentile_mask", False)) or bool(mask_info.get("use_hdf5_range_mask", False)):
            print(
                "[INFO] HDF5-level mask "
                f"file={h5_path} kept={mask_info['kept_count']}/{mask_info['valid_count']} "
                f"({mask_info['kept_fraction_of_valid']:.6f}) "
                f"percentile_threshold={mask_info['hdf5_percentile_threshold']} "
                f"range=[{mask_info['range_mask_min']}, {mask_info['range_mask_max']}]"
            )

        for b in box_positions:
            ilo, jlo, klo, ihi, jhi, khi = map(int, b)
            patch = volume[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1, :]
            boxes_all[cursor] = np.transpose(patch, (3, 0, 1, 2))

            valid_all[cursor] = effective_keep_full[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1]
            dom_arr[cursor] = mask_domain_full[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1]

            if box_to_h5 is not None:
                box_to_h5[cursor] = int(h5_i)

            cursor += 1

        del volume

    if cursor != total_boxes:
        boxes_all = boxes_all[:cursor]
        valid_all = valid_all[:cursor]
        dom_arr = dom_arr[:cursor]
        idx = idx[:cursor]
        if box_to_h5 is not None:
            box_to_h5 = box_to_h5[:cursor]
        total_boxes = cursor

    print(f"[INFO] Total boxes loaded (with masks): {total_boxes}")

    # Use from_numpy to avoid extra copy
    dataX = torch.from_numpy(boxes_all)                  # float64
    mask_valid = torch.from_numpy(valid_all).to(torch.bool)
    mask_domain = torch.from_numpy(dom_arr).to(torch.bool)
    box_to_h5_t = torch.from_numpy(box_to_h5).to(torch.long) if box_to_h5 is not None else None

    if return_indices and return_box_to_h5:
        return dataX, mask_valid, mask_domain, idx, box_to_h5_t
    if return_indices:
        return dataX, mask_valid, mask_domain, idx
    if return_box_to_h5:
        return dataX, mask_valid, mask_domain, box_to_h5_t
    return dataX, mask_valid, mask_domain


def split_dataset(
        dataX,
        train_ratio,
        batch_size,
        val_batch_size: int | None = None,
        seed=3,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool | None = None,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
):
    num_samples = len(dataX)
    num_train = int(train_ratio * num_samples)
    num_test = num_samples - num_train
    dataset = TensorDataset(dataX)
    train_dataset, test_dataset = random_split(
        dataset, [num_train, num_test], generator=torch.Generator().manual_seed(seed)
    )
    train_sampler = None
    test_sampler = None
    if distributed and world_size > 1:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        drop_last_val = num_test >= world_size
        test_sampler = torch.utils.data.distributed.DistributedSampler(
            test_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=drop_last_val,
        )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(
            False if num_workers == 0
            else bool(persistent_workers) if persistent_workers is not None else False
        ),
    )
    effective_val_batch = batch_size if val_batch_size is None else val_batch_size
    val_loader = DataLoader(
        dataset=test_dataset,
        batch_size=effective_val_batch,
        shuffle=False,
        sampler=test_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(
            False if num_workers == 0
            else bool(persistent_workers) if persistent_workers is not None else False
        ),
    )
    return train_loader, val_loader


def split_dataset_with_constraints(
        dataX,
        ham_true,
        mom_true,
        train_ratio,
        batch_size,
        seed=3,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool | None = None,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
):
    """Split data and cached true constraints into train/test loaders.

    Args:
        dataX: Tensor of shape (N, C, D, H, W).
        ham_true: Tensor of shape (N, D_cut, H_cut, W_cut).
        mom_true: Tensor of shape (N, D_cut, H_cut, W_cut, 3).
        train_ratio: Fraction of samples to use for training.
        batch_size: Batch size for both train and test loaders.
        seed: Random seed used for the train/test split.

    Returns:
        train_loader, val_loader yielding (y, ham_true, mom_true) tuples.
    """
    num_samples = len(dataX)
    assert ham_true.shape[0] == num_samples and mom_true.shape[0] == num_samples, (
        "Cached constraints must match dataX size."
    )

    num_train = int(train_ratio * num_samples)
    num_test = num_samples - num_train

    dataset = TensorDataset(dataX, ham_true, mom_true)
    train_dataset, test_dataset = random_split(
        dataset,
        [num_train, num_test],
        generator=torch.Generator().manual_seed(seed),
    )
    train_sampler = None
    test_sampler = None
    if distributed and world_size > 1:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        drop_last_val = num_test >= world_size
        test_sampler = torch.utils.data.distributed.DistributedSampler(
            test_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=drop_last_val,
        )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(
            False if num_workers == 0
            else bool(persistent_workers) if persistent_workers is not None else False
        ),
    )
    val_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=test_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(
            False if num_workers == 0
            else bool(persistent_workers) if persistent_workers is not None else False
        ),
    )
    return train_loader, val_loader




def _dataset_global_indices(dataset) -> list[int]:
    """Return the global box id stored in the first tensor of an index dataset.

    ``split_dataset_with_constraints_and_masks(..., include_data=False)`` stores
    the global HDF5 box id as tensor 0.  This helper also handles ``Subset``.
    """
    if isinstance(dataset, Subset):
        base = _dataset_global_indices(dataset.dataset)
        return [int(base[int(i)]) for i in dataset.indices]
    if isinstance(dataset, TensorDataset):
        if len(dataset.tensors) == 0:
            raise ValueError("TensorDataset has no tensors")
        first = dataset.tensors[0]
        if first.dim() != 1:
            raise ValueError(
                "SpatialClusterBatchSampler requires include_data=False so the "
                "first dataset tensor is the 1D global box-index tensor."
            )
        return [int(v) for v in first.detach().cpu().tolist()]
    # Conservative fallback; this is slower but only runs once at construction.
    out = []
    for i in range(len(dataset)):
        item = dataset[i]
        first = item[0] if isinstance(item, (tuple, list)) else item
        if not torch.is_tensor(first) or first.numel() != 1:
            raise ValueError(
                "Could not recover global indices for spatial batching."
            )
        out.append(int(first.item()))
    return out


class SpatialClusterBatchSampler(Sampler[list[int]]):
    """Batch nearby GRChombo boxes together to maximise neighbour reuse.

    The sampler operates on *dataset-local* indices but clusters according to
    the global box ids stored in the dataset and the already-constructed
    26-neighbour map.  A small breadth-first expansion grows each batch from a
    random seed.  This does not change the set of training examples; it only
    changes their order/grouping.

    For DDP, all ranks deterministically build the same list of batches and
    then take every ``world_size``-th batch.  The batch list is padded by
    repeating initial batches when necessary so every rank executes the same
    number of backward passes (required by DDP).
    """

    def __init__(
            self,
            dataset,
            neighbor_map: dict[int, dict[str, int | None]],
            batch_size: int,
            *,
            seed: int = 3,
            shuffle: bool = True,
            distributed: bool = False,
            rank: int = 0,
            world_size: int = 1,
            drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.neighbor_map = neighbor_map
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.distributed = bool(distributed and world_size > 1)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.drop_last = bool(drop_last)
        self.epoch = 0

        self.global_ids = _dataset_global_indices(dataset)
        self.global_to_local = {g: i for i, g in enumerate(self.global_ids)}
        if len(self.global_to_local) != len(self.global_ids):
            raise ValueError("Spatial batching requires unique global box ids in the dataset.")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _make_batches(self) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        remaining = set(self.global_ids)
        batches: list[list[int]] = []

        seed_order = list(self.global_ids)
        if self.shuffle:
            rng.shuffle(seed_order)
        seed_cursor = 0

        while remaining:
            while seed_cursor < len(seed_order) and seed_order[seed_cursor] not in remaining:
                seed_cursor += 1
            if seed_cursor < len(seed_order):
                seed_g = int(seed_order[seed_cursor])
                seed_cursor += 1
            else:
                seed_g = int(next(iter(remaining)))

            batch_g: list[int] = []
            queue: list[int] = [seed_g]
            queued = {seed_g}

            while queue and len(batch_g) < self.batch_size:
                g = int(queue.pop(0))
                if g not in remaining:
                    continue
                remaining.remove(g)
                batch_g.append(g)

                neighs = [
                    int(v) for v in self.neighbor_map.get(g, {}).values()
                    if v is not None and int(v) in remaining and int(v) not in queued
                ]
                if self.shuffle and len(neighs) > 1:
                    rng.shuffle(neighs)
                queue.extend(neighs)
                queued.update(neighs)

            # If the connected frontier was exhausted before the batch filled,
            # seed another nearby-independent component. This mainly matters for
            # cropped domains or multiple HDF5 realisations.
            while len(batch_g) < self.batch_size and remaining:
                candidates = sorted(remaining)
                g = int(candidates[int(rng.integers(0, len(candidates)))]) if self.shuffle else int(candidates[0])
                remaining.remove(g)
                batch_g.append(g)

            if len(batch_g) == self.batch_size or (batch_g and not self.drop_last):
                batches.append([self.global_to_local[g] for g in batch_g])

        if self.shuffle and len(batches) > 1:
            rng.shuffle(batches)

        if self.distributed:
            if not batches:
                return []
            rem = len(batches) % self.world_size
            if rem:
                need = self.world_size - rem
                # Same convention as DistributedSampler: pad deterministically
                # so every rank performs the same number of optimiser steps.
                batches.extend([list(batches[i % len(batches)]) for i in range(need)])
            batches = batches[self.rank::self.world_size]

        return batches

    def __iter__(self):
        yield from self._make_batches()

    def __len__(self) -> int:
        n = len(self.global_ids)
        if self.drop_last:
            nb = n // self.batch_size
        else:
            nb = (n + self.batch_size - 1) // self.batch_size
        if self.distributed:
            nb = (nb + self.world_size - 1) // self.world_size
        return nb

def split_dataset_with_constraints_and_masks(
        dataX,
        ham_true,
        mom_true,
        mask_valid,
        train_ratio,
        batch_size,
        seed=3,
        indices: torch.Tensor | None = None,
        ham_true_log: torch.Tensor | None = None,
        mom_true_log: torch.Tensor | None = None,
        group_ids: torch.Tensor | np.ndarray | Sequence[int] | None = None,
        include_data: bool = True,
        val_batch_size: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool | None = None,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        neighbor_map: dict[int, dict[str, int | None]] | None = None,
        spatial_batching: bool = False,
        spatial_batch_seed: int | None = None,
):
    """Split data, cached constraints, and masks into train/test loaders.

    When ``spatial_batching`` is enabled, nearby boxes are grouped in the
    same training batch so their 26-neighbour prediction sets overlap as much
    as possible. This changes only batch ordering/grouping, not the dataset.
    """
    num_samples = len(dataX)
    assert ham_true.shape[0] == num_samples and mom_true.shape[0] == num_samples, (
        "Cached constraints must match dataX size."
    )
    assert mask_valid.shape[0] == num_samples, "mask_valid must match dataX size."

    num_train = int(train_ratio * num_samples)
    num_test = num_samples - num_train

    if indices is None:
        indices = torch.arange(num_samples, dtype=torch.long)
    if (ham_true_log is None) != (mom_true_log is None):
        raise ValueError("ham_true_log and mom_true_log must be provided together.")
    if ham_true_log is not None:
        assert ham_true_log.shape[0] == num_samples, "ham_true_log must match dataX size."
        assert mom_true_log.shape[0] == num_samples, "mom_true_log must match dataX size."
        if include_data:
            dataset = TensorDataset(dataX, ham_true, mom_true, mask_valid, indices, ham_true_log, mom_true_log)
        else:
            dataset = TensorDataset(indices, ham_true, mom_true, mask_valid, ham_true_log, mom_true_log)
    else:
        if include_data:
            dataset = TensorDataset(dataX, ham_true, mom_true, mask_valid, indices)
        else:
            dataset = TensorDataset(indices, ham_true, mom_true, mask_valid)

    if group_ids is None:
        train_dataset, test_dataset = random_split(
            dataset,
            [num_train, num_test],
            generator=torch.Generator().manual_seed(seed),
        )
    else:
        if isinstance(group_ids, torch.Tensor):
            group_arr = group_ids.detach().cpu().numpy()
        else:
            group_arr = np.asarray(group_ids)
        if group_arr.shape[0] != num_samples:
            raise ValueError(
                f"group_ids must have length {num_samples}, got {group_arr.shape[0]}"
            )

        uniq = np.unique(group_arr)
        if uniq.size < 2:
            print(
                f"[WARN] Only {uniq.size} group(s) available; skip train/val split and reuse full dataset."
            )
            train_dataset = dataset
            test_dataset = dataset
        else:
            rng = np.random.default_rng(int(seed))
            perm = rng.permutation(uniq)
            num_train_groups = int(train_ratio * perm.size)
            num_train_groups = max(1, min(int(num_train_groups), int(perm.size - 1)))
            train_groups = set(int(g) for g in perm[:num_train_groups])
            train_idx = np.nonzero(np.isin(group_arr, list(train_groups)))[0].astype(int)
            test_idx = np.nonzero(~np.isin(group_arr, list(train_groups)))[0].astype(int)

            if train_idx.size == 0 or test_idx.size == 0:
                print(
                    "[WARN] Group split resulted in empty train/val; skip split and reuse full dataset."
                )
                train_dataset = dataset
                test_dataset = dataset
            else:
                train_dataset = Subset(dataset, train_idx.tolist())
                test_dataset = Subset(dataset, test_idx.tolist())

    train_sampler = None
    test_sampler = None
    train_batch_sampler = None

    if spatial_batching:
        if include_data:
            raise ValueError(
                "spatial_batching requires include_data=False so batches carry global box ids."
            )
        if neighbor_map is None:
            raise ValueError("spatial_batching=True requires neighbor_map.")
        train_batch_sampler = SpatialClusterBatchSampler(
            train_dataset,
            neighbor_map=neighbor_map,
            batch_size=int(batch_size),
            seed=int(seed if spatial_batch_seed is None else spatial_batch_seed),
            shuffle=True,
            distributed=distributed,
            rank=rank,
            world_size=world_size,
            drop_last=False,
        )
    elif distributed and world_size > 1:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )

    if distributed and world_size > 1:
        drop_last_val = len(test_dataset) >= world_size
        test_sampler = torch.utils.data.distributed.DistributedSampler(
            test_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=drop_last_val,
        )

    common_loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(
            False if num_workers == 0
            else bool(persistent_workers) if persistent_workers is not None else False
        ),
    )

    if train_batch_sampler is not None:
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_sampler=train_batch_sampler,
            **common_loader_kwargs,
        )
    else:
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            **common_loader_kwargs,
        )

    effective_val_batch = batch_size if val_batch_size is None else val_batch_size
    val_loader = DataLoader(
        dataset=test_dataset,
        batch_size=effective_val_batch,
        shuffle=False,
        sampler=test_sampler,
        **common_loader_kwargs,
    )
    return train_loader, val_loader
