"""HDF5 readers and masks for GRChombo checkpoints.

This module provides NumPy-based helpers to read GRChombo checkpoint HDF5
files directly, reconstructing the full level volume in (x, y, z, comp)
order without ghost cells, and to build stencil-valid masks for
Hamiltonian/Momentum constraints.

The component ordering along the last axis is exactly the native ordering
of the HDF5 "data:datatype=0" dataset, which is the same ordering used
when exporting .dat files and in ``gr_core.GeneralRelativity_IC.Utils``.
You should continue to use the same indices / ``keys_all`` there when
selecting variables.
"""

from __future__ import annotations

import h5py
import numpy as np


# ==========================================================
# Variable registries
# ==========================================================

# Primary GR variables used throughout the NumRelSR pipeline. The ordering
# matches ``gr_core.GeneralRelativity_IC.Utils.keys`` and the first 25
# components in the GRChombo HDF5 "data:datatype=0" dataset.
VAR_NAMES_25: list[str] = [
    "chi",
    "h11",
    "h12",
    "h13",
    "h22",
    "h23",
    "h33",
    "K",
    "A11",
    "A12",
    "A13",
    "A22",
    "A23",
    "A33",
    "Theta",
    "Gamma1",
    "Gamma2",
    "Gamma3",
    "lapse",
    "shift1",
    "shift2",
    "shift3",
    "B1",
    "B2",
    "B3",
]

# Boson-star variables: the standard 25 GR variables plus the 4 complex
# scalar-field variables used in the GRChombo BosonStars example.
VAR_NAMES_29_BOSON: list[str] = VAR_NAMES_25 + [
    "phi_Re",
    "phi_Im",
    "Pi_Re",
    "Pi_Im",
]

VARIABLE_SETS: dict[str, list[str]] = {
    "gr": VAR_NAMES_25,
    "bosonstar": VAR_NAMES_29_BOSON,
}

VAR_INDEX_25: dict[str, int] = {name: i for i, name in enumerate(VAR_NAMES_25)}
VAR_INDEX_29_BOSON: dict[str, int] = {name: i for i, name in enumerate(VAR_NAMES_29_BOSON)}

NUM_VARS_25: int = len(VAR_NAMES_25)
NUM_VARS_29_BOSON: int = len(VAR_NAMES_29_BOSON)


def get_var_names(variable_set: str = "gr") -> list[str]:
    key = str(variable_set).strip().lower()
    if key not in VARIABLE_SETS:
        raise KeyError(
            f"Unknown variable_set={variable_set!r}. "
            f"Known sets: {sorted(VARIABLE_SETS.keys())}"
        )
    return VARIABLE_SETS[key]


def get_var_index(variable_set: str = "gr") -> dict[str, int]:
    key = str(variable_set).strip().lower()
    if key == "gr":
        return VAR_INDEX_25
    if key == "bosonstar":
        return VAR_INDEX_29_BOSON
    raise KeyError(
        f"Unknown variable_set={variable_set!r}. "
        f"Known sets: {sorted(VARIABLE_SETS.keys())}"
    )


def infer_variable_set_from_num_components(num_components: int) -> str:
    """Infer variable set from HDF5 component count."""
    n = int(num_components)
    if n >= NUM_VARS_29_BOSON:
        return "bosonstar"
    if n >= NUM_VARS_25:
        return "gr"
    raise ValueError(
        f"Unsupported component count {n}; expected at least {NUM_VARS_25}."
    )


def _read_dx_and_domain(lev) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read dx and prob_domain from a level group.

    Returns
    -------
    dx : (3,) float64
        Grid spacing (dx, dy, dz).
    lo : (3,) int64
        Global lower indices (lo_i, lo_j, lo_k).
    hi : (3,) int64
        Global upper indices (hi_i, hi_j, hi_k).
    n  : (3,) int64
        Number of cells along each direction, ``hi - lo + 1``.
    """
    dx_raw = lev.attrs["dx"]
    dx_arr = np.array(dx_raw)
    if dx_arr.shape == ():
        v = float(dx_arr.item())
        dx = np.array([v, v, v], dtype=float)
    elif dx_arr.size == 1:
        v = float(dx_arr.ravel()[0])
        dx = np.array([v, v, v], dtype=float)
    else:
        dx = dx_arr.ravel()[:3].astype(float)

    prob_attr = lev.attrs["prob_domain"]
    if isinstance(prob_attr, np.void):
        prob_struct = prob_attr
    else:
        prob_struct = prob_attr[()]
    fields = ["lo_i", "lo_j", "lo_k", "hi_i", "hi_j", "hi_k"]
    prob = np.array([prob_struct[name] for name in fields], dtype=int)
    lo, hi = prob[:3], prob[3:]
    n = hi - lo + 1
    return dx, lo, hi, n


def _read_ghost(lev) -> np.ndarray:
    """Read ghost cell widths (gx, gy, gz) from data_attributes/ghost.

    Returned array has shape (3,) with integer entries.
    """
    ghost_attr = lev["data_attributes"].attrs["ghost"]

    # Compound scalar with named fields (intvecti, intvectj, intvectk)
    if isinstance(ghost_attr, np.void) or (
            isinstance(ghost_attr, np.ndarray) and ghost_attr.dtype.names is not None
    ):
        rec = ghost_attr[()] if isinstance(ghost_attr, np.ndarray) else ghost_attr
        field_names = ["intvecti", "intvectj", "intvectk"]
        vals = []
        for name in field_names:
            v = rec[name]
            v_arr = np.array(v)
            vals.append(int(v_arr.ravel()[0]))
        return np.array(vals, dtype=int)

    # Plain numeric scalar or small vector
    g_arr = np.array(ghost_attr)
    if g_arr.shape == ():
        g = int(g_arr.item())
        return np.array([g, g, g], dtype=int)
    if g_arr.size == 1:
        g = int(g_arr.ravel()[0])
        return np.array([g, g, g], dtype=int)
    return g_arr.ravel()[:3].astype(int)


def _normalize_box_record(rec) -> tuple[int, int, int, int, int, int]:
    """Normalize a boxes record to a flat 6-int tuple.

    Supports both structured records with named fields and plain numeric
    sequences (possibly containing tuples or small arrays).
    """
    if hasattr(rec, "dtype") and rec.dtype.names is not None:
        # Structured record with named fields
        def _f(name: str) -> int:
            v = rec[name]
            v_arr = np.array(v)
            return int(v_arr.ravel()[0])

        lo_i = _f("lo_i")
        lo_j = _f("lo_j")
        lo_k = _f("lo_k")
        hi_i = _f("hi_i")
        hi_j = _f("hi_j")
        hi_k = _f("hi_k")
    else:
        # Plain numeric sequence, possibly with nested tuples
        vals = []
        for v in rec:
            v_arr = np.array(v)
            vals.append(int(v_arr.ravel()[0]))
        if len(vals) != 6:
            raise ValueError(f"Unexpected box record length {len(vals)}; expected 6")
        lo_i, lo_j, lo_k, hi_i, hi_j, hi_k = vals
    return int(lo_i), int(lo_j), int(lo_k), int(hi_i), int(hi_j), int(hi_k)


def load_level_volume(
        h5_path: str,
        level_name: str = "level_0",
        x_range=None,
        y_range=None,
        z_range=None,
        variable_set: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a full level volume from a GRChombo HDF5 checkpoint.

    The volume is reconstructed on the global uniform grid for the given
    level, using the boxes, offsets and ghost-cell metadata. Only the
    **physical interior** (no ghosts) is assembled.

    The returned volume has shape ``(nx, ny, nz, C)`` and index order
    ``(x, y, z, comp)``, where the components correspond to the selected
    variable registry.

    Parameters
    ----------
    h5_path : str
        Path to the checkpoint file.
    level_name : str, optional
        Level group name (default: "level_0").
    x_range, y_range, z_range : tuple[int, int] | None
        Optional inclusive index ranges for cropping. When provided, only
        boxes that overlap the crop are kept. The returned volume and
        positions remain in the original coordinate system; use
        :func:`build_constraint_masks` with the same ranges to treat the
        crop as the effective domain.
    variable_set : str | None
        Variable registry to use. Supported values:
            - "gr"
            - "bosonstar"
        If None, infer automatically from the HDF5 component count.

    Returns
    -------
    volume : np.ndarray, shape (nx, ny, nz, C)
        Assembled field without ghost cells in (x, y, z, comp) order for
        the selected variable set.
    dx : np.ndarray, shape (3,)
        Grid spacing (dx, dy, dz).
    lo : np.ndarray, shape (3,)
        Global lower indices (lo_i, lo_j, lo_k).
    hi : np.ndarray, shape (3,)
        Global upper indices (hi_i, hi_j, hi_k).
    box_positions : np.ndarray, shape (n_boxes, 6)
        Box extents as (lo_i, lo_j, lo_k, hi_i, hi_j, hi_k) in index space.
    """
    with h5py.File(h5_path, "r") as f:
        if level_name not in f:
            raise ValueError(f"Level {level_name} not found in {h5_path}")

        lev = f[level_name]
        dx, lo, hi, n = _read_dx_and_domain(lev)
        nx, ny, nz = map(int, n)

        data = lev["data:datatype=0"][...]
        offsets = lev["data:offsets=0"][...]
        boxes_ds = lev["boxes"][...]
        n_boxes = boxes_ds.shape[0]

        num_variables = int(lev["data_attributes"].attrs["comps"])

        inferred_variable_set = infer_variable_set_from_num_components(num_variables)
        if variable_set is None:
            active_variable_set = inferred_variable_set
        else:
            active_variable_set = str(variable_set).strip().lower()

        selected_var_names = get_var_names(active_variable_set)
        num_selected_vars = len(selected_var_names)

        if num_variables < num_selected_vars:
            raise ValueError(
                f"Checkpoint {h5_path} level {level_name} has only {num_variables} "
                f"components, but variable_set={active_variable_set!r} requires "
                f"at least {num_selected_vars}."
            )

        ghost = _read_ghost(lev)
        gx, gy, gz = map(int, ghost)

        volume_full = np.zeros((nx, ny, nz, num_variables), dtype=float)
        box_positions = np.zeros((n_boxes, 6), dtype=int)

        for bi in range(n_boxes):
            raw_box = boxes_ds[bi]
            ilo, jlo, klo, ihi, jhi, khi = _normalize_box_record(raw_box)
            box_positions[bi, :] = [ilo, jlo, klo, ihi, jhi, khi]

            Nx = ihi - ilo + 1
            Ny = jhi - jlo + 1
            Nz = khi - klo + 1

            start = int(offsets[bi])
            end = int(offsets[bi + 1]) if bi + 1 < len(offsets) else int(data.shape[0])
            box_raw = data[start:end]

            n_points = box_raw.size // num_variables

            Nx_tot = Nx + 2 * gx
            Ny_tot = Ny + 2 * gy
            Nz_tot = Nz + 2 * gz
            expected_points = Nx_tot * Ny_tot * Nz_tot
            if expected_points != n_points:
                raise ValueError(
                    f"Box {bi}: expected {expected_points} points (from boxes+ghost), "
                    f"but got {n_points} from data; check ghost/box metadata."
                )

            # Per-box layout: (comp, z, y, x) -> (z, y, x, comp) -> strip ghosts
            # -> (x, y, z, comp).
            arr_czyx = box_raw.reshape(num_variables, Nz_tot, Ny_tot, Nx_tot)
            arr_zyxc = np.transpose(arr_czyx, (1, 2, 3, 0))  # (Nz_tot, Ny_tot, Nx_tot, C)

            interior_zyxc = arr_zyxc[
                            gz : gz + Nz,
                            gy : gy + Ny,
                            gx : gx + Nx,
                            :,
                            ]  # (Nz, Ny, Nx, C)

            phys_xyzc = np.transpose(interior_zyxc, (2, 1, 0, 3))  # (Nx, Ny, Nz, C)

            volume_full[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1, :] = phys_xyzc

    # Optional cropping: keep boxes that overlap the requested sub-region.
    if x_range is not None or y_range is not None or z_range is not None:
        x0, x1 = (0, nx - 1) if x_range is None else x_range
        y0, y1 = (0, ny - 1) if y_range is None else y_range
        z0, z1 = (0, nz - 1) if z_range is None else z_range
        x0 = max(0, int(x0))
        y0 = max(0, int(y0))
        z0 = max(0, int(z0))
        x1 = min(nx - 1, int(x1))
        y1 = min(ny - 1, int(y1))
        z1 = min(nz - 1, int(z1))

        kept_positions: list[list[int]] = []
        for ilo, jlo, klo, ihi, jhi, khi in box_positions:
            if ihi < x0 or ilo > x1 or jhi < y0 or jlo > y1 or khi < z0 or klo > z1:
                continue
            kept_positions.append([int(ilo), int(jlo), int(klo), int(ihi), int(jhi), int(khi)])

        if not kept_positions:
            raise RuntimeError(
                f"No boxes remain after cropping to x={x_range}, y={y_range}, z={z_range}."
            )

        box_positions = np.asarray(kept_positions, dtype=int)

    # Restrict to the selected primary variables.
    volume = volume_full[..., :num_selected_vars]

    return volume, dx, lo, hi, box_positions


def build_constraint_masks(
        box_positions: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        stencil_radius: int = 1,
        x_range=None,
        y_range=None,
        z_range=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build masks for constraint evaluation on a full level grid.

    This function constructs three boolean masks in index space:

    * ``has_cell``: cells that are covered by any box.
    * ``mask_domain_boundary``: cells on the *global* domain boundary.
    * ``mask_valid``: cells that have a full 6-point stencil of covered
      neighbours within ``stencil_radius`` (currently radius=1 only).

    These masks are meant to be evaluated on the same global grid that
    :func:`load_level_volume` returns (indices 0..nx-1 etc.), and are
    independent of the number of variables.

    Parameters
    ----------
    box_positions : np.ndarray, shape (n_boxes, 6)
        Each row is (lo_i, lo_j, lo_k, hi_i, hi_j, hi_k).
    lo, hi : np.ndarray, shape (3,)
        Global lower / upper indices for the level (as returned by
        :func:`load_level_volume`).
    stencil_radius : int, optional
        Radius of the finite-difference stencil. Currently only
        ``stencil_radius=1`` is supported.

    Returns
    -------
    has_cell : np.ndarray, shape (nx, ny, nz), bool
        True where the level has a physical cell.
    mask_domain_boundary : np.ndarray, shape (nx, ny, nz), bool
        True on the global domain boundary (faces of the full cube).
    mask_valid : np.ndarray, shape (nx, ny, nz), bool
        True where a full 6-point stencil of neighbours exists (all
        ``has_cell=True``), excluding the domain boundary.
    """
    if stencil_radius not in (1, 2):
        raise NotImplementedError(
            "Only stencil_radius=1 or 2 is currently supported"
        )

    lo = np.asarray(lo, dtype=int)
    hi = np.asarray(hi, dtype=int)
    n = hi - lo + 1
    nx, ny, nz = map(int, n)

    has_cell = np.zeros((nx, ny, nz), dtype=bool)
    for b in box_positions:
        ilo, jlo, klo, ihi, jhi, khi = map(int, b)
        has_cell[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1] = True

    # Index grids used for both cropping and domain-boundary detection.
    i = np.arange(nx)[:, None, None]
    j = np.arange(ny)[None, :, None]
    k = np.arange(nz)[None, None, :]

    # Optional cropping: treat a user-specified sub-region as the effective
    # domain. Outside the crop, has_cell/masks are forced to False, and the
    # "domain boundary" is defined by the faces of this cropped region.
    if x_range is not None:
        x0, x1 = x_range
        x0 = max(0, int(x0))
        x1 = min(nx - 1, int(x1))
    else:
        x0, x1 = 0, nx - 1

    if y_range is not None:
        y0, y1 = y_range
        y0 = max(0, int(y0))
        y1 = min(ny - 1, int(y1))
    else:
        y0, y1 = 0, ny - 1

    if z_range is not None:
        z0, z1 = z_range
        z0 = max(0, int(z0))
        z1 = min(nz - 1, int(z1))
    else:
        z0, z1 = 0, nz - 1

    in_crop = (
            (i >= x0) & (i <= x1)
            & (j >= y0) & (j <= y1)
            & (k >= z0) & (k <= z1)
    )

    # Zero out cells outside the cropped region.
    has_cell &= in_crop

    # Domain boundary: faces of the effective domain, which is either the
    # full cube [0..nx-1]x[0..ny-1]x[0..nz-1] (no crop) or the cropped
    # sub-cube [x0..x1]x[y0..y1]x[z0..z1] if ranges are given.
    mask_domain_boundary = (
                                   (i == x0)
                                   | (i == x1)
                                   | (j == y0)
                                   | (j == y1)
                                   | (k == z0)
                                   | (k == z1)
                           ) & in_crop

    # Valid stencil: interior cells that exist and whose 6 neighbours also exist
    # within the requested stencil_radius (1 or 2).
    mask_valid = np.zeros_like(has_cell)

    if stencil_radius == 1:
        if nx > 2 and ny > 2 and nz > 2:
            center = has_cell[1:-1, 1:-1, 1:-1]
            xp = has_cell[2:, 1:-1, 1:-1]
            xm = has_cell[:-2, 1:-1, 1:-1]
            yp = has_cell[1:-1, 2:, 1:-1]
            ym = has_cell[1:-1, :-2, 1:-1]
            zp = has_cell[1:-1, 1:-1, 2:]
            zm = has_cell[1:-1, 1:-1, :-2]

            interior_valid = center & xp & xm & yp & ym & zp & zm

            # Embed into full array.
            mask_valid[1:-1, 1:-1, 1:-1] = interior_valid
    else:  # stencil_radius == 2
        if nx > 4 and ny > 4 and nz > 4:
            # Core region where a 4th-order (radius=2) stencil fits.
            center = has_cell[2:-2, 2:-2, 2:-2]

            # +/-1 and +/-2 neighbours in each direction.
            xp1 = has_cell[3:-1, 2:-2, 2:-2]
            xp2 = has_cell[4:, 2:-2, 2:-2]
            xm1 = has_cell[1:-3, 2:-2, 2:-2]
            xm2 = has_cell[0:-4, 2:-2, 2:-2]

            yp1 = has_cell[2:-2, 3:-1, 2:-2]
            yp2 = has_cell[2:-2, 4:, 2:-2]
            ym1 = has_cell[2:-2, 1:-3, 2:-2]
            ym2 = has_cell[2:-2, 0:-4, 2:-2]

            zp1 = has_cell[2:-2, 2:-2, 3:-1]
            zp2 = has_cell[2:-2, 2:-2, 4:]
            zm1 = has_cell[2:-2, 2:-2, 1:-3]
            zm2 = has_cell[2:-2, 2:-2, 0:-4]

            interior_valid = (
                    center
                    & xp1 & xp2 & xm1 & xm2
                    & yp1 & yp2 & ym1 & ym2
                    & zp1 & zp2 & zm1 & zm2
            )

            # Embed into full array.
            mask_valid[2:-2, 2:-2, 2:-2] = interior_valid

    # Exclude domain boundary from valid stencil mask explicitly.
    mask_valid &= ~mask_domain_boundary

    return has_cell, mask_domain_boundary, mask_valid


def extract_boxes_and_masks(
        h5_path: str,
        level_name: str = "level_0",
        variable_set: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-box tensors and masks from a single HDF5 checkpoint.

    This is a convenience wrapper that combines
    :func:`load_level_volume` and :func:`build_constraint_masks` to
    produce, for each physical box on the level:

    * the selected-channel tensor in (C, Nx, Ny, Nz) layout,
    * a mask of stencil-valid points (where all neighbours exist),
    * a mask of global-domain-boundary points.

    The masks are returned in (Nx, Ny, Nz) layout, aligned with the
    spatial dimensions of the box tensor.

    Returns
    -------
    boxes : np.ndarray, shape (n_boxes, C, Nx, Ny, Nz)
        Per-box tensors in channel-first layout.
    valid_masks : np.ndarray, shape (n_boxes, Nx, Ny, Nz)
        Boolean masks where the stencil is fully covered and the
        point is not on the global domain boundary.
    domain_masks : np.ndarray, shape (n_boxes, Nx, Ny, Nz)
        Boolean masks for points on the global domain boundary.
    dx : np.ndarray, shape (3,)
        Grid spacing (dx, dy, dz).
    lo, hi : np.ndarray, shape (3,)
        Global level index bounds (included for convenience).
    """

    volume, dx, lo, hi, box_positions = load_level_volume(
        h5_path,
        level_name=level_name,
        variable_set=variable_set,
    )
    # volume: (nx, ny, nz, C)
    _, mask_domain_boundary, mask_valid = build_constraint_masks(
        box_positions, lo, hi, stencil_radius=2
    )

    # Infer per-box size from the first box.
    ilo0, jlo0, klo0, ihi0, jhi0, khi0 = box_positions[0]
    Nx = int(ihi0 - ilo0 + 1)
    Ny = int(jhi0 - jlo0 + 1)
    Nz = int(khi0 - klo0 + 1)

    box_list: list[np.ndarray] = []
    valid_list: list[np.ndarray] = []
    dom_list: list[np.ndarray] = []

    for b in box_positions:
        ilo, jlo, klo, ihi, jhi, khi = map(int, b)
        if (ihi - ilo + 1) != Nx or (jhi - jlo + 1) != Ny or (khi - klo + 1) != Nz:
            raise ValueError(
                f"Inconsistent box extents in {h5_path}: "
                f"({ilo},{jlo},{klo})-({ihi},{jhi},{khi}) vs ({Nx},{Ny},{Nz})."
            )

        patch = volume[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1, :]  # (Nx, Ny, Nz, C)
        box_list.append(np.transpose(patch, (3, 0, 1, 2)))  # -> (C, Nx, Ny, Nz)

        valid_box = mask_valid[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1]
        dom_box = mask_domain_boundary[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1]
        valid_list.append(valid_box)
        dom_list.append(dom_box)

    boxes = np.stack(box_list, axis=0)
    valid_masks = np.stack(valid_list, axis=0)
    domain_masks = np.stack(dom_list, axis=0)

    return boxes, valid_masks, domain_masks, dx, lo, hi