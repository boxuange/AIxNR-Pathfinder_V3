"""Constraint helpers that operate strictly on the physical region.

This module centralizes two operations that must be consistent across the
NumRelSR pipeline:

* computing Hamiltonian and Momentum constraints on the central physical
  region only, using the full CCZ4/GR machinery internally while hiding
  ghost cells from callers;
* cropping data tensors to the same physical region used for constraints.

All code that needs Ham/Mom or physical-region data (losses, caching,
visualization, statistics) should rely on these helpers rather than calling
``constraint_equations`` or writing custom [3:-3] slicing. This guarantees
that:

* ghost cells are only used for finite-difference stencils;
* no loss term or metric can accidentally include ghost cells;
* the definition of the physical region (e.g. 16^3 inside a 22^3 box) is
  controlled in a single place.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F

from gr_core.GeneralRelativity_IC.Utils import TensorDict, keys, keys_boson
from gr_core.GeneralRelativity_IC.FourthOrderDerivatives import diff1, diff2, diff1_selected, diff2_selected
from gr_core.GeneralRelativity_IC.TensorAlgebra import compute_christoffel
from gr_core.GeneralRelativity_IC.Constraints import (
    constraint_equations,
    complex_scalar_field_matter_terms_mini_boson,
)
from . import hdf5_io
from .symmetric3x3 import symmetric3x3_inverse


def _center_crop_5d(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.dim() != 5:
        raise ValueError(f"Expected 5D tensor (B,C,D,H,W) but got shape {tuple(x.shape)}")
    size = int(size)
    if size <= 0:
        raise ValueError(f"Invalid crop size {size}")
    d, h, w = int(x.size(2)), int(x.size(3)), int(x.size(4))
    if d < size or h < size or w < size:
        raise ValueError(
            f"Cannot center-crop {tuple(x.shape)} to spatial size {size}; spatial dims are {(d, h, w)}"
        )
    if d == size and h == size and w == size:
        return x
    sd = (d - size) // 2
    sh = (h - size) // 2
    sw = (w - size) // 2
    return x[:, :, sd : sd + size, sh : sh + size, sw : sw + size]




def _symmetric_tensor_from_components(vals: torch.Tensor) -> torch.Tensor:
    """Build a symmetric 3x3 tensor from six upper-triangle components.

    ``vals`` has shape ``(..., 6, *suffix)`` in the order
    11,12,13,22,23,33. The returned tensor has shape
    ``(..., 3,3,*suffix)``.
    """
    if vals.shape[-2] == 6:
        comp_axis = -2
        suffix = (vals.shape[-1],)
    elif vals.shape[-3] == 6:
        comp_axis = -3
        suffix = vals.shape[-2:]
    else:
        raise ValueError(f"Expected a six-component axis near the end, got {tuple(vals.shape)}")

    prefix = vals.shape[:comp_axis]
    out = vals.new_zeros(prefix + (3, 3) + suffix)
    pairs = ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))
    for c,(i,j) in enumerate(pairs):
        if len(suffix) == 1:
            v = vals[..., c, :]
            out[..., i, j, :] = v
            out[..., j, i, :] = v
        else:
            v = vals[..., c, :, :]
            out[..., i, j, :, :] = v
            out[..., j, i, :, :] = v
    return out


def _build_sparse_constraint_derivatives(
        out_perm: torch.Tensor,
        active_keys: list[str],
        oneoverdx: float,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Compute only derivatives actually used by Ham/Mom constraints.

    d1 requires chi, h_ij, K, A_ij, Gamma^i and (for boson stars) phi_Re/phi_Im.
    d2 requires only chi and h_ij.  This avoids allocating full 29-channel
    Hessians when most channels never enter the constraints.
    """
    key_to_idx = {k: i for i, k in enumerate(active_keys)}
    h_names = ["h11","h12","h13","h22","h23","h33"]
    A_names = ["A11","A12","A13","A22","A23","A33"]
    gamma_names = ["Gamma1","Gamma2","Gamma3"]

    d1_names = ["chi"] + h_names + ["K"] + A_names + gamma_names
    if "phi_Re" in key_to_idx:
        d1_names += ["phi_Re", "phi_Im"]
    d2_names = ["chi"] + h_names

    d1_indices = [key_to_idx[n] for n in d1_names]
    d2_indices = [key_to_idx[n] for n in d2_names]

    d1_raw = diff1_selected(out_perm, oneoverdx, d1_indices)
    d2_raw = diff2_selected(out_perm, oneoverdx ** 2, d2_indices)
    d1_pos = {name: i for i, name in enumerate(d1_names)}
    d2_pos = {name: i for i, name in enumerate(d2_names)}

    h_d1_vals = torch.stack([d1_raw[..., d1_pos[n], :] for n in h_names], dim=-2)
    A_d1_vals = torch.stack([d1_raw[..., d1_pos[n], :] for n in A_names], dim=-2)
    h_d2_vals = torch.stack([d2_raw[..., d2_pos[n], :, :] for n in h_names], dim=-3)

    d1_td: dict[str, torch.Tensor] = {
        "chi": d1_raw[..., d1_pos["chi"], :],
        "h": _symmetric_tensor_from_components(h_d1_vals),
        "K": d1_raw[..., d1_pos["K"], :],
        "A": _symmetric_tensor_from_components(A_d1_vals),
        "Gamma": torch.stack([d1_raw[..., d1_pos[n], :] for n in gamma_names], dim=-2),
    }
    if "phi_Re" in d1_pos:
        d1_td["phi_Re"] = d1_raw[..., d1_pos["phi_Re"], :]
        d1_td["phi_Im"] = d1_raw[..., d1_pos["phi_Im"], :]

    d2_td: dict[str, torch.Tensor] = {
        "chi": d2_raw[..., d2_pos["chi"], :, :],
        "h": _symmetric_tensor_from_components(h_d2_vals),
    }
    return d1_td, d2_td

def compute_constraints_physical_region(
        output: torch.Tensor,
        oneoverdx: float,
        precision: torch.dtype = torch.float64,
        compute_device: torch.device | str | None = None,
        return_device: torch.device | str | None = None,
        variable_set: str | None = None,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
        use_sparse_derivatives: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Ham/Mom constraints on the central physical region.

    Args:
        output: Network prediction, shape ``(B, C, D, H, W)``.
            Typical cases:
              - GR / vacuum: ``(B, 25, 22, 22, 22)``
              - Boson star:  ``(B, 29, 22, 22, 22)``
            including ghost cells.
        oneoverdx: Inverse grid spacing ``1/Δx`` used in finite differences.
        precision: Computation dtype used for the GR operators.
        variable_set: Either ``"gr"`` or ``"bosonstar"``. If None, infer
            automatically from the channel count.
        G_Newton: Newton constant for matter source terms.
        scalar_mass: Scalar mass in the mini-boson-star potential
            ``V = m^2 |phi|^2``.

    Returns:
        ham_phys: Hamiltonian constraint on the physical region,
            shape ``(B, D_phys, H_phys, W_phys)``.
        mom_phys: Momentum constraint on the physical region,
            shape ``(B, D_phys, H_phys, W_phys, 3)``.
    """
    orig_device = output.device
    if compute_device is not None:
        compute_device = torch.device(compute_device)
        output = output.to(device=compute_device)

    # Cast to the desired precision while keeping the current device.
    out_cast = output.to(dtype=precision)
    # (B, C, D, H, W) -> (B, D, H, W, C) for GR operators.
    out_perm = out_cast.permute(0, 2, 3, 4, 1)

    # Infer variable set from channel count if not explicitly provided.
    if variable_set is None:
        n_channels = int(out_perm.size(-1))
        variable_set = "bosonstar" if n_channels >= 29 else "gr"
    variable_set = str(variable_set).strip().lower()

    if variable_set == "gr":
        active_keys = keys
    elif variable_set == "bosonstar":
        active_keys = keys_boson
    else:
        raise ValueError(
            f"Unknown variable_set={variable_set!r}. Expected 'gr' or 'bosonstar'."
        )

    if out_perm.dim() == 5:
        spatial = (int(out_perm.size(1)), int(out_perm.size(2)), int(out_perm.size(3)))
        if any(dim < 22 for dim in spatial):
            raise ValueError(
                "compute_constraints_physical_region requires halo-padded inputs with spatial dims >= 22. "
                f"Got spatial dims {spatial}."
            )
        if any(dim != 22 for dim in spatial):
            # Allow larger context halos (e.g. 28^3 when context_ghost=3).
            # We always compute constraints on the canonical central 22^3
            # region so the returned physical constraints match the 16^3
            # definition used elsewhere.
            sD, sH, sW = spatial
            start_d = (sD - 22) // 2
            start_h = (sH - 22) // 2
            start_w = (sW - 22) // 2
            out_perm = out_perm[
                       :, start_d : start_d + 22, start_h : start_h + 22, start_w : start_w + 22, :
                       ]

    # Remove outer layers so that vars_td spatial extents match diff1/diff2.
    # diff1/diff2 return tensors with spatial dims reduced by 4 (radius-2
    # stencil), so we slice [2:-2] here instead of relying on cut_ghosts.
    if (
            out_perm.dim() == 5
            and out_perm.size(1) > 4
            and out_perm.size(2) > 4
            and out_perm.size(3) > 4
    ):
        dataXcut = out_perm[:, 2:-2, 2:-2, 2:-2, :]
    else:
        dataXcut = out_perm

    # Build variable/derivative dictionaries.
    vars_td = TensorDict(dataXcut, active_keys)
    if use_sparse_derivatives:
        d1_td, d2_td = _build_sparse_constraint_derivatives(
            out_perm, active_keys, oneoverdx
        )
    else:
        d1_td = TensorDict(diff1(out_perm, oneoverdx), active_keys)
        d2_td = TensorDict(diff2(out_perm, oneoverdx**2), active_keys)

    # Metric inverse and Christoffel symbols.
    h = vars_td["h"]
    h_UU = symmetric3x3_inverse(
        h,
        diagonal_regularization=1e-20,
        determinant_floor=1e-30,
        fallback_to_pinv=False,
    )
    chris = compute_christoffel(d1_td["h"], h_UU)

    # Build matter terms for mini-boson-star if needed.
    matter_terms = None
    if variable_set == "bosonstar":
        matter_terms = complex_scalar_field_matter_terms_mini_boson(
            vars_td,
            d1_td,
            h_UU,
            scalar_mass=scalar_mass,
        )

    # Full GR constraints (after cut_ghosts): typically 18^3 in space.
    constraints = constraint_equations(
        vars_td,
        d1_td,
        d2_td,
        h_UU,
        chris,
        matter_terms=matter_terms,
        G_Newton=G_Newton,
        compute_abs_terms=False,
    )
    ham_full = constraints["Ham"]          # (B, D_cut, H_cut, W_cut)
    mom_full = constraints["Mom"]          # (B, D_cut, H_cut, W_cut, 3)

    # Restrict to the central physical region (e.g. 16^3 inside 22^3 boxes).
    if ham_full.dim() == 4 and ham_full.size(1) > 2 and ham_full.size(2) > 2 and ham_full.size(3) > 2:
        ham_phys = ham_full[:, 1:-1, 1:-1, 1:-1]
    else:
        ham_phys = ham_full

    if mom_full.dim() == 5 and mom_full.size(1) > 2 and mom_full.size(2) > 2 and mom_full.size(3) > 2:
        mom_phys = mom_full[:, 1:-1, 1:-1, 1:-1, :]
    else:
        mom_phys = mom_full

    if return_device is None:
        return_device = orig_device
    else:
        return_device = torch.device(return_device)

    if ham_phys.device != return_device:
        ham_phys = ham_phys.to(device=return_device)
    if mom_phys.device != return_device:
        mom_phys = mom_phys.to(device=return_device)

    return ham_phys, mom_phys


def crop_data_to_physical_region(tensor: torch.Tensor) -> torch.Tensor:
    """Crop a data tensor in ``(B, D, H, W, C)`` layout to the physical region.

    This helper mirrors the spatial region used by
    :func:`compute_constraints_physical_region`. For the current 22^3 setup
    with three ghost layers per side, the 16^3 physical region corresponds to
    indices ``[3:-3]`` along each spatial dimension. For smaller tensors
    (already-cropped or non-standard shapes) the input is returned unchanged.

    Args:
        tensor: Input tensor, typically ``(B, D, H, W, C)`` from model outputs
            or high-resolution targets.

    Returns:
        Tensor cropped to the physical region when the spatial dimensions are
        large enough, otherwise the original tensor.
    """
    if (
            tensor.dim() == 5
            and tensor.size(1) >= 22
            and tensor.size(2) >= 22
            and tensor.size(3) >= 22
    ):
        return tensor[:, 3:-3, 3:-3, 3:-3, :]
    return tensor


def _expand_indices(
        idx_batch: list[int],
        neighbor_map: dict[int, dict[str, int | None]],
) -> tuple[list[int], dict[int, int]]:
    ext_set = set(idx_batch)
    for idx in idx_batch:
        for neigh in neighbor_map.get(idx, {}).values():
            if neigh is not None:
                ext_set.add(int(neigh))
    ext_indices = sorted(ext_set)
    idx_to_pos = {idx: pos for pos, idx in enumerate(ext_indices)}
    return ext_indices, idx_to_pos


def _extract_neighbor_faces(
        pred: torch.Tensor,
        inner_size: int,
        ghost: int = 3,
) -> dict[str, torch.Tensor]:
    """Extract all face, edge, and corner blocks needed for a complete halo.

    The historical function name is retained so existing train/validation code
    does not need to change. Keys follow the same convention as the 26-neighbor
    map, e.g. ``xp``, ``xmyp``, and ``xpypzp``.
    """
    if pred.dim() != 4:
        raise ValueError(
            f"Expected neighbor tensor with shape (C,D,H,W), got {tuple(pred.shape)}."
        )

    spatial_d = int(pred.shape[1])
    spatial_h = int(pred.shape[2])
    spatial_w = int(pred.shape[3])
    if spatial_d < inner_size or spatial_h < inner_size or spatial_w < inner_size:
        raise ValueError(
            "Neighbor tensor is smaller than the requested physical box: "
            f"shape={tuple(pred.shape)}, inner_size={inner_size}."
        )
    if ghost <= 0 or ghost > inner_size:
        raise ValueError(
            f"ghost must satisfy 1 <= ghost <= inner_size, got ghost={ghost}."
        )

    start_d = (spatial_d - inner_size) // 2
    start_h = (spatial_h - inner_size) // 2
    start_w = (spatial_w - inner_size) // 2
    phys = pred[
           :,
           start_d:start_d + inner_size,
           start_h:start_h + inner_size,
           start_w:start_w + inner_size,
           ]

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
            raise ValueError("The zero displacement is not a halo direction.")
        return "".join(parts)

    def _source_slice(direction: int) -> slice:
        if direction < 0:
            return slice(0, ghost)
        if direction > 0:
            return slice(inner_size - ghost, inner_size)
        return slice(0, inner_size)

    blocks: dict[str, torch.Tensor] = {}
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                blocks[_direction_key(dx, dy, dz)] = phys[
                                                     :,
                                                     _source_slice(dx),
                                                     _source_slice(dy),
                                                     _source_slice(dz),
                                                     ]

    return blocks


def _build_halo_patches(
        center_pred: torch.Tensor,
        idx_batch: list[int],
        neighbor_faces: dict[int, dict[str, torch.Tensor]],
        neighbor_map: dict[int, dict[str, int | None]],
        inner_size: int,
        ghost: int = 3,
) -> torch.Tensor:
    """Build complete halo patches using face, edge, and corner neighbors.

    Internal halo regions are filled from the corresponding predicted
    neighboring boxes. Replicate padding is retained only where a required
    neighbor does not exist, i.e. at the outer boundary of the level.
    """
    if center_pred.dim() != 5:
        raise ValueError(
            f"Expected center_pred with shape (B,C,D,H,W), got {tuple(center_pred.shape)}."
        )

    batch_size, channels, spatial_d, spatial_h, spatial_w = center_pred.shape
    if batch_size != len(idx_batch):
        raise ValueError(
            f"center_pred batch size {batch_size} does not match len(idx_batch)={len(idx_batch)}."
        )
    if spatial_d < inner_size or spatial_h < inner_size or spatial_w < inner_size:
        raise ValueError(
            "Center tensor is smaller than the requested physical box: "
            f"shape={tuple(center_pred.shape)}, inner_size={inner_size}."
        )
    if ghost <= 0 or ghost > inner_size:
        raise ValueError(
            f"ghost must satisfy 1 <= ghost <= inner_size, got ghost={ghost}."
        )

    patch_size = inner_size + 2 * ghost
    center_slice = slice(ghost, ghost + inner_size)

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
            raise ValueError("The zero displacement is not a halo direction.")
        return "".join(parts)

    def _destination_slice(direction: int) -> slice:
        if direction < 0:
            return slice(0, ghost)
        if direction > 0:
            return slice(ghost + inner_size, patch_size)
        return center_slice

    patches_list: list[torch.Tensor] = []

    for bi, idx in enumerate(idx_batch):
        start_d = (spatial_d - inner_size) // 2
        start_h = (spatial_h - inner_size) // 2
        start_w = (spatial_w - inner_size) // 2
        center = center_pred[
                 bi,
                 :,
                 start_d:start_d + inner_size,
                 start_h:start_h + inner_size,
                 start_w:start_w + inner_size,
                 ]

        # Start with replicate padding. Every internal face/edge/corner for
        # which a real neighboring box exists is overwritten below.
        patch = F.pad(
            center,
            (ghost, ghost, ghost, ghost, ghost, ghost),
            mode="replicate",
        )

        neigh = neighbor_map.get(int(idx), {})
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue

                    direction_key = _direction_key(dx, dy, dz)
                    neighbor_idx = neigh.get(direction_key)
                    if neighbor_idx is None:
                        continue

                    neighbor_idx = int(neighbor_idx)
                    if neighbor_idx not in neighbor_faces:
                        raise KeyError(
                            f"Neighbor {neighbor_idx} required for box {idx} ({direction_key}) "
                            "is missing from neighbor_faces."
                        )

                    # A neighbor located at displacement (dx,dy,dz) contributes
                    # the opposite side of its own physical box.
                    source_key = _direction_key(-dx, -dy, -dz)
                    source_blocks = neighbor_faces[neighbor_idx]
                    if source_key not in source_blocks:
                        raise KeyError(
                            f"Missing halo block {source_key!r} for neighbor {neighbor_idx}."
                        )

                    patch[
                    :,
                    _destination_slice(dx),
                    _destination_slice(dy),
                    _destination_slice(dz),
                    ] = source_blocks[source_key]

        patches_list.append(patch)

    if len(patches_list) == 0:
        return center_pred.new_zeros(
            (0, channels, patch_size, patch_size, patch_size)
        )
    return torch.stack(patches_list, dim=0)


def build_halo_patches_from_boxes(
        data_all: torch.Tensor,
        idx_list: list[int],
        neighbor_map: dict[int, dict[str, int | None]],
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        ghost: int = 3,
) -> torch.Tensor:
    if neighbor_map is None:
        raise ValueError("neighbor_map is required to build halo patches.")
    if data_all.dim() != 5:
        raise ValueError(f"data_all must have shape (N, C, D, H, W), got {tuple(data_all.shape)}")

    idx_list = [int(i) for i in idx_list]
    ext_indices, idx_to_pos = _expand_indices(idx_list, neighbor_map)

    y_ext = data_all[ext_indices]
    if device is not None or dtype is not None:
        y_ext = y_ext.to(device=device or y_ext.device, dtype=dtype or y_ext.dtype)

    center_pos = [idx_to_pos[i] for i in idx_list]
    y_center = y_ext[center_pos]

    neighbor_faces: dict[int, dict[str, torch.Tensor]] = {}
    for idx in ext_indices:
        pos = idx_to_pos[idx]
        neighbor_faces[int(idx)] = _extract_neighbor_faces(
            y_ext[pos], inner_size=y_center.shape[2], ghost=ghost
        )

    halo_patches = _build_halo_patches(
        y_center,
        idx_list,
        neighbor_faces,
        neighbor_map,
        inner_size=y_center.shape[2],
        ghost=ghost,
    )
    return halo_patches


def compute_full_level_constraints_from_hdf5(
        h5_path: str,
        level_name: str = "level_0",
        device: torch.device | str | None = None,
        precision: torch.dtype = torch.float64,
        variable_set: str | None = None,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Ham/Mom constraints on an entire level from an HDF5 checkpoint.

    This helper bridges the NumPy-based HDF5 readers in :mod:`hdf5_io` with the
    GR constraint machinery used elsewhere in the pipeline. It supports both
    vacuum GR (25 channels) and boson-star (29 channels).
    """
    volume_np, dx_np, lo_np, hi_np, box_positions = hdf5_io.load_level_volume(
        h5_path,
        level_name=level_name,
        variable_set=variable_set,
    )

    _, mask_domain_boundary_np_full, mask_valid_np_full = (
        hdf5_io.build_constraint_masks(box_positions, lo_np, hi_np, stencil_radius=2)
    )

    # Convert volume and masks to torch tensors.
    volume = torch.from_numpy(volume_np).to(dtype=precision)
    dx = torch.from_numpy(dx_np.astype(float))
    lo = torch.from_numpy(lo_np.astype(int))
    hi = torch.from_numpy(hi_np.astype(int))
    mask_valid_full = torch.from_numpy(mask_valid_np_full.astype(bool))
    mask_domain_boundary_full = torch.from_numpy(mask_domain_boundary_np_full.astype(bool))

    if device is not None:
        volume = volume.to(device)
        dx = dx.to(device)
        lo = lo.to(device)
        hi = hi.to(device)
        mask_valid_full = mask_valid_full.to(device)
        mask_domain_boundary_full = mask_domain_boundary_full.to(device)

    data = volume.unsqueeze(0)  # (1, nx, ny, nz, C)

    nx, ny, nz, nvar = volume.shape
    if variable_set is None:
        variable_set = "bosonstar" if nvar >= 29 else "gr"
    variable_set = str(variable_set).strip().lower()

    if variable_set == "gr":
        active_keys = keys
    elif variable_set == "bosonstar":
        active_keys = keys_boson
    else:
        raise ValueError(
            f"Unknown variable_set={variable_set!r}. Expected 'gr' or 'bosonstar'."
        )

    if nx <= 4 or ny <= 4 or nz <= 4:
        raise ValueError(
            "Grid is too small in at least one dimension for 4th-order "
            "finite-difference stencils on the full level."
        )

    # Mimic the box-wise workflow: derivatives are taken on the full tensor,
    # but the GR operators see a version cropped by 2 cells on each side,
    # so their spatial extents match the derivative tensors (x-4, y-4, z-4).
    data_cut = data[:, 2:-2, 2:-2, 2:-2, :]  # (1, nx-4, ny-4, nz-4, C)

    # Assume isotropic spacing for now; GRChombo typically uses dx = dy = dz.
    oneoverdx = 1.0 / float(dx[0].item())

    vars_td = TensorDict(data_cut, active_keys)
    d1_td = TensorDict(diff1(data, oneoverdx), active_keys)
    d2_td = TensorDict(diff2(data, oneoverdx**2), active_keys)

    h = vars_td["h"]
    h_UU = symmetric3x3_inverse(
        h,
        diagonal_regularization=1e-20,
        determinant_floor=1e-30,
        fallback_to_pinv=False,
    )

    chris = compute_christoffel(d1_td["h"], h_UU)

    matter_terms = None
    if variable_set == "bosonstar":
        matter_terms = complex_scalar_field_matter_terms_mini_boson(
            vars_td,
            d1_td,
            h_UU,
            scalar_mass=scalar_mass,
        )

    constraints = constraint_equations(
        vars_td,
        d1_td,
        d2_td,
        h_UU,
        chris,
        matter_terms=matter_terms,
        G_Newton=G_Newton,
    )
    ham_core = constraints["Ham"][0]  # (nx-4, ny-4, nz-4)
    mom_core = constraints["Mom"][0]  # (nx-4, ny-4, nz-4, 3)

    # Restrict masks to the same interior region seen by the GR operators.
    mask_valid = mask_valid_full[2:-2, 2:-2, 2:-2]
    mask_domain_boundary = mask_domain_boundary_full[2:-2, 2:-2, 2:-2]

    return ham_core, mom_core, mask_valid, mask_domain_boundary, dx, lo, hi


def compute_box_constraints_with_neighbor_ghost_from_hdf5(
        h5_path: str,
        level_name: str = "level_0",
        device: torch.device | str | None = None,
        precision: torch.dtype = torch.float64,
        boxes_per_batch: int | None = None,
        output_device: torch.device | str | None = None,
        x_range=None,
        y_range=None,
        z_range=None,
        variable_set: str | None = None,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute per-box constraints using neighbour-filled ghost layers.

    Supports both GR and mini-boson-star checkpoints.
    """

    # Assemble the full physical volume and basic metadata.
    volume_np, dx_np, lo_np, hi_np, box_positions = hdf5_io.load_level_volume(
        h5_path,
        level_name=level_name,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
        variable_set=variable_set,
    )

    # Build full-grid masks once; these are purely geometric.
    _, mask_domain_full_np, mask_valid_full_np = hdf5_io.build_constraint_masks(
        box_positions,
        lo_np,
        hi_np,
        stencil_radius=2,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
    )

    # Convert everything to torch.
    if device is None:
        device = torch.device("cpu")
    if output_device is None:
        output_device = device

    volume = torch.from_numpy(volume_np).to(device=device, dtype=precision)
    dx = torch.as_tensor(dx_np, dtype=precision, device=device)
    lo = torch.as_tensor(lo_np, dtype=torch.long, device=device)
    hi = torch.as_tensor(hi_np, dtype=torch.long, device=device)
    mask_valid_full = torch.from_numpy(mask_valid_full_np.astype(bool)).to(device)
    mask_domain_full = torch.from_numpy(mask_domain_full_np.astype(bool)).to(device)

    nx, ny, nz, nvar = volume.shape
    if variable_set is None:
        variable_set = "bosonstar" if nvar >= 29 else "gr"
    variable_set = str(variable_set).strip().lower()

    n_boxes = box_positions.shape[0]

    # Infer per-box physical size and fixed ghost width = 3 (22^3 patches).
    ilo0, jlo0, klo0, ihi0, jhi0, khi0 = map(int, box_positions[0])
    Nx = ihi0 - ilo0 + 1
    Ny = jhi0 - jlo0 + 1
    Nz = khi0 - klo0 + 1
    ghost = 3
    patch_Dx = Nx + 2 * ghost
    patch_Dy = Ny + 2 * ghost
    patch_Dz = Nz + 2 * ghost

    if patch_Dx != 22 or patch_Dy != 22 or patch_Dz != 22:
        raise ValueError(
            "compute_box_constraints_with_neighbor_ghost_from_hdf5 currently "
            "assumes 16^3 physical boxes with 3 ghost cells per side "
            "(22^3 patches)."
        )

    oneoverdx = 1.0 / float(dx[0].item())

    # If not specified, choose a moderate default batch size to balance
    # speed and memory. This processes multiple boxes in one GR call
    # instead of looping over them one by one.
    if boxes_per_batch is None:
        boxes_per_batch = min(64, n_boxes)
        if boxes_per_batch <= 0:
            boxes_per_batch = 1

    ham_boxes: list[torch.Tensor] = []
    mom_boxes: list[torch.Tensor] = []
    valid_boxes: list[torch.Tensor] = []
    domain_boxes: list[torch.Tensor] = []

    # Process boxes in chunks to amortize the expensive GR constraint
    # computation while keeping memory usage reasonable.
    for start in range(0, n_boxes, boxes_per_batch):
        end = min(start + boxes_per_batch, n_boxes)
        batch_size = end - start

        # Allocate a batch of 22^3 patches on the target device.
        patches = volume.new_zeros((batch_size, nvar, patch_Dx, patch_Dy, patch_Dz))
        batch_valid: list[torch.Tensor] = []
        batch_domain: list[torch.Tensor] = []

        for bi, b in enumerate(range(start, end)):
            ilo, jlo, klo, ihi, jhi, khi = map(int, box_positions[b])

            # Global index range for the 3-cell halo around this box.
            gi_lo = ilo - ghost
            gi_hi = ihi + ghost
            gj_lo = jlo - ghost
            gj_hi = jhi + ghost
            gk_lo = klo - ghost
            gk_hi = khi + ghost

            patch = patches[bi]

            # Compute the overlapping region between the halo box and the
            # global domain [0..nx-1] x [0..ny-1] x [0..nz-1].
            gi0 = max(gi_lo, 0)
            gi1 = min(gi_hi, nx - 1)
            gj0 = max(gj_lo, 0)
            gj1 = min(gj_hi, ny - 1)
            gk0 = max(gk_lo, 0)
            gk1 = min(gk_hi, nz - 1)

            if gi0 <= gi1 and gj0 <= gj1 and gk0 <= gk1:
                # Corresponding indices in the 22^3 patch.
                pi0 = gi0 - gi_lo
                pj0 = gj0 - gj_lo
                pk0 = gk0 - gk_lo

                sub = volume[gi0 : gi1 + 1, gj0 : gj1 + 1, gk0 : gk1 + 1, :]
                # (Di, Dj, Dk, C) -> (C, Di, Dj, Dk)
                sub_ch = sub.permute(3, 0, 1, 2).contiguous()

                Di, Dj, Dk = sub_ch.shape[1:4]
                patch[:, pi0 : pi0 + Di, pj0 : pj0 + Dj, pk0 : pk0 + Dk] = sub_ch

                # For halo regions that fall outside the global domain, replicate
                # the nearest in-domain values along each axis to avoid artificial
                # zeros that would make the metric singular. This approximates a
                # simple extrapolating ghost fill at the coarse-level boundary.

                # i-direction (x)
                if gi_lo < 0 and pi0 > 0:
                    # Fill patch[:, 0:pi0, :, :] by copying the first in-domain plane.
                    patch[:, 0:pi0, :, :] = patch[:, pi0:pi0 + 1, :, :]
                if gi_hi > nx - 1 and pi0 + Di < patch_Dx:
                    # Fill patch[:, pi0+Di:, :, :] by copying the last in-domain plane.
                    patch[:, pi0 + Di : patch_Dx, :, :] = patch[:, pi0 + Di - 1 : pi0 + Di, :, :]

                # j-direction (y)
                if gj_lo < 0 and pj0 > 0:
                    patch[:, :, 0:pj0, :] = patch[:, :, pj0:pj0 + 1, :]
                if gj_hi > ny - 1 and pj0 + Dj < patch_Dy:
                    patch[:, :, pj0 + Dj : patch_Dy, :] = patch[:, :, pj0 + Dj - 1 : pj0 + Dj, :]

                # k-direction (z)
                if gk_lo < 0 and pk0 > 0:
                    patch[:, :, :, 0:pk0] = patch[:, :, :, pk0:pk0 + 1]
                if gk_hi > nz - 1 and pk0 + Dk < patch_Dz:
                    patch[:, :, :, pk0 + Dk : patch_Dz] = patch[:, :, :, pk0 + Dk - 1 : pk0 + Dk]

            # Slice full-grid masks down to the 16^3 physical region of this box.
            valid_box = mask_valid_full[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1]
            domain_box = mask_domain_full[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1]
            batch_valid.append(valid_box)
            batch_domain.append(domain_box)

        # Run the standard 22^3 -> 16^3 constraint pipeline on this batch.
        # Patches layout here is (B, C, D, H, W).
        ham_b, mom_b = compute_constraints_physical_region(
            patches,
            oneoverdx=oneoverdx,
            precision=precision,
            compute_device=device,
            return_device=output_device,
            variable_set=variable_set,
            G_Newton=G_Newton,
            scalar_mass=scalar_mass,
        )

        ham_boxes.append(ham_b)  # (batch_size, 16,16,16)
        mom_boxes.append(mom_b)  # (batch_size, 16,16,16,3)
        valid_boxes.extend(batch_valid)
        domain_boxes.extend(batch_domain)

    ham_boxes_t = torch.cat(ham_boxes, dim=0).to(output_device)
    mom_boxes_t = torch.cat(mom_boxes, dim=0).to(output_device)
    valid_masks_t = torch.stack(valid_boxes, dim=0).to(output_device)
    domain_masks_t = torch.stack(domain_boxes, dim=0).to(output_device)

    return (
        ham_boxes_t,
        mom_boxes_t,
        valid_masks_t,
        domain_masks_t,
        dx.to(output_device),
        lo.to(output_device),
        hi.to(output_device),
    )