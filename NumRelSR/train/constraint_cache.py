"""Utilities for precomputing and caching true constraint tensors.

This module computes Hamiltonian and Momentum constraints for the *true*
(high-resolution) data once, and caches them for later reuse in the
improvement loss mode. This avoids repeatedly running the expensive GR
constraint pipeline on the target tensor in every loss call.
"""

import glob

import torch
from torch.utils.data import DataLoader, TensorDataset

from NumRelSR.utils import compute_constraints_physical_region
from NumRelSR.train.data import build_neighbor_map_from_hdf5_paths
from NumRelSR.utils.constraints import build_halo_patches_from_boxes
from NumRelSR.utils.constraints import compute_box_constraints_with_neighbor_ghost_from_hdf5


def compute_true_constraints(
        dataX: torch.Tensor,
        oneoverdx: float,
        device: torch.device,
        batch_size: int,
        constraint_compute_device: torch.device | str | None = None,
        neighbor_map: dict[int, dict[str, int | None]] | None = None,
        hdf5_paths: str | list[str] | None = None,
        level_name: str = "level_0",
        x_range=None,
        y_range=None,
        z_range=None,
        variable_set: str | None = None,
        scalar_mass: float = 1.0,
        G_Newton: float = 1.0,
        sample_indices: torch.Tensor | list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute true Hamiltonian and Momentum constraints for all samples.

    Args:
        dataX: Tensor of shape (N, C, D, H, W) containing the reference data.
        oneoverdx: Inverse grid spacing used in the GR derivative operators.
        device: Device on which to run the GR computations.
        batch_size: Batch size for the precomputation loop.
        variable_set: Either "gr" or "bosonstar". If None, infer in downstream helpers.
        scalar_mass: Scalar mass for mini-boson-star matter terms.
        G_Newton: Newton constant for matter source terms.

    Returns:
        ham_true_all: Tensor of shape (N, D_phys, H_phys, W_phys) containing
            Hamiltonian constraints on the physical region only (e.g. 16^3).
        mom_true_all: Tensor of shape (N, D_phys, H_phys, W_phys, 3) containing
            Momentum constraints on the same physical region.
    """
    if neighbor_map is None:
        neighbor_map = build_neighbor_map_from_hdf5_paths(
            hdf5_paths,
            level_name=level_name,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            expected_boxes=dataX.shape[0],
            variable_set=variable_set,
        )
    if neighbor_map is None:
        raise ValueError(
            "compute_true_constraints requires neighbor_map or hdf5_paths for fallback."
        )

    if sample_indices is None:
        indices = torch.arange(dataX.shape[0], dtype=torch.long)
    else:
        indices = torch.as_tensor(sample_indices, dtype=torch.long).reshape(-1).cpu()
        if indices.numel() > 0:
            if int(indices.min()) < 0 or int(indices.max()) >= int(dataX.shape[0]):
                raise IndexError(
                    f"sample_indices out of range for dataX with {int(dataX.shape[0])} boxes"
                )
    dataset = TensorDataset(indices)
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    ham_list: list[torch.Tensor] = []
    mom_list: list[torch.Tensor] = []

    for (idx_batch,) in loader:
        idx_list = [int(i) for i in idx_batch]
        halo_patches = build_halo_patches_from_boxes(
            dataX,
            idx_list,
            neighbor_map,
            device=device,
            dtype=torch.double,
        )

        # Use the shared helper to compute constraints on the physical region
        # only, so that cached tensors are directly aligned with the loss.
        with torch.no_grad():
            ham_true_batch, mom_true_batch = compute_constraints_physical_region(
                halo_patches,
                oneoverdx=oneoverdx,
                precision=torch.float64,
                compute_device=constraint_compute_device,
                return_device=device,
                variable_set=variable_set,
                scalar_mass=scalar_mass,
                G_Newton=G_Newton,
            )

        ham_true = ham_true_batch.detach().cpu()  # (B, D_phys, H_phys, W_phys)
        mom_true = mom_true_batch.detach().cpu()  # (B, D_phys, H_phys, W_phys, 3)

        ham_list.append(ham_true)
        mom_list.append(mom_true)

    ham_true_all = torch.cat(ham_list, dim=0) if ham_list else torch.empty(0)
    mom_true_all = torch.cat(mom_list, dim=0) if mom_list else torch.empty(0)

    return ham_true_all, mom_true_all


def compute_true_constraints_from_hdf5(
        filenamesX: str | list[str],
        device: torch.device,
        boxes_per_batch: int | None = None,
        level_name: str = "level_0",
        x_range=None,
        y_range=None,
        z_range=None,
        variable_set: str | None = None,
        scalar_mass: float = 1.0,
        G_Newton: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute true constraints from HDF5 with neighbor halo reconstruction.

    Args:
        filenamesX: HDF5 file glob or list of paths.
        device: Device for GR computations.
        boxes_per_batch: Optional batch size for per-box GR computation.
        variable_set: Either "gr" or "bosonstar". If None, infer in downstream helpers.
        scalar_mass: Scalar mass for mini-boson-star matter terms.
        G_Newton: Newton constant for matter source terms.

    Returns:
        ham_true_all: (N, 16, 16, 16) tensor of Hamiltonian constraints.
        mom_true_all: (N, 16, 16, 16, 3) tensor of Momentum constraints.
    """
    if isinstance(filenamesX, str):
        paths = sorted(glob.glob(filenamesX))
    else:
        paths = sorted(str(p) for p in filenamesX)

    if not paths:
        raise FileNotFoundError(f"No HDF5 files matched {filenamesX!r}")

    ham_list: list[torch.Tensor] = []
    mom_list: list[torch.Tensor] = []

    cpu_device = torch.device("cpu")
    for h5_path in paths:
        with torch.no_grad():
            ham_boxes, mom_boxes, _, _, _, _, _ = compute_box_constraints_with_neighbor_ghost_from_hdf5(
                h5_path,
                level_name=level_name,
                device=device,
                precision=torch.float64,
                boxes_per_batch=boxes_per_batch,
                output_device=cpu_device,
                x_range=x_range,
                y_range=y_range,
                z_range=z_range,
                variable_set=variable_set,
                scalar_mass=scalar_mass,
                G_Newton=G_Newton,
            )
        ham_list.append(ham_boxes)
        mom_list.append(mom_boxes)

    ham_true_all = torch.cat(ham_list, dim=0) if ham_list else torch.empty(0)
    mom_true_all = torch.cat(mom_list, dim=0) if mom_list else torch.empty(0)

    return ham_true_all, mom_true_all