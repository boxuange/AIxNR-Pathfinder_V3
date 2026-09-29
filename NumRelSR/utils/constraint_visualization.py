"""Constraint-space visualization utilities.

This module provides helpers to compute and visualize Hamiltonian and Momentum
constraints over 3D volumes and datasets. Momentum is summarized by its
pointwise L2 norm; statistics are aggregated across boxes for robust plots.

Primary entry point: ``visualize_averaged_constraint_space`` which computes
per-voxel averages/standard deviations across a dataset and writes Plotly HTML
visualizations plus JSON summaries.
"""

import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from typing import List, Tuple, Dict, Any
import os
import json
from tqdm import tqdm

from NumRelSR.utils import compute_constraints_physical_region
from NumRelSR.utils.constraints import build_halo_patches_from_boxes
from NumRelSR.utils.constraints import compute_box_constraints_with_neighbor_ghost_from_hdf5
from NumRelSR.utils.utils import _resolve_hdf5_paths
def _aggregate_constraints(
    ham_boxes: np.ndarray,
    mom_boxes: np.ndarray,
    valid_masks: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    if valid_masks is not None:
        mask = valid_masks.astype(bool)
        ham_masked = np.where(mask, ham_boxes, np.nan)
        mom_masked = np.where(mask, mom_boxes, np.nan)
    else:
        ham_masked = ham_boxes
        mom_masked = mom_boxes

    avg_ham_constraints = np.nanmean(ham_masked, axis=0)
    avg_mom_constraints = np.nanmean(mom_masked, axis=0)
    std_ham_constraints = np.nanstd(ham_masked, axis=0)
    std_mom_constraints = np.nanstd(mom_masked, axis=0)

    spatial_shape = avg_ham_constraints.shape
    return {
        "avg_ham_constraints": avg_ham_constraints,
        "avg_mom_constraints": avg_mom_constraints,
        "std_ham_constraints": std_ham_constraints,
        "std_mom_constraints": std_mom_constraints,
        "all_ham_constraints": ham_masked,
        "all_mom_constraints": mom_masked,
        "num_boxes": int(ham_masked.shape[0]),
        "spatial_shape": spatial_shape,
        "valid_masks": valid_masks,
    }


def _normalize_indices(indices) -> np.ndarray | None:
    if indices is None:
        return None
    if isinstance(indices, torch.Tensor):
        indices = indices.detach().cpu().numpy()
    indices = np.asarray(indices, dtype=int)
    return indices


def compute_averaged_constraints_from_hdf5(
    filenamesX: str | List[str],
    device: torch.device | None = None,
    boxes_per_batch: int | None = None,
    box_indices: np.ndarray | torch.Tensor | None = None,
) -> Dict[str, np.ndarray] | None:
    paths = _resolve_hdf5_paths(filenamesX)
    if not paths:
        raise FileNotFoundError(f"No HDF5 files matched {filenamesX!r}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ham_list: list[torch.Tensor] = []
    mom_list: list[torch.Tensor] = []
    mask_list: list[torch.Tensor] = []

    cpu_device = torch.device("cpu")
    for h5_path in paths:
        with torch.no_grad():
            ham_boxes, mom_boxes, valid_masks, _, _, _, _ = (
                compute_box_constraints_with_neighbor_ghost_from_hdf5(
                    h5_path,
                    device=device,
                    precision=torch.float64,
                    boxes_per_batch=boxes_per_batch,
                    output_device=cpu_device,
                )
            )
        ham_list.append(ham_boxes)
        mom_norm = torch.linalg.norm(mom_boxes, dim=-1)
        mom_list.append(mom_norm)
        mask_list.append(valid_masks)

    if not ham_list:
        return None

    ham_all = torch.cat(ham_list, dim=0).numpy()
    mom_all = torch.cat(mom_list, dim=0).numpy()
    mask_all = torch.cat(mask_list, dim=0).numpy().astype(bool)

    indices = _normalize_indices(box_indices)
    if indices is not None:
        if indices.size == 0:
            return None
        if indices.min() < 0 or indices.max() >= ham_all.shape[0]:
            raise ValueError(
                f"box_indices out of range for {ham_all.shape[0]} boxes: min={indices.min()}, max={indices.max()}"
            )
        ham_all = ham_all[indices]
        mom_all = mom_all[indices]
        mask_all = mask_all[indices]

    return _aggregate_constraints(ham_all, mom_all, valid_masks=mask_all)


class ConstraintSpaceVisualizer:
    """Helper to compute and visualize constraint distributions over a dataset."""
    
    def __init__(self, oneoverdx: float, device: torch.device = None):
        """Initialize the visualizer.

        Args:
            oneoverdx: inverse grid spacing used for finite differences.
            device: device for tensor computations (auto-select if None).
        """
        self.oneoverdx = oneoverdx
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def compute_constraints_for_box(self, box_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute constraints for a single box on the physical region.

        Args:
            box_data: (25, D, H, W) tensor representing a single box.

        Returns:
            Tuple[Tensor, Tensor]: (hamiltonian[D_phys,H_phys,W_phys],
            momentum_l2[D_phys,H_phys,W_phys]) on the central physical region.
        """
        # Add a batch dimension: (1, 25, D, H, W)
        box_data = box_data.unsqueeze(0)

        ham_phys, mom_phys = compute_constraints_physical_region(
            box_data,
            oneoverdx=self.oneoverdx,
            precision=torch.float64,
        )

        # Compute Momentum L2 norm per spatial point
        mom_norm = torch.linalg.norm(mom_phys, dim=-1)  # (1, D_phys, H_phys, W_phys)

        # Remove batch dimension before returning
        return ham_phys.squeeze(0), mom_norm.squeeze(0)

    def _compute_constraints_for_index(
        self,
        dataset: torch.Tensor,
        box_idx: int,
        neighbor_map: dict[int, dict[str, int | None]] | None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        box_data = dataset[box_idx].to(self.device, dtype=torch.double)
        if box_data.shape[-3:] != (22, 22, 22):
            if neighbor_map is None:
                raise ValueError(
                    "neighbor_map is required to build 22^3 halo patches for tensor visualization."
                )
            halo = build_halo_patches_from_boxes(
                dataset,
                [int(box_idx)],
                neighbor_map,
                device=self.device,
                dtype=torch.double,
            )
            return self.compute_constraints_for_box(halo[0])
        return self.compute_constraints_for_box(box_data)
    
    def compute_averaged_constraints(
        self,
        dataset: torch.Tensor,
        neighbor_map: dict[int, dict[str, int | None]] | None = None,
    ) -> Dict[str, np.ndarray]:
        """Compute per-voxel averaged constraints across a dataset.

        Args:
            dataset: (N, 25, D, H, W) tensor of boxes.

        Returns:
            Dict with averaged arrays, std, and raw stacks for both constraints.
        """
        num_boxes = len(dataset)
        D, H, W = dataset.shape[2], dataset.shape[3], dataset.shape[4]

        print(f"[CONSTRAINT_VIZ] Computing constraints for {num_boxes} boxes and averaging per voxel...")
        print(f"[CONSTRAINT_VIZ] Spatial dimensions: {D} x {H} x {W} = {D*H*W:,} voxels")

        # Store constraint fields for each box as (D, H, W) arrays
        all_ham_constraints = []  # each element has shape (D, H, W)
        all_mom_constraints = []  # each element has shape (D, H, W)

        # Compute constraints for every box in the dataset
        for box_idx in tqdm(range(num_boxes), desc="Processing boxes"):
            try:
                ham_constraints, mom_constraints = self._compute_constraints_for_index(
                    dataset,
                    box_idx,
                    neighbor_map,
                )
                
                all_ham_constraints.append(ham_constraints.cpu().numpy())
                all_mom_constraints.append(mom_constraints.cpu().numpy())
                
            except Exception as e:
                print(f"[CONSTRAINT_VIZ] Box {box_idx} failed during constraint computation: {e}")
                continue
        
        # Convert lists to numpy arrays for aggregation
        all_ham_constraints = np.array(all_ham_constraints)  # (num_boxes, D, H, W)
        all_mom_constraints = np.array(all_mom_constraints)  # (num_boxes, D, H, W)

        print(f"[CONSTRAINT_VIZ] Successfully computed constraints for {len(all_ham_constraints)} boxes")

        return _aggregate_constraints(all_ham_constraints, all_mom_constraints, valid_masks=None)
    
    def create_3d_averaged_constraint_plot(
        self,
        constraint_data: Dict[str, np.ndarray],
        constraint_type: str = "hamiltonian",
        save_path: str = None,
    ) -> go.Figure:
        """Create a 3D scatter plot of averaged constraints over space.

        Args:
            constraint_data: Dictionary returned by ``compute_averaged_constraints``.
            constraint_type: Either ``"hamiltonian"`` or ``"momentum"``.
            save_path: Optional HTML path to save the interactive figure.

        Returns:
            A Plotly 3D scatter :class:`Figure`.
        """
        if constraint_type == 'hamiltonian':
            avg_constraints = constraint_data['avg_ham_constraints']
            std_constraints = constraint_data['std_ham_constraints']
            title_prefix = "Hamiltonian"
            colorscale = 'Viridis'
        else:
            avg_constraints = constraint_data['avg_mom_constraints']
            std_constraints = constraint_data['std_mom_constraints']
            title_prefix = "Momentum"
            colorscale = 'Plasma'
        
        D, H, W = avg_constraints.shape

        # Build 3D coordinate grid
        x_coords, y_coords, z_coords = np.meshgrid(
            np.arange(D), np.arange(H), np.arange(W), indexing='ij'
        )
        
        # Flatten coordinates and constraint values
        x_flat = x_coords.flatten()
        y_flat = y_coords.flatten()
        z_flat = z_coords.flatten()
        constraints_flat = avg_constraints.flatten()
        std_flat = std_constraints.flatten()

        valid = np.isfinite(constraints_flat) & np.isfinite(std_flat)
        if not np.any(valid):
            print("[CONSTRAINT_VIZ] No finite constraint values to plot; skipping figure.")
            return go.Figure()

        x_flat = x_flat[valid]
        y_flat = y_flat[valid]
        z_flat = z_flat[valid]
        constraints_flat = constraints_flat[valid]
        std_flat = std_flat[valid]
        
        # Build 3D scatter figure
        fig = go.Figure(data=[go.Scatter3d(
            x=x_flat,
            y=y_flat,
            z=z_flat,
            mode='markers',
            marker=dict(
                size=4,
                color=constraints_flat,
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(title=f"{title_prefix} Constraint"),
                cmin=np.percentile(constraints_flat, 1),
                cmax=np.percentile(constraints_flat, 99)
            ),
            text=[f'Pos: ({x},{y},{z})<br>{title_prefix}: {c:.2e}<br>Std: {s:.2e}' 
                  for x, y, z, c, s in zip(x_flat, y_flat, z_flat, constraints_flat, std_flat)],
            hovertemplate='%{text}<extra></extra>'
        )])
        
        fig.update_layout(
            title={
                'text': f'3D Average {title_prefix} Constraint Distribution (Averaged over {constraint_data["num_boxes"]} boxes)',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20}
            },
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            height=800,
            width=1000
        )
        
        # Optionally save interactive HTML plot
        if save_path:
            fig.write_html(save_path)
            print(f"[CONSTRAINT_VIZ] Saved 3D averaged {title_prefix} constraint plot to: {save_path}")
        
        return fig
    
    def create_interactive_averaged_plot(
        self,
        constraint_data: Dict[str, np.ndarray],
        save_path: str = None,
    ) -> go.Figure:
        """Create an interactive 2D summary of averaged constraint space.

        Args:
            constraint_data: Dictionary returned by ``compute_averaged_constraints``.
            save_path: Optional HTML path to save the interactive figure.

        Returns:
            A Plotly :class:`Figure` with scatter plots and histograms.
        """
        avg_ham = constraint_data['avg_ham_constraints']
        avg_mom = constraint_data['avg_mom_constraints']
        std_ham = constraint_data['std_ham_constraints']
        std_mom = constraint_data['std_mom_constraints']
        
        D, H, W = avg_ham.shape

        # Build 3D coordinate grid
        x_coords, y_coords, z_coords = np.meshgrid(
            np.arange(D), np.arange(H), np.arange(W), indexing='ij'
        )
        
        # Flatten grid and constraint statistics into tabular format
        x_flat = x_coords.flatten()
        y_flat = y_coords.flatten()
        z_flat = z_coords.flatten()
        ham_flat = avg_ham.flatten()
        mom_flat = avg_mom.flatten()
        std_ham_flat = std_ham.flatten()
        std_mom_flat = std_mom.flatten()

        valid = (
            np.isfinite(ham_flat)
            & np.isfinite(mom_flat)
            & np.isfinite(std_ham_flat)
            & np.isfinite(std_mom_flat)
        )
        if not np.any(valid):
            print("[CONSTRAINT_VIZ] No finite constraint values to plot; skipping figure.")
            return go.Figure()

        x_flat = x_flat[valid]
        y_flat = y_flat[valid]
        z_flat = z_flat[valid]
        ham_flat = ham_flat[valid]
        mom_flat = mom_flat[valid]
        std_ham_flat = std_ham_flat[valid]
        std_mom_flat = std_mom_flat[valid]
        
        # Build DataFrame for Plotly convenience
        df = pd.DataFrame({
            'X': x_flat,
            'Y': y_flat,
            'Z': z_flat,
            'Hamiltonian_Constraint': ham_flat,
            'Momentum_Constraint': mom_flat,
            'Ham_Std': std_ham_flat,
            'Mom_Std': std_mom_flat,
            'Log_Hamiltonian': np.log10(np.abs(ham_flat) + 1e-30),
            'Log_Momentum': np.log10(np.abs(mom_flat) + 1e-30)
        })
        
        # Create a 2x2 subplot layout for linear/log scatter and histograms
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Average Hamiltonian vs Momentum Constraints (Linear Scale)',
                'Average Hamiltonian vs Momentum Constraints (Log Scale)',
                'Average Hamiltonian Constraint Distribution',
                'Average Momentum Constraint Distribution'
            ),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 1. Linear-scale scatter: Momentum vs Hamiltonian constraints
        fig.add_trace(
            go.Scatter(
                x=df['Momentum_Constraint'],
                y=df['Hamiltonian_Constraint'],
                mode='markers',
                marker=dict(
                    size=4,
                    color=df['Z'],  # use Z coordinate as color
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Z Coordinate")
                ),
                text=[f'Pos: ({x},{y},{z})<br>Ham: {h:.2e}±{hs:.2e}<br>Mom: {m:.2e}±{ms:.2e}' 
                      for x, y, z, h, m, hs, ms in zip(df['X'], df['Y'], df['Z'], 
                                                     df['Hamiltonian_Constraint'], df['Momentum_Constraint'],
                                                     df['Ham_Std'], df['Mom_Std'])],
                hovertemplate='%{text}<extra></extra>',
                name='Linear Scale'
            ),
            row=1, col=1
        )
        
        # 2. Log-scale scatter: Momentum vs Hamiltonian (log10)
        fig.add_trace(
            go.Scatter(
                x=df['Log_Momentum'],
                y=df['Log_Hamiltonian'],
                mode='markers',
                marker=dict(
                    size=4,
                    color=df['Z'],  # use Z coordinate as color
                    colorscale='Plasma',
                    showscale=True,
                    colorbar=dict(title="Z Coordinate")
                ),
                text=[f'Pos: ({x},{y},{z})<br>Log Ham: {h:.2f}<br>Log Mom: {m:.2f}' 
                      for x, y, z, h, m in zip(df['X'], df['Y'], df['Z'], 
                                             df['Log_Hamiltonian'], df['Log_Momentum'])],
                hovertemplate='%{text}<extra></extra>',
                name='Log Scale'
            ),
            row=1, col=2
        )
        
        # 3. Histogram of log Hamiltonian constraint
        fig.add_trace(
            go.Histogram(
                x=df['Log_Hamiltonian'],
                nbinsx=50,
                name='Hamiltonian',
                marker_color='rgba(55, 83, 109, 0.7)'
            ),
            row=2, col=1
        )
        
        # 4. Histogram of log Momentum constraint
        fig.add_trace(
            go.Histogram(
                x=df['Log_Momentum'],
                nbinsx=50,
                name='Momentum',
                marker_color='rgba(26, 118, 255, 0.7)'
            ),
            row=2, col=2
        )
        
        # Configure overall layout
        fig.update_layout(
            title={
                'text': f'Average Constraint Space Distribution (Averaged over {constraint_data["num_boxes"]} boxes, {len(df)} spatial points)',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20}
            },
            showlegend=False,
            height=800,
            width=1200
        )
        
        # Axis labels
        fig.update_xaxes(title_text="Momentum Constraint", row=1, col=1)
        fig.update_yaxes(title_text="Hamiltonian Constraint", row=1, col=1)
        fig.update_xaxes(title_text="Log(Momentum Constraint)", row=1, col=2)
        fig.update_yaxes(title_text="Log(Hamiltonian Constraint)", row=1, col=2)
        fig.update_xaxes(title_text="Log(Hamiltonian Constraint)", row=2, col=1)
        fig.update_yaxes(title_text="Count", row=2, col=1)
        fig.update_xaxes(title_text="Log(Momentum Constraint)", row=2, col=2)
        fig.update_yaxes(title_text="Count", row=2, col=2)
        
        # Optionally save HTML file
        if save_path:
            fig.write_html(save_path)
            print(f"[CONSTRAINT_VIZ] Saved interactive averaged constraint plots to: {save_path}")
        
        return fig
    
    def save_averaged_constraint_data(self, constraint_data: Dict[str, np.ndarray], 
                                    save_path: str) -> None:
        """Save averaged constraint data and basic stats to a JSON file.

        Args:
            constraint_data: Dictionary produced by ``compute_averaged_constraints``.
            save_path: Target JSON path.
        """
        avg_ham = np.asarray(constraint_data['avg_ham_constraints'])
        avg_mom = np.asarray(constraint_data['avg_mom_constraints'])
        ham_finite = np.isfinite(avg_ham)
        mom_finite = np.isfinite(avg_mom)

        ham_mean = float(np.nanmean(avg_ham)) if np.any(ham_finite) else float('nan')
        ham_std = float(np.nanstd(avg_ham)) if np.any(ham_finite) else float('nan')
        ham_min = float(np.nanmin(avg_ham)) if np.any(ham_finite) else float('nan')
        ham_max = float(np.nanmax(avg_ham)) if np.any(ham_finite) else float('nan')

        mom_mean = float(np.nanmean(avg_mom)) if np.any(mom_finite) else float('nan')
        mom_std = float(np.nanstd(avg_mom)) if np.any(mom_finite) else float('nan')
        mom_min = float(np.nanmin(avg_mom)) if np.any(mom_finite) else float('nan')
        mom_max = float(np.nanmax(avg_mom)) if np.any(mom_finite) else float('nan')

        # Convert arrays to JSON-serializable lists
        save_data = {
            'avg_ham_constraints': avg_ham.tolist(),
            'avg_mom_constraints': avg_mom.tolist(),
            'std_ham_constraints': constraint_data['std_ham_constraints'].tolist(),
            'std_mom_constraints': constraint_data['std_mom_constraints'].tolist(),
            'num_boxes': constraint_data['num_boxes'],
            'spatial_shape': constraint_data['spatial_shape'],
            'statistics': {
                'ham_mean': ham_mean,
                'ham_std': ham_std,
                'ham_min': ham_min,
                'ham_max': ham_max,
                'mom_mean': mom_mean,
                'mom_std': mom_std,
                'mom_min': mom_min,
                'mom_max': mom_max
            }
        }
        
        with open(save_path, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"[CONSTRAINT_VIZ] Averaged constraint data saved to: {save_path}")
        print("[CONSTRAINT_VIZ] Summary statistics:")
        print(
            f"  Hamiltonian: mean={save_data['statistics']['ham_mean']:.2e}, "
            f"std={save_data['statistics']['ham_std']:.2e}, "
            f"min={save_data['statistics']['ham_min']:.2e}, "
            f"max={save_data['statistics']['ham_max']:.2e}"
        )
        print(
            f"  Momentum:    mean={save_data['statistics']['mom_mean']:.2e}, "
            f"std={save_data['statistics']['mom_std']:.2e}, "
            f"min={save_data['statistics']['mom_min']:.2e}, "
            f"max={save_data['statistics']['mom_max']:.2e}"
        )


def visualize_averaged_constraint_space(
    dataset: torch.Tensor,
    oneoverdx: float,
    output_dir: str = "constraint_visualization",
    neighbor_map: dict[int, dict[str, int | None]] | None = None,
) -> None:
    """Main entry point to visualize averaged constraint-space distributions.

    Args:
        dataset: Tensor of shape (N, 25, D, H, W).
        oneoverdx: Physical parameter 1/dx.
        output_dir: Output directory for saved figures and JSON.
        neighbor_map: Optional neighbor map for building halo patches from neighbor boxes.
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # If dataset is empty, skip visualization to avoid downstream errors
    try:
        num_boxes = len(dataset)
    except Exception:
        num_boxes = 0
    if num_boxes == 0:
        print(f"[WARNING] Constraint visualization skipped: dataset contains 0 boxes.")
        return

    # Check if dataset has required shape
    if dataset.shape[2:] != (22, 22, 22):
        if neighbor_map is None:
            raise ValueError("Dataset must have shape (N, 25, 22, 22, 22) or provide a neighbor map for building halo patches")
        else:
            print("[CONSTRAINT_VIZ] Building halo patches from neighbor boxes...")

    # Initialize visualizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    visualizer = ConstraintSpaceVisualizer(oneoverdx, device)
    
    # Compute averaged constraints
    constraint_data = visualizer.compute_averaged_constraints(dataset, neighbor_map=neighbor_map)
    # If no boxes were successfully processed, skip plotting and saving
    if not constraint_data or constraint_data.get('num_boxes', 0) == 0:
        print("[WARNING] Constraint visualization skipped: computed 0 boxes successfully.")
        return
    
    # Create 3D Hamiltonian constraint scatter
    fig_ham_3d = visualizer.create_3d_averaged_constraint_plot(
        constraint_data, 
        constraint_type='hamiltonian',
        save_path=os.path.join(output_dir, "hamiltonian_constraint_3d.html")
    )
    
    # Create 3D Momentum constraint scatter
    fig_mom_3d = visualizer.create_3d_averaged_constraint_plot(
        constraint_data,
        constraint_type='momentum',
        save_path=os.path.join(output_dir, "momentum_constraint_3d.html")
    )
    
    # Create interactive 2D plots
    fig_2d = visualizer.create_interactive_averaged_plot(
        constraint_data, 
        save_path=os.path.join(output_dir, "constraint_space_2d.html")
    )
    
    # Save averaged constraint data
    visualizer.save_averaged_constraint_data(
        constraint_data,
        save_path=os.path.join(output_dir, "constraint_data.json")
    )
    
    D, H, W = constraint_data['spatial_shape']
    print(f"\n[CONSTRAINT_VIZ] Visualization complete. Saved outputs to: {output_dir}")
    print(f"  - hamiltonian_constraint_3d.html: 3D average Hamiltonian constraint scatter")
    print(f"  - momentum_constraint_3d.html: 3D average Momentum constraint scatter")
    print(f"  - constraint_space_2d.html: 2D interactive averaged constraint plots")
    print(f"  - constraint_data.json: averaged constraint data")
    print(f"  Processed {constraint_data['num_boxes']} boxes with {D*H*W:,} voxels each")
    print(f"  Total computed values: {constraint_data['num_boxes'] * D*H*W:,}; averaged to {D*H*W:,} voxels")


def visualize_averaged_constraint_space_from_hdf5(
    filenamesX: str | List[str],
    oneoverdx: float,
    output_dir: str = "constraint_visualization",
    boxes_per_batch: int | None = None,
    box_indices: np.ndarray | torch.Tensor | None = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    constraint_data = compute_averaged_constraints_from_hdf5(
        filenamesX,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        boxes_per_batch=boxes_per_batch,
        box_indices=box_indices,
    )
    if not constraint_data or constraint_data.get("num_boxes", 0) == 0:
        print("[WARNING] Constraint visualization skipped: computed 0 boxes successfully.")
        return

    fig_ham_3d = ConstraintSpaceVisualizer(oneoverdx).create_3d_averaged_constraint_plot(
        constraint_data,
        constraint_type="hamiltonian",
        save_path=os.path.join(output_dir, "hamiltonian_constraint_3d.html"),
    )

    fig_mom_3d = ConstraintSpaceVisualizer(oneoverdx).create_3d_averaged_constraint_plot(
        constraint_data,
        constraint_type="momentum",
        save_path=os.path.join(output_dir, "momentum_constraint_3d.html"),
    )

    fig_2d = ConstraintSpaceVisualizer(oneoverdx).create_interactive_averaged_plot(
        constraint_data,
        save_path=os.path.join(output_dir, "constraint_space_2d.html"),
    )

    ConstraintSpaceVisualizer(oneoverdx).save_averaged_constraint_data(
        constraint_data,
        save_path=os.path.join(output_dir, "constraint_data.json"),
    )

    D, H, W = constraint_data["spatial_shape"]
    print(f"\n[CONSTRAINT_VIZ] Visualization complete. Saved outputs to: {output_dir}")
    print(f"  - hamiltonian_constraint_3d.html: 3D average Hamiltonian constraint scatter")
    print(f"  - momentum_constraint_3d.html: 3D average Momentum constraint scatter")
    print(f"  - constraint_space_2d.html: 2D interactive averaged constraint plots")
    print(f"  - constraint_data.json: averaged constraint data")
    print(f"  Processed {constraint_data['num_boxes']} boxes with {D*H*W:,} voxels each")
    print(f"  Total computed values: {constraint_data['num_boxes'] * D*H*W:,}; averaged to {D*H*W:,} voxels")


# Backward-compatible wrapper for older call sites
def visualize_constraint_space(
    dataset: torch.Tensor | str | List[str],
    oneoverdx: float,
    output_dir: str = "constraint_visualization",
    max_boxes: int = 10,
    boxes_per_batch: int | None = None,
    box_indices: np.ndarray | torch.Tensor | None = None,
    neighbor_map: dict[int, dict[str, int | None]] | None = None,
) -> None:
    """Legacy API wrapper that forwards to averaged constraint visualization.

    If ``dataset`` is a string or list of HDF5 paths, constraints are computed
    using neighbor-halo reconstruction from the HDF5 files.
    """
    print("[CONSTRAINT_VIZ] Using averaged constraint-space visualization API...")
    if isinstance(dataset, str) or (
        isinstance(dataset, (list, tuple))
        and all(isinstance(p, (str, os.PathLike)) for p in dataset)
    ):
        visualize_averaged_constraint_space_from_hdf5(
            dataset,
            oneoverdx=oneoverdx,
            output_dir=output_dir,
            boxes_per_batch=boxes_per_batch,
            box_indices=box_indices,
        )
    else:
        visualize_averaged_constraint_space(dataset, oneoverdx, output_dir, neighbor_map=neighbor_map)