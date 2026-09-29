"""Visualization utilities for 3D interpolation and summaries."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d import Axes3D
import json
import os

def visualize_3d_interpolation(input_tensor, output_tensor, folder_name, step=0, channel_idx=0):
    """Visualize 3D interpolation results.

    Args:
        input_tensor: (B, C, D, H, W)
        output_tensor: (B, C, D, H, W)
        folder_name: directory to save images
        step: current step index
        channel_idx: channel index to visualize
    """
    # Convert tensors to NumPy arrays for plotting
    input_np = input_tensor[0, channel_idx].detach().cpu().numpy()
    output_np = output_tensor[0, channel_idx].detach().cpu().numpy()
    
    print(f"[VISUALIZATION] Input shape: {input_np.shape}, Output shape: {output_np.shape}")
    
    # Create figure
    fig = plt.figure(figsize=(20, 10))
    
    # 1) 3D scatter for input
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    D, H, W = input_np.shape
    x, y, z = np.meshgrid(np.arange(W), np.arange(H), np.arange(D), indexing='ij')
    
    # Subsample points for visualization to avoid overly dense scatter
    stride = max(1, min(D, H, W) // 8)
    x_sub = x[::stride, ::stride, ::stride]
    y_sub = y[::stride, ::stride, ::stride]
    z_sub = z[::stride, ::stride, ::stride]
    values_sub = input_np[::stride, ::stride, ::stride]
    
    scatter1 = ax1.scatter(x_sub, y_sub, z_sub, c=values_sub.flatten(), 
                          cmap='viridis', s=20, alpha=0.7)
    ax1.set_title(f'Input 3D (Shape: {input_np.shape})')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    plt.colorbar(scatter1, ax=ax1)
    
    # 2) 3D scatter for output
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    D_out, H_out, W_out = output_np.shape
    x_out, y_out, z_out = np.meshgrid(np.arange(W_out), np.arange(H_out), np.arange(D_out), indexing='ij')
    
    # Subsample points for visualization
    stride_out = max(1, min(D_out, H_out, W_out) // 8)
    x_sub_out = x_out[::stride_out, ::stride_out, ::stride_out]
    y_sub_out = y_out[::stride_out, ::stride_out, ::stride_out]
    z_sub_out = z_out[::stride_out, ::stride_out, ::stride_out]
    values_sub_out = output_np[::stride_out, ::stride_out, ::stride_out]
    
    scatter2 = ax2.scatter(x_sub_out, y_sub_out, z_sub_out, c=values_sub_out.flatten(), 
                          cmap='viridis', s=20, alpha=0.7)
    ax2.set_title(f'Output 3D (Shape: {output_np.shape})')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    plt.colorbar(scatter2, ax=ax2)
    
    # 3) 2D slice (input, z=mid)
    ax3 = fig.add_subplot(2, 3, 3)
    mid_z = D // 2
    im3 = ax3.imshow(input_np[mid_z, :, :], cmap='viridis', aspect='auto')
    ax3.set_title(f'Input 2D Slice (z={mid_z})')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    plt.colorbar(im3, ax=ax3)
    
    # 4) 2D slice (output, z=mid)
    ax4 = fig.add_subplot(2, 3, 4)
    mid_z_out = D_out // 2
    im4 = ax4.imshow(output_np[mid_z_out, :, :], cmap='viridis', aspect='auto')
    ax4.set_title(f'Output 2D Slice (z={mid_z_out})')
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    plt.colorbar(im4, ax=ax4)
    
    # 5) 2D slice (input, y=mid)
    ax5 = fig.add_subplot(2, 3, 5)
    mid_y = H // 2
    im5 = ax5.imshow(input_np[:, mid_y, :], cmap='viridis', aspect='auto')
    ax5.set_title(f'Input 2D Slice (y={mid_y})')
    ax5.set_xlabel('X')
    ax5.set_ylabel('Z')
    plt.colorbar(im5, ax=ax5)
    
    # 6) 2D slice (output, y=mid)
    ax6 = fig.add_subplot(2, 3, 6)
    mid_y_out = H_out // 2
    im6 = ax6.imshow(output_np[:, mid_y_out, :], cmap='viridis', aspect='auto')
    ax6.set_title(f'Output 2D Slice (y={mid_y_out})')
    ax6.set_xlabel('X')
    ax6.set_ylabel('Z')
    plt.colorbar(im6, ax=ax6)
    
    plt.tight_layout()
    plt.savefig(f"{folder_name}/interpolation_3d_step_{step:04d}.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save numeric stats
    stats = {
        'input_shape': input_np.shape,
        'output_shape': output_np.shape,
        'input_min': float(input_np.min()),
        'input_max': float(input_np.max()),
        'input_mean': float(input_np.mean()),
        'input_std': float(input_np.std()),
        'output_min': float(output_np.min()),
        'output_max': float(output_np.max()),
        'output_mean': float(output_np.mean()),
        'output_std': float(output_np.std()),
        'step': step
    }
    
    # Persist stats JSON
    stats_file = f"{folder_name}/interpolation_stats_step_{step:04d}.json"
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"[VISUALIZATION] Saved 3D interpolation visualization to {folder_name}/interpolation_3d_step_{step:04d}.png")
    print(f"[VISUALIZATION] Input: {input_np.shape}, Output: {output_np.shape}")
    print(f"[VISUALIZATION] Input range: [{stats['input_min']:.4f}, {stats['input_max']:.4f}]")
    print(f"[VISUALIZATION] Output range: [{stats['output_min']:.4f}, {stats['output_max']:.4f}]")

def visualize_interpolation_comparison(input_tensor, output_tensor, folder_name, step=0):
    """Create a detailed before/after interpolation comparison plot."""
    # Visualize the first channel only
    input_np = input_tensor[0, 0].detach().cpu().numpy()
    output_np = output_tensor[0, 0].detach().cpu().numpy()
    
    # Create comparison figure with multiple slices and statistics
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Sample slices from input
    D, H, W = input_np.shape
    slices = [D//4, D//2, 3*D//4]
    
    for i, z_idx in enumerate(slices):
        im = axes[0, i].imshow(input_np[z_idx, :, :], cmap='viridis')
        axes[0, i].set_title(f'Input z={z_idx} (Shape: {input_np.shape})')
        axes[0, i].set_xlabel('X')
        axes[0, i].set_ylabel('Y')
        plt.colorbar(im, ax=axes[0, i])
    
    # Sample slices from output
    D_out, H_out, W_out = output_np.shape
    slices_out = [D_out//4, D_out//2, 3*D_out//4]
    
    for i, z_idx in enumerate(slices_out):
        im = axes[1, i].imshow(output_np[z_idx, :, :], cmap='viridis')
        axes[1, i].set_title(f'Output z={z_idx} (Shape: {output_np.shape})')
        axes[1, i].set_xlabel('X')
        axes[1, i].set_ylabel('Y')
        plt.colorbar(im, ax=axes[1, i])
    
    # Annotate stats
    axes[0, 3].text(0.1, 0.8, f'Input Stats:\nMin: {input_np.min():.4f}\nMax: {input_np.max():.4f}\nMean: {input_np.mean():.4f}\nStd: {input_np.std():.4f}', 
                   transform=axes[0, 3].transAxes, fontsize=12, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[0, 3].set_title('Input Statistics')
    axes[0, 3].axis('off')
    
    axes[1, 3].text(0.1, 0.8, f'Output Stats:\nMin: {output_np.min():.4f}\nMax: {output_np.max():.4f}\nMean: {output_np.mean():.4f}\nStd: {output_np.std():.4f}', 
                   transform=axes[1, 3].transAxes, fontsize=12, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    axes[1, 3].set_title('Output Statistics')
    axes[1, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{folder_name}/interpolation_comparison_step_{step:04d}.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[VISUALIZATION] Saved interpolation comparison to {folder_name}/interpolation_comparison_step_{step:04d}.png")

def create_interpolation_summary(folder_name):
    """Create an interpolation summary report over saved steps."""
    # Discover all stats files
    stats_files = [f for f in os.listdir(folder_name) if f.startswith('interpolation_stats_step_') and f.endswith('.json')]
    
    if not stats_files:
        print("[VISUALIZATION] No interpolation stats files found")
        return
    
    # Load stats
    all_stats = []
    for stats_file in sorted(stats_files):
        with open(os.path.join(folder_name, stats_file), 'r') as f:
            stats = json.load(f)
            all_stats.append(stats)
    
    # Build summary figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    steps = [stats['step'] for stats in all_stats]
    
    # Shape evolution
    input_shapes = [stats['input_shape'] for stats in all_stats]
    output_shapes = [stats['output_shape'] for stats in all_stats]
    
    axes[0, 0].plot(steps, [shape[0] for shape in input_shapes], 'o-', label='Input D', color='blue')
    axes[0, 0].plot(steps, [shape[0] for shape in output_shapes], 's-', label='Output D', color='red')
    axes[0, 0].set_title('Shape Evolution - Depth')
    axes[0, 0].set_xlabel('Step')
    axes[0, 0].set_ylabel('Size')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Value range evolution
    input_mins = [stats['input_min'] for stats in all_stats]
    input_maxs = [stats['input_max'] for stats in all_stats]
    output_mins = [stats['output_min'] for stats in all_stats]
    output_maxs = [stats['output_max'] for stats in all_stats]
    
    axes[0, 1].fill_between(steps, input_mins, input_maxs, alpha=0.3, label='Input Range', color='blue')
    axes[0, 1].fill_between(steps, output_mins, output_maxs, alpha=0.3, label='Output Range', color='red')
    axes[0, 1].set_title('Value Range Evolution')
    axes[0, 1].set_xlabel('Step')
    axes[0, 1].set_ylabel('Value')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Mean evolution
    input_means = [stats['input_mean'] for stats in all_stats]
    output_means = [stats['output_mean'] for stats in all_stats]
    
    axes[1, 0].plot(steps, input_means, 'o-', label='Input Mean', color='blue')
    axes[1, 0].plot(steps, output_means, 's-', label='Output Mean', color='red')
    axes[1, 0].set_title('Mean Value Evolution')
    axes[1, 0].set_xlabel('Step')
    axes[1, 0].set_ylabel('Mean')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Std evolution
    input_stds = [stats['input_std'] for stats in all_stats]
    output_stds = [stats['output_std'] for stats in all_stats]
    
    axes[1, 1].plot(steps, input_stds, 'o-', label='Input Std', color='blue')
    axes[1, 1].plot(steps, output_stds, 's-', label='Output Std', color='red')
    axes[1, 1].set_title('Standard Deviation Evolution')
    axes[1, 1].set_xlabel('Step')
    axes[1, 1].set_ylabel('Standard Deviation')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f"{folder_name}/interpolation_summary.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[VISUALIZATION] Saved interpolation summary to {folder_name}/interpolation_summary.png") 