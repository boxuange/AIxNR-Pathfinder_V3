"""Parameter distribution logging utilities.

Record and persist parameter and gradient distributions over training steps,
including per-layer statistics and global summaries.
"""

import torch
import numpy as np
import os
import json
import matplotlib.pyplot as plt
from typing import Dict, List, Any
import pandas as pd

class ParameterDistributionLogger:
    """Logger for model parameter/gradient distributions over time."""
    
    def __init__(self, save_dir: str, log_frequency: int = 10):
        """Initialize logger.

        Args:
            save_dir: directory to store artifacts
            log_frequency: record every N steps
        """
        self.save_dir = save_dir
        self.log_frequency = log_frequency
        self.para_distri_dir = os.path.join(save_dir, "ParaDistri")
        
        # Directory to store all parameter-distribution artifacts
        os.makedirs(self.para_distri_dir, exist_ok=True)
        
        # In-memory history of per-step statistics
        self.param_stats_history = []
        
    def log_parameter_distribution(self, model: torch.nn.Module, step: int, writer=None) -> Dict[str, Any]:
        """Record parameter and gradient distributions for a model.

        Args:
            model: model to log
            step: current global step
            writer: optional TensorBoard writer

        Returns:
            Dict of collected statistics.
        """
        param_stats = {
            'step': step,
            'parameters': {},
            'summary': {}
        }
        
        all_params = []
        all_grads = []
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                # Collect parameter values
                param_data = param.data.detach().cpu().flatten().numpy()
                all_params.extend(param_data)
                
                # Collect gradient values (if exist)
                if param.grad is not None:
                    grad_data = param.grad.detach().cpu().flatten().numpy()
                    all_grads.extend(grad_data)
                
                # Calculate statistics
                param_mean = float(np.mean(param_data))
                param_std = float(np.std(param_data))
                param_min = float(np.min(param_data))
                param_max = float(np.max(param_data))
                param_median = float(np.median(param_data))
                
                # Calculate percentiles
                param_q25 = float(np.percentile(param_data, 25))
                param_q75 = float(np.percentile(param_data, 75))
                
                # Calculate L2 norm
                param_l2_norm = float(np.linalg.norm(param_data))
                
                param_stats['parameters'][name] = {
                    'mean': param_mean,
                    'std': param_std,
                    'min': param_min,
                    'max': param_max,
                    'median': param_median,
                    'q25': param_q25,
                    'q75': param_q75,
                    'l2_norm': param_l2_norm,
                    'num_params': len(param_data)
                }
                
                # Add to TensorBoard
                if writer is not None:
                    writer.add_histogram(f"parameters/{name}", param_data, step)
                    writer.add_scalar(f"parameters/{name}_mean", param_mean, step)
                    writer.add_scalar(f"parameters/{name}_std", param_std, step)
                    writer.add_scalar(f"parameters/{name}_min", param_min, step)
                    writer.add_scalar(f"parameters/{name}_max", param_max, step)
                    writer.add_scalar(f"parameters/{name}_l2_norm", param_l2_norm, step)
                    
                    # If gradients exist, also log their distribution
                    if param.grad is not None:
                        writer.add_histogram(f"gradients/{name}", grad_data, step)
                        grad_mean = float(np.mean(grad_data))
                        grad_std = float(np.std(grad_data))
                        grad_norm = float(np.linalg.norm(grad_data))
                        writer.add_scalar(f"gradients/{name}_mean", grad_mean, step)
                        writer.add_scalar(f"gradients/{name}_std", grad_std, step)
                        writer.add_scalar(f"gradients/{name}_norm", grad_norm, step)
        
        # Global summaries across all parameters
        if all_params:
            all_params = np.array(all_params)
            param_stats['summary'] = {
                'global_mean': float(np.mean(all_params)),
                'global_std': float(np.std(all_params)),
                'global_min': float(np.min(all_params)),
                'global_max': float(np.max(all_params)),
                'global_median': float(np.median(all_params)),
                'total_params': len(all_params)
            }
            
            if writer is not None:
                writer.add_histogram("parameters/global_distribution", all_params, step)
                writer.add_scalar("parameters/global_mean", param_stats['summary']['global_mean'], step)
                writer.add_scalar("parameters/global_std", param_stats['summary']['global_std'], step)
                writer.add_scalar("parameters/global_min", param_stats['summary']['global_min'], step)
                writer.add_scalar("parameters/global_max", param_stats['summary']['global_max'], step)
        
        if all_grads:
            all_grads = np.array(all_grads)
            param_stats['summary']['grad_global_mean'] = float(np.mean(all_grads))
            param_stats['summary']['grad_global_std'] = float(np.std(all_grads))
            param_stats['summary']['grad_global_norm'] = float(np.linalg.norm(all_grads))
            
            if writer is not None:
                writer.add_histogram("gradients/global_distribution", all_grads, step)
                writer.add_scalar("gradients/global_mean", param_stats['summary']['grad_global_mean'], step)
                writer.add_scalar("gradients/global_std", param_stats['summary']['grad_global_std'], step)
                writer.add_scalar("gradients/global_norm", param_stats['summary']['grad_global_norm'], step)
        
        # Persist this step's statistics in memory
        self.param_stats_history.append(param_stats)
        
        # Save per-step stats to disk
        self._save_step_stats(param_stats, step)
        
        return param_stats
    
    def _save_step_stats(self, param_stats: Dict[str, Any], step: int):
        """Save per-step statistics to JSON file."""
        step_file = os.path.join(self.para_distri_dir, f"param_stats_step_{step:010d}.json")
        with open(step_file, 'w') as f:
            json.dump(param_stats, f, indent=2)
    
    def save_summary(self):
        """Save CSV summaries and plots for the entire logging history."""
        if not self.param_stats_history:
            return
        
        # Build a summary DataFrame over all recorded steps
        summary_data = []
        for stats in self.param_stats_history:
            row = {'step': stats['step']}
            row.update(stats['summary'])
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = os.path.join(self.para_distri_dir, "parameter_summary.csv")
        summary_df.to_csv(summary_file, index=False)
        
        # Save full history as JSON
        history_file = os.path.join(self.para_distri_dir, "parameter_history.json")
        with open(history_file, 'w') as f:
            json.dump(self.param_stats_history, f, indent=2)
        
        # Create summary plots for the entire logging history
        self._create_visualizations(summary_df)
    
    def _create_visualizations(self, summary_df: pd.DataFrame):
        """Create simple parameter distribution plots over steps."""
        if len(summary_df) < 2:
            return
        
        # Create figure with global parameter and gradient statistics
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Global parameter statistics
        axes[0, 0].plot(summary_df['step'], summary_df['global_mean'], label='Mean')
        axes[0, 0].plot(summary_df['step'], summary_df['global_std'], label='Std')
        axes[0, 0].set_title('Global Parameter Statistics')
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Global parameter range (min / max / median)
        axes[0, 1].plot(summary_df['step'], summary_df['global_min'], label='Min')
        axes[0, 1].plot(summary_df['step'], summary_df['global_max'], label='Max')
        axes[0, 1].plot(summary_df['step'], summary_df['global_median'], label='Median')
        axes[0, 1].set_title('Global Parameter Range')
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Value')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Gradient statistics, if gradients were recorded
        if 'grad_global_mean' in summary_df.columns:
            axes[1, 0].plot(summary_df['step'], summary_df['grad_global_mean'], label='Grad Mean')
            axes[1, 0].plot(summary_df['step'], summary_df['grad_global_std'], label='Grad Std')
            axes[1, 0].set_title('Global Gradient Statistics')
            axes[1, 0].set_xlabel('Step')
            axes[1, 0].set_ylabel('Value')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
            
            axes[1, 1].plot(summary_df['step'], summary_df['grad_global_norm'], label='Grad Norm')
            axes[1, 1].set_title('Global Gradient Norm')
            axes[1, 1].set_xlabel('Step')
            axes[1, 1].set_ylabel('Norm')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plot_file = os.path.join(self.para_distri_dir, "parameter_distribution_plots.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[INFO] Parameter distribution plots saved to: {plot_file}")
    
    def get_latest_stats(self) -> Dict[str, Any]:
        """Return last recorded statistics, if any."""
        if self.param_stats_history:
            return self.param_stats_history[-1]
        return {} 