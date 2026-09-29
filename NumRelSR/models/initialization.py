"""Weight initialization utilities for 3D CNN models.

Includes several strategies (He/Xavier/Kaiming/Orthogonal/Conservative) and a
helper to collect initialization statistics for diagnostics.
"""

import torch
import torch.nn as nn
import math
from typing import Optional, Dict, Any


class ModelInitializer:
    """Initializer collection providing multiple strategies for Conv3d."""
    
    @staticmethod
    def he_initialization(model: nn.Module, output_layer_zero_init: bool = True) -> None:
        """Apply He initialization to Conv3d layers.

        Args:
            model: model to initialize
            output_layer_zero_init: zero-initialize tail/output layers
        """
        for name, module in model.named_modules():
            # Skip convs inside interpolation module
            if 'interpolation' in name:
                continue
                
            if isinstance(module, nn.Conv3d):
                n_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1] * module.kernel_size[2]
                std = math.sqrt(2.0 / n_in)
                
                if output_layer_zero_init and 'tail' in name:
                    nn.init.zeros_(module.weight)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    @staticmethod
    def xavier_initialization(model: nn.Module, output_layer_zero_init: bool = True) -> None:
        """Apply Xavier initialization to Conv3d layers.

        Args:
            model: model to initialize
            output_layer_zero_init: zero-initialize tail/output layers
        """
        for name, module in model.named_modules():
            # Skip convs inside interpolation module
            if 'interpolation' in name:
                continue
                
            if isinstance(module, nn.Conv3d):
                n_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1] * module.kernel_size[2]
                n_out = module.out_channels * module.kernel_size[0] * module.kernel_size[1] * module.kernel_size[2]
                # Standard deviation for Xavier-style normal initialization
                std = math.sqrt(2.0 / (n_in + n_out))
                
                if output_layer_zero_init and 'tail' in name:
                    nn.init.zeros_(module.weight)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    @staticmethod
    def kaiming_initialization(model: nn.Module, mode: str = 'fan_out', 
                              nonlinearity: str = 'relu', output_layer_zero_init: bool = True) -> None:
        """Apply Kaiming initialization to Conv3d layers.

        Args:
            model: model to initialize
            mode: 'fan_in' or 'fan_out'
            nonlinearity: activation type (e.g., 'relu')
            output_layer_zero_init: zero-initialize tail/output layers
        """
        for name, module in model.named_modules():
            # Skip convs inside interpolation module
            if 'interpolation' in name:
                continue
                
            if isinstance(module, nn.Conv3d):
                if output_layer_zero_init and 'tail' in name:
                    nn.init.zeros_(module.weight)
                else:
                    nn.init.kaiming_normal_(module.weight, mode=mode, nonlinearity=nonlinearity)
                
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    @staticmethod
    def orthogonal_initialization(model: nn.Module, gain: float = 1.0, 
                                output_layer_zero_init: bool = True) -> None:
        """Apply orthogonal initialization to Conv3d layers.

        Args:
            model: model to initialize
            gain: gain factor
            output_layer_zero_init: zero-initialize tail/output layers
        """
        for name, module in model.named_modules():
            # Skip convs inside interpolation module
            if 'interpolation' in name:
                continue
                
            if isinstance(module, nn.Conv3d):
                if output_layer_zero_init and 'tail' in name:
                    nn.init.zeros_(module.weight)
                else:
                    nn.init.orthogonal_(module.weight, gain=gain)
                
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    @staticmethod
    def conservative_initialization(model: nn.Module, scale_factor: float = 0.1, 
                                  output_layer_zero_init: bool = True) -> None:
        """Apply conservative (small-variance) initialization to Conv3d.

        Args:
            model: model to initialize
            scale_factor: multiplier applied to He std
            output_layer_zero_init: zero-initialize tail/output layers
        """
        for name, module in model.named_modules():
            # Skip convs inside interpolation module
            if 'interpolation' in name:
                continue
                
            if isinstance(module, nn.Conv3d):
                n_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1] * module.kernel_size[2]
                base_std = math.sqrt(2.0 / n_in)
                
                if output_layer_zero_init and 'tail' in name:
                    nn.init.zeros_(module.weight)
                else:
                    std = base_std * scale_factor
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    @staticmethod
    def get_initialization_stats(model: nn.Module) -> Dict[str, Any]:
        """Collect summary statistics of Conv3d weights.

        Args:
            model: model to summarize

        Returns:
            Dict with per-layer and global statistics.
        """
        stats = {
            'total_params': 0,
            'layers': {},
            'global_mean': 0.0,
            'global_std': 0.0,
            'global_min': 0.0,
            'global_max': 0.0
        }
        
        all_weights = []
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv3d):
                weights = module.weight.data.flatten().cpu().numpy()
                all_weights.extend(weights)
                
                stats['layers'][name] = {
                    'mean': float(weights.mean()),
                    'std': float(weights.std()),
                    'min': float(weights.min()),
                    'max': float(weights.max()),
                    'num_params': len(weights)
                }
                stats['total_params'] += len(weights)
        
        if all_weights:
            all_weights = torch.tensor(all_weights)
            stats['global_mean'] = float(all_weights.mean())
            stats['global_std'] = float(all_weights.std())
            stats['global_min'] = float(all_weights.min())
            stats['global_max'] = float(all_weights.max())
        
        return stats
    

def initialize_model(model: nn.Module, method: str = 'he', **kwargs) -> nn.Module:
    """Convenience function to apply a chosen initialization method.

    Args:
        model: model to initialize
        method: one of {'he','xavier','kaiming','orthogonal','conservative'}
        **kwargs: forwarded to the underlying initializer
    """
    initializer = ModelInitializer()
    
    if method == 'he':
        initializer.he_initialization(model, **kwargs)
    elif method == 'xavier':
        initializer.xavier_initialization(model, **kwargs)
    elif method == 'kaiming':
        initializer.kaiming_initialization(model, **kwargs)
    elif method == 'orthogonal':
        initializer.orthogonal_initialization(model, **kwargs)
    elif method == 'conservative':
        initializer.conservative_initialization(model, **kwargs)
    else:
        raise ValueError(f"Unknown initialization method: {method}")

    return model