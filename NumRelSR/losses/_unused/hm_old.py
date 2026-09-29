
"""Losses for Hamiltonian and Momentum constraints.

This module implements a composite loss that combines the Hamiltonian constraint
and the Momentum constraint from Numerical Relativity. It supports several
weighting strategies to balance the two terms during training:

- 'logscale_manual': use precomputed fixed reference scales and adaptive weight
- 'logscale_dynamic': track running statistics (EMA of log-RMS) to adapt scales
- 'uncertainty': learn per-term homoscedastic uncertainties (Kendall et al.)

All computations assume input tensors are laid out as (B, C, D, H, W) before
being internally rearranged to (B, D, H, W, C) for geometry/constraint ops.
"""

import torch
import numpy as np
import math
from typing import Optional, Dict, Any
from gr_core.GeneralRelativity_IC.Utils import TensorDict, cut_ghosts, keys
from gr_core.GeneralRelativity_IC.FourthOrderDerivatives import diff1, diff2
from gr_core.GeneralRelativity_IC.TensorAlgebra import compute_christoffel
from gr_core.GeneralRelativity_IC.Constraints import constraint_equations
import json
import torch.nn as nn

class Hamiltonian_and_momentum_loss(nn.Module):
    """
    Composite loss for Hamiltonian and Momentum constraints.

    Supported modes:
    - 'logscale_manual': use user-provided references (or init_data-derived)
    - 'logscale_dynamic': update references via an EMA of per-batch log-RMS
    - 'uncertainty': learnable log-sigmas for homoscedastic uncertainty
    """
    
    def __init__(self, oneoverdx: float,
                 precision: torch.dtype = torch.float64,
                 ham_ref: Optional[float] = None,
                 mom_ref: Optional[float] = None,
                 adaptive_weight: Optional[float] = None,
                 init_data: Optional[list] = None,
                 mode: str = 'logscale_manual',
                 mu: float = 1.0,
                 alpha: float = 0.01,
                 tail_fraction: Optional[float] = None,
                 tail_weight: float = 0.1):
        super().__init__()
        self.oneoverdx = oneoverdx
        self.precision = precision
        self.mode = mode
        self.mu = mu
        self.alpha = alpha
        self.tail_fraction = tail_fraction
        self.tail_weight = tail_weight
        
        # Flag indicating whether reference scales/weights have been set up.
        self.initialized = False
        
        # Manual reference scales / weight (if provided by the user).
        self.ham_scale = ham_ref
        self.mom_scale = mom_ref
        self.manual_adaptive_weight = adaptive_weight
        
        # Dynamic log-scale parameters.
        self.ham_log_mean = None
        self.mom_log_mean = None
        
        # Parameters for uncertainty weighting mode.
        if mode == 'uncertainty':
            self.log_sigma_ham = nn.Parameter(torch.tensor([0.0], requires_grad=True))
            self.log_sigma_mom = nn.Parameter(torch.tensor([0.0], requires_grad=True))
        else:
            self.log_sigma_ham = nn.Parameter(torch.zeros(1, requires_grad=True))
            self.log_sigma_mom = nn.Parameter(torch.zeros(1, requires_grad=True))
        
        self.uncertainty_weight = None
        
        # Initialize scales/weights from optional init_data.
        self._initialize_weights(init_data)
        
        # Validate initialization status.
        self._validate_initialization()
        
        # Cache last forward pass metrics for reuse in training loop.
        self.last_metrics = None
    
    def _initialize_weights(self, init_data: Optional[list]) -> None:
        """Initialize per-term scales/weights from optional init batches.

        When provided, ``init_data`` should be an iterable of (B, C, D, H, W)
        tensors sampled from the training distribution. We compute RMS of each
        constraint to estimate log-scale references and the manual adaptive
        weight. Momentum is treated using its L2 norm per spatial point.
        """
        if self.ham_scale is not None and self.mom_scale is not None:
            # Use user-provided references.
            self.initialized = True
            return
        
        if init_data is None:
            return
        
        # Compute weights from initialization data.
        ham_rms_list = []
        mom_rms_list = []
        
        for batch in init_data:
            output = batch.to(self.precision)
            output = output.permute(0, 2, 3, 4, 1)
            dataXcut = cut_ghosts(output)
            vars = TensorDict(dataXcut, keys)
            d1 = TensorDict(diff1(output, self.oneoverdx), keys)
            d2 = TensorDict(diff2(output, self.oneoverdx**2), keys)
            h_UU = torch.inverse(vars['h'])
            chris = compute_christoffel(d1['h'], h_UU)
            constraints = constraint_equations(vars, d1, d2, h_UU, chris)
            ham = constraints["Ham"]
            mom = constraints["Mom"]
            
            # Compute RMS.
            ham_rms = torch.sqrt(torch.mean(ham**2)).item()
            # Fix: compute L2 norm of Momentum constraint per spatial point.
            mom_norm = torch.linalg.norm(mom, dim=-1)  # Compute L2 norm per spatial point.
            mom_rms = torch.sqrt(torch.mean(mom_norm**2)).item()
            ham_rms_list.append(ham_rms)
            mom_rms_list.append(mom_rms)
        
        # Compute log-scale mode weights.
        self.ham_log_mean = float(np.median(np.log(np.clip(ham_rms_list, 1e-30, 1e30))))
        self.mom_log_mean = float(np.median(np.log(np.clip(mom_rms_list, 1e-30, 1e30))))
        self.ham_scale = math.exp(self.ham_log_mean)
        self.mom_scale = math.exp(self.mom_log_mean)
        self.manual_adaptive_weight = math.exp(self.mu * (self.ham_log_mean - self.mom_log_mean))
        
        # Compute uncertainty mode weights.
        ham_geometric_median = np.median(ham_rms_list)
        mom_geometric_median = np.median(mom_rms_list)
        self.uncertainty_weight = ham_geometric_median / (mom_geometric_median + 1e-30)
        
        self.initialized = True
    
    def _validate_initialization(self) -> None:
        """Validate proper initialization given the selected mode.

        For logscale modes we require either explicit references or init_data.
        For uncertainty mode we ensure learnable log-sigmas exist.
        """
        if not self.initialized:
            if self.mode in ['logscale_manual', 'logscale_dynamic']:
                raise RuntimeError(
                    f"Loss function not properly initialized for mode '{self.mode}'. "
                    "Please provide either 'ham_ref' and 'mom_ref' parameters, "
                    "or 'init_data' for automatic initialization."
                )
            elif self.mode == 'uncertainty':
                # Uncertainty mode can use default weights if not precomputed.
                if self.uncertainty_weight is None:
                    self.uncertainty_weight = 1.0
                # Ensure parameters are on the correct device.
                if not hasattr(self, 'log_sigma_ham') or self.log_sigma_ham is None:
                    self.log_sigma_ham = nn.Parameter(torch.tensor([0.0], requires_grad=True))
                if not hasattr(self, 'log_sigma_mom') or self.log_sigma_mom is None:
                    self.log_sigma_mom = nn.Parameter(torch.tensor([0.0], requires_grad=True))
                self.initialized = True
            else:
                raise RuntimeError(f"Unknown loss mode: {self.mode}")

    def forward(self, output: torch.Tensor, target: torch.Tensor = torch.tensor([], dtype=torch.double), physics_weight: float = 1.0) -> tuple:
        """Compute the composite loss and basic statistics.

        Args:
            output: network prediction, shape (B, C, D, H, W)
            target: not directly used by this loss; kept for unified API
            physics_weight: global multiplier for curriculum/annealing

        Returns:
            tuple: (loss, ham_max, mom_max, ham_min, mom_min)
        """
        output = output.to(self.precision)
        output = output.permute(0, 2, 3, 4, 1)
        dataXcut = cut_ghosts(output)
        vars = TensorDict(dataXcut, keys)
        d1 = TensorDict(diff1(output, self.oneoverdx), keys)
        d2 = TensorDict(diff2(output, self.oneoverdx**2), keys)
        h_UU = torch.inverse(vars['h'])
        chris = compute_christoffel(d1['h'], h_UU)
        constraints = constraint_equations(vars, d1, d2, h_UU, chris)
        ham = constraints["Ham"]
        mom = constraints["Mom"]
        
        # Compute statistics - consistent with SuperResolution_IC_newLoss/losses.py.
        with torch.no_grad():
            ham_abs = torch.abs(ham).double()
            # Fix: compute L2 norm of Momentum constraint per spatial point.
            mom_norm = torch.linalg.norm(mom, dim=-1).double()  # Compute L2 norm per spatial point.
            ham_rms = torch.sqrt(torch.mean(ham_abs**2) + 1e-30).item()
            mom_rms = torch.sqrt(torch.mean(mom_norm**2) + 1e-30).item()
            ham_max = torch.max(ham_abs)
            mom_max = torch.max(mom_norm)  # Use L2 norm maximum.
            ham_min = torch.min(ham_abs)
            mom_min = torch.min(mom_norm)  # Use L2 norm minimum.

            # Cache metrics for monitoring (on CPU).
            ham_log = torch.log10(ham_abs + 1e-30).detach().cpu().reshape(-1)
            mom_log = torch.log10(mom_norm + 1e-30).detach().cpu().reshape(-1)
            self.last_metrics = {
                "ham_l2_rms": ham_rms,
                "mom_l2_rms": mom_rms,
                "ham_log_flat": ham_log,
                "mom_log_flat": mom_log,
                "ham_max": ham_max.item(),
                "ham_min": ham_min.item(),
                "mom_max": mom_max.item(),
                "mom_min": mom_min.item(),
            }
        
        ham_rms = max(min(ham_rms, 1e30), 1e-30)
        mom_rms = max(min(mom_rms, 1e30), 1e-30)
        
        # Compute loss based on mode.
        if self.mode == 'logscale_manual':
            loss = self._compute_logscale_manual_loss(ham, mom)
        elif self.mode == 'logscale_dynamic':
            loss = self._compute_logscale_dynamic_loss(ham, mom, ham_rms, mom_rms)
        elif self.mode == 'uncertainty':
            loss = self._compute_uncertainty_loss(ham, mom)
        else:
            raise ValueError(f"Unknown loss mode: {self.mode}")
        
        # Apply physics weight.
        loss = loss * physics_weight
        
        return loss, ham_max, mom_max, ham_min, mom_min
    
    def _compute_tail_loss(self, tensor: torch.Tensor, is_momentum: bool, ref_scale: Optional[float]) -> torch.Tensor:
        if self.tail_fraction is None or self.tail_fraction <= 0.0:
            return tensor.new_tensor(0.0)
        if is_momentum:
            vals = torch.linalg.norm(tensor, dim=-1)
        else:
            vals = torch.abs(tensor)
        flat = vals.reshape(-1)
        if flat.numel() == 0:
            return tensor.new_tensor(0.0)
        k = int(flat.numel() * float(self.tail_fraction))
        if k <= 0:
            k = 1
        if k > flat.numel():
            k = flat.numel()
        topk_vals, _ = torch.topk(flat, k)
        tail_loss = torch.mean(topk_vals ** 2)
        if ref_scale is not None:
            tail_loss = tail_loss / (ref_scale + 1e-30)
        return tail_loss * float(self.tail_weight)
    
    def _compute_logscale_manual_loss(self, ham: torch.Tensor, mom: torch.Tensor) -> torch.Tensor:
        """Compute loss in manual logscale mode.

        Uses fixed references (ham_scale, mom_scale) and a fixed adaptive
        weight between terms. Falls back to unweighted sum if references are
        missing.
        """
        # Fix: compute L2 norm of Momentum constraint per spatial point.
        mom_norm = torch.linalg.norm(mom, dim=-1)  # Compute L2 norm per spatial point.
        
        if self.ham_scale is not None and self.mom_scale is not None and self.manual_adaptive_weight is not None:
            ham_loss = torch.mean(ham**2) / (self.ham_scale + 1e-30)
            mom_loss = torch.mean(mom_norm**2) / (self.mom_scale + 1e-30)
            ham_loss = ham_loss + self._compute_tail_loss(ham, is_momentum=False, ref_scale=self.ham_scale)
            mom_loss = mom_loss + self._compute_tail_loss(mom, is_momentum=True, ref_scale=self.mom_scale)
            return ham_loss + self.manual_adaptive_weight * mom_loss
        else:
            # Fallback: simple unscaled Ham/Mom sum when references are missing.
            ham_loss = torch.mean(ham**2)
            mom_loss = torch.mean(mom_norm**2)
            ham_loss = ham_loss + self._compute_tail_loss(ham, is_momentum=False, ref_scale=None)
            mom_loss = mom_loss + self._compute_tail_loss(mom, is_momentum=True, ref_scale=None)
            return ham_loss + mom_loss
    
    def _compute_logscale_dynamic_loss(self, ham: torch.Tensor, mom: torch.Tensor, 
                                     ham_rms: float, mom_rms: float) -> torch.Tensor:
        """Compute loss in dynamic logscale mode.

        Updates exponential moving averages of log-RMS to define references and
        an adaptive weight, providing automatic balancing as training evolves.
        """
        if self.ham_log_mean is None or self.mom_log_mean is None or np.isnan(self.ham_log_mean) or np.isnan(self.mom_log_mean):
            raise RuntimeError("Dynamic logscale loss not initialized properly!")
        
        ham_log = math.log(ham_rms)
        mom_log = math.log(mom_rms)

        # Update running statistics only when gradients are enabled (training mode).
        if torch.is_grad_enabled():
            self.ham_log_mean = (1 - self.alpha) * self.ham_log_mean + self.alpha * ham_log
            self.mom_log_mean = (1 - self.alpha) * self.mom_log_mean + self.alpha * mom_log
        
        ham_ref = math.exp(self.ham_log_mean)
        mom_ref = math.exp(self.mom_log_mean)
        adaptive_weight = math.exp(self.mu * (self.ham_log_mean - self.mom_log_mean))
        
        ham_loss = torch.mean(ham**2) / (ham_ref + 1e-30)
        # Momentum L2 norm per spatial point
        mom_norm = torch.linalg.norm(mom, dim=-1)
        mom_loss = torch.mean(mom_norm**2) / (mom_ref + 1e-30)
        ham_loss = ham_loss + self._compute_tail_loss(ham, is_momentum=False, ref_scale=ham_ref)
        mom_loss = mom_loss + self._compute_tail_loss(mom, is_momentum=True, ref_scale=mom_ref)
        return ham_loss + adaptive_weight * mom_loss
    
    def _compute_uncertainty_loss(self, ham: torch.Tensor, mom: torch.Tensor) -> torch.Tensor:
        """Compute uncertainty-weighted loss (homoscedastic).

        Learns per-term log-sigmas; the composite objective includes data terms
        scaled by the predicted variances and the log-variance penalties.
        """
        log_sigma_ham = self.log_sigma_ham.to(ham.device)
        log_sigma_mom = self.log_sigma_mom.to(mom.device)

        # Use precomputed uncertainty weight when available
        weight = self.uncertainty_weight if self.uncertainty_weight is not None else 1.0

        # Numerical stability improvements
        sigma_ham = torch.exp(log_sigma_ham)
        sigma_mom = torch.exp(log_sigma_mom)

        # Clamp sigma away from zero to avoid numerical issues
        sigma_ham = torch.clamp(sigma_ham, min=1e-6)
        sigma_mom = torch.clamp(sigma_mom, min=1e-6)

        # Use L2-based loss instead of geometric mean
        ham_loss = torch.mean(ham**2)
        # Momentum L2 norm per spatial point
        mom_norm = torch.linalg.norm(mom, dim=-1)
        mom_loss = torch.mean(mom_norm**2)
        ham_loss = ham_loss + self._compute_tail_loss(ham, is_momentum=False, ref_scale=None)
        mom_loss = mom_loss + self._compute_tail_loss(mom, is_momentum=True, ref_scale=None)
        
        loss = (
            ham_loss / (2 * sigma_ham**2)
            + weight * mom_loss / (2 * sigma_mom**2)
            + log_sigma_ham + log_sigma_mom
        )
        return loss

    def get_current_metrics(self) -> Dict[str, Any]:
        """Return current loss scaling metrics for logging/inspection."""
        if self.mode == 'logscale_manual':
            ham_scale = self.ham_scale if self.ham_scale is not None and not np.isnan(self.ham_scale) else 0.0
            mom_scale = self.mom_scale if self.mom_scale is not None and not np.isnan(self.mom_scale) else 0.0
            adaptive_weight = self.manual_adaptive_weight if self.manual_adaptive_weight is not None and not np.isnan(self.manual_adaptive_weight) else 0.0
            return {
                "ham_scale": ham_scale,
                "mom_scale": mom_scale,
                "adaptive_weight": adaptive_weight,
                "mode": self.mode
            }
        elif self.mode == 'logscale_dynamic':
            ham_scale = math.exp(self.ham_log_mean) if self.ham_log_mean is not None and not np.isnan(self.ham_log_mean) else 0.0
            mom_scale = math.exp(self.mom_log_mean) if self.mom_log_mean is not None and not np.isnan(self.mom_log_mean) else 0.0
            adaptive_weight = math.exp(self.mu * (self.ham_log_mean - self.mom_log_mean)) if (self.ham_log_mean is not None and self.mom_log_mean is not None and 
                                                                                              not np.isnan(self.ham_log_mean) and not np.isnan(self.mom_log_mean)) else 0.0
            return {
                "ham_scale": ham_scale,
                "mom_scale": mom_scale,
                "adaptive_weight": adaptive_weight,
                "mode": self.mode
            }
        elif self.mode == 'uncertainty':
            return {
                "log_sigma_ham": self.log_sigma_ham.item(),
                "log_sigma_mom": self.log_sigma_mom.item(),
                "sigma_ham": torch.exp(self.log_sigma_ham).item(),
                "sigma_mom": torch.exp(self.log_sigma_mom).item(),
                "uncertainty_weight": self.uncertainty_weight if self.uncertainty_weight is not None else 1.0,
                "mode": self.mode
            }
        else:
            return {"mode": self.mode}

    @staticmethod
    def save_loss_weights(path: str, ham_ref: float, mom_ref: float, adaptive_weight: float) -> None:
        """Save loss weights to a JSON file."""
        with open(path, 'w') as f:
            json.dump({'ham_ref': ham_ref, 'mom_ref': mom_ref, 'adaptive_weight': adaptive_weight}, f)

    @staticmethod
    def load_loss_weights(path: str) -> tuple:
        """Load loss weights from a JSON file."""
        with open(path, 'r') as f:
            d = json.load(f)
        return d['ham_ref'], d['mom_ref'], d['adaptive_weight'] 
