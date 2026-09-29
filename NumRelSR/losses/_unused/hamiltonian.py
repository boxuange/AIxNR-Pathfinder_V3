"""Hamiltonian constraint loss.

This module provides a simple loss that minimizes the squared Hamiltonian
constraint derived from the CCZ4/GR formulation. It also reports basic
statistics for monitoring (min/max of |Ham| and ||Mom||).
"""

import torch
from gr_core.GeneralRelativity_IC.Utils import TensorDict, cut_ghosts, keys
from gr_core.GeneralRelativity_IC.FourthOrderDerivatives import diff1, diff2
from gr_core.GeneralRelativity_IC.TensorAlgebra import compute_christoffel
from gr_core.GeneralRelativity_IC.Constraints import constraint_equations

class Hamiltonian_loss:
    def __init__(self, oneoverdx: float):
        """Args:
        oneoverdx: inverse grid spacing used for finite differences.
        """
        self.oneoverdx = oneoverdx

    def __call__(
        self, output: torch.Tensor, dummy: torch.Tensor = torch.tensor([], dtype=torch.double)
    ) -> torch.Tensor:
        """Compute Hamiltonian loss and monitoring stats.

        Args:
            output: prediction tensor of shape (B, C, D, H, W)
            dummy: unused, kept for API compatibility

        Returns:
            tuple: (loss, ham_max, mom_max, ham_min, mom_min)
        """
        output = output.permute(0, 2, 3, 4, 1)
        dataXcut = cut_ghosts(output)
        vars = TensorDict(dataXcut, keys)
        d1 = TensorDict(diff1(output, self.oneoverdx), keys)
        d2 = TensorDict(diff2(output, self.oneoverdx**2), keys)
        h_UU = torch.inverse(vars['h'])
        chris = compute_christoffel(d1['h'], h_UU)
        out = constraint_equations(vars, d1, d2, h_UU, chris)
        loss = torch.mean(out["Ham"] * out["Ham"])
        
        # Monitoring: report max/min of |Ham| and ||Mom|| (L2 per voxel).
        ham_max = torch.max(torch.abs(out["Ham"]))
        # Momentum constraint L2 norm per spatial point
        mom_norm = torch.linalg.norm(out["Mom"], dim=-1)
        # Compute L2 norm for each spatial point
        mom_max = torch.max(mom_norm)
        ham_min = torch.min(torch.abs(out["Ham"]))
        mom_min = torch.min(mom_norm)
        
        return loss, ham_max, mom_max, ham_min, mom_min 