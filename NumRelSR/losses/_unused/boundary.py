"""Constraint loss with an optional simple boundary condition term.

The boundary condition term ties the center voxel of the predicted volume to
the target, acting as a weak anchor. Statistics of constraints are returned for
monitoring. Momentum is measured via its pointwise L2 norm.
"""

import torch
import torch.nn as nn
from gr_core.GeneralRelativity_IC.Utils import TensorDict, cut_ghosts, keys
from gr_core.GeneralRelativity_IC.FourthOrderDerivatives import diff1, diff2
from gr_core.GeneralRelativity_IC.TensorAlgebra import compute_christoffel
from gr_core.GeneralRelativity_IC.Constraints import constraint_equations

class Hamiltonian_and_momentum_loss_boundary_condition:
    def __init__(self, oneoverdx: float):
        """Args:
        oneoverdx: inverse grid spacing used for finite differences.
        """
        self.oneoverdx = oneoverdx
        self.criterion = nn.MSELoss()

    def __call__(
        self, output: torch.Tensor, target: torch.Tensor = torch.tensor([], dtype=torch.double)
    ) -> torch.Tensor:
        """Compute constraint loss plus a simple boundary anchoring term.

        The anchor compares the central voxel in (D, H, W) between prediction
        and target to weakly stabilize predictions.
        """
        output = output.permute(0, 2, 3, 4, 1)
        D = output.size(2)
        middle_idx = D // 2
        dataXcut = cut_ghosts(output)
        vars = TensorDict(dataXcut, keys)
        d1 = TensorDict(diff1(output, self.oneoverdx), keys)
        d2 = TensorDict(diff2(output, self.oneoverdx**2), keys)
        h_UU = torch.inverse(vars['h'])
        chris = compute_christoffel(d1['h'], h_UU)
        out = constraint_equations(vars, d1, d2, h_UU, chris)
        
        # Constraint loss: average Ham^2 + Mom^2 over the (cut-ghost) region.
        loss = torch.mean(out["Ham"] * out["Ham"]) + torch.mean(out["Mom"] * out["Mom"])
        
        # Boundary term: anchor the center voxel when a non-empty target is
        # provided. This weakly ties the prediction to the target at the
        # central location.
        if target is not None and target.numel() > 0:
            # target shape: (batch, 25, D, H, W)
            # output shape: (batch, D, H, W, 25)
            input_middle_pixel = output[:, middle_idx, middle_idx, middle_idx, :]  # (batch, 25)
            target_middle_pixel = target[:, :, middle_idx, middle_idx, middle_idx]  # (batch, 25)
            loss += 10 * self.criterion(input_middle_pixel, target_middle_pixel)
        
        # Monitoring: use |Ham| and ||Mom|| (L2 per spatial point) for
        # min/max statistics.
        ham_max = torch.max(torch.abs(out["Ham"]))
        # Momentum constraint L2 norm per spatial point
        mom_norm = torch.linalg.norm(out["Mom"], dim=-1)  # Compute L2 norm per spatial point
        mom_max = torch.max(mom_norm)
        ham_min = torch.min(torch.abs(out["Ham"]))
        mom_min = torch.min(mom_norm)
        
        return loss, ham_max, mom_max, ham_min, mom_min 