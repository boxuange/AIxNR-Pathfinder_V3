import torch
import torch.nn as nn
from typing import Optional
from NumRelSR.utils import crop_data_to_physical_region


def _charbonnier(x: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.sqrt(x * x + eps * eps) - eps


class DataLoss(nn.Module):
    def forward(
            self,
            loss_obj,
            output_perm: torch.Tensor,
            target_perm: torch.Tensor,
            constraint_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        output_phys = crop_data_to_physical_region(output_perm)
        target_phys = crop_data_to_physical_region(target_perm.to(output_perm.dtype))

        train_idx = getattr(loss_obj, "train_channel_indices", None)
        if train_idx is not None:
            train_idx = [int(i) for i in train_idx]
            if len(train_idx) == 0:
                return output_perm.new_tensor(0.0)
            output_phys = output_phys[..., train_idx]
            target_phys = target_phys[..., train_idx]

        diff = output_phys - target_phys
        eps = float(getattr(loss_obj, "data_charbonnier_eps", 1e-8))
        penalty = _charbonnier(diff, eps)

        if constraint_mask is None:
            return torch.mean(penalty)

        mask = constraint_mask.to(device=penalty.device, dtype=torch.bool)
        if mask.dim() == 3:
            mask = mask.unsqueeze(0)
        if mask.dim() != 4:
            raise ValueError(f"constraint_mask must have dim 3 or 4, got dim={mask.dim()}")
        if mask.shape[0] == 1 and penalty.shape[0] > 1:
            mask = mask.expand(penalty.shape[0], -1, -1, -1)
        if mask.shape[:4] != penalty.shape[:4]:
            raise ValueError(
                f"constraint_mask shape {tuple(mask.shape)} does not match physical data shape {tuple(penalty.shape[:4])}"
            )

        # Keep the normalization on-device.  If the mask is empty the masked
        # numerator is zero and clamp_min makes the result exactly zero,
        # without a synchronising ``mask.sum().item()``.
        mask_f = mask.unsqueeze(-1).to(penalty.dtype)
        penalty = penalty * mask_f
        valid_points = mask.to(dtype=penalty.dtype).sum()
        denom = torch.clamp_min(valid_points, 1.0) * float(penalty.shape[-1])
        return penalty.sum() / denom
