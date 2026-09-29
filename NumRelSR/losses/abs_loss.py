import torch
import torch.nn as nn


def _charbonnier(x: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.sqrt(x * x + eps * eps) - eps


class AbsoluteImprovementLoss(nn.Module):
    def forward(self, loss_obj, ham: torch.Tensor, mom: torch.Tensor) -> torch.Tensor:
        ham_loss, mom_norm_loss = _compute_abs_terms_separate(loss_obj, ham, mom)

        omega_adaptive = float(getattr(loss_obj, "mom_abs_weight", 1.0))
        return ham_loss + omega_adaptive * mom_norm_loss

    def compute_terms_separate(
            self,
            loss_obj,
            ham: torch.Tensor,
            mom: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _compute_abs_terms_separate(loss_obj, ham, mom)


def _compute_abs_terms_separate(loss_obj, ham: torch.Tensor, mom: torch.Tensor):
    mom_norm = torch.linalg.norm(mom, dim=-1)

    abs_scale_h = getattr(loss_obj, "abs_scale_h", None)
    abs_scale_m = getattr(loss_obj, "abs_scale_m", None)
    S_h = float(abs_scale_h) if abs_scale_h is not None and float(abs_scale_h) > 0.0 else 1.0
    S_m = float(abs_scale_m) if abs_scale_m is not None and float(abs_scale_m) > 0.0 else 1.0
    eps = float(getattr(loss_obj, "constraint_charbonnier_eps", 1e-8))

    if ham.numel() == 0:
        ham_loss = ham.new_tensor(0.0)
    else:
        ham_scaled = ham / S_h
        ham_loss = torch.mean(_charbonnier(ham_scaled, eps))

    if mom_norm.numel() == 0:
        mom_loss = mom_norm.new_tensor(0.0)
    else:
        mom_scaled = mom_norm / S_m
        mom_loss = torch.mean(_charbonnier(mom_scaled, eps))

    return ham_loss, mom_loss
