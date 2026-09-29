import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_quantile(x: torch.Tensor, q: float, floor: float) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_tensor(floor)
    q = float(min(max(q, 0.0), 1.0))
    try:
        val = torch.quantile(x.detach().reshape(-1), q)
    except RuntimeError:
        flat = x.detach().reshape(-1)
        k = max(0, min(flat.numel() - 1, int(round(q * (flat.numel() - 1)))))
        val = flat.kthvalue(k + 1).values
    return torch.clamp(val, min=floor)


def _apply_weight_cap(
        w: torch.Tensor,
        mode: str,
        fixed_cap: float | None,
        quantile: float,
        floor: float = 1e-12,
        hard_max: float = 1e6,
) -> tuple[torch.Tensor, float | torch.Tensor | None]:
    mode = str(mode).strip().lower()
    cap_value = None

    if mode == "none":
        capped = w
    elif mode == "fixed":
        if fixed_cap is None:
            capped = w
        else:
            cap_value = max(float(fixed_cap), floor)
            capped = torch.clamp(w, max=cap_value)
    elif mode == "quantile":
        q = float(min(max(quantile, 0.0), 1.0))
        cap_t = _safe_quantile(w, q, floor)
        # Keep the quantile cap on-device.  Converting it with .item() on every
        # training batch serialises the CUDA stream even though the scalar is
        # needed only for diagnostics.
        cap_value = cap_t.detach()
        capped = torch.minimum(w, cap_t)
    else:
        raise ValueError(f"Unsupported rel_weight_cap_mode={mode!r}; expected 'none', 'fixed', or 'quantile'")

    capped = torch.clamp(capped, min=floor, max=hard_max)
    return capped, cap_value


class RelativeImprovementLoss(nn.Module):
    def forward(
            self,
            loss_obj,
            ham_pred: torch.Tensor,
            mom_pred: torch.Tensor,
            ham_true: torch.Tensor,
            mom_true: torch.Tensor,
    ) -> torch.Tensor:
        loss_h, loss_m = _compute_rel_terms_separate(
            loss_obj=loss_obj,
            ham_pred=ham_pred,
            mom_pred=mom_pred,
            ham_true=ham_true,
            mom_true=mom_true,
        )
        return loss_h + loss_obj.mom_improve_weight * loss_m

    def compute_terms_separate(
            self,
            loss_obj,
            ham_pred: torch.Tensor,
            mom_pred: torch.Tensor,
            ham_true: torch.Tensor,
            mom_true: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _compute_rel_terms_separate(
            loss_obj=loss_obj,
            ham_pred=ham_pred,
            mom_pred=mom_pred,
            ham_true=ham_true,
            mom_true=mom_true,
        )


def _compute_rel_terms_separate(
        loss_obj,
        ham_pred: torch.Tensor,
        mom_pred: torch.Tensor,
        ham_true: torch.Tensor,
        mom_true: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Robust relative-improvement terms in log-ratio space."""
    ham_pred_abs = torch.abs(ham_pred).double()
    ham_true_abs = torch.abs(ham_true).double()

    mom_pred_norm = torch.linalg.norm(mom_pred, dim=-1).double()
    mom_true_norm = torch.linalg.norm(mom_true, dim=-1).double()

    eps_floor = float(getattr(loss_obj, "eps_rms", 1e-30))
    eps_floor = max(eps_floor, 1e-30)
    eps_floor_t = ham_true_abs.new_tensor(eps_floor)

    q_h = float(getattr(loss_obj, "ham_rel_floor_quantile", 0.05))
    q_m = float(getattr(loss_obj, "mom_rel_floor_quantile", 0.05))

    eps_h_fixed = getattr(loss_obj, "eps_improve_h", None)
    eps_m_fixed = getattr(loss_obj, "eps_improve_m", None)

    if eps_h_fixed is None:
        eps_h = _safe_quantile(ham_true_abs, q_h, eps_floor)
    else:
        eps_h = torch.maximum(ham_true_abs.new_tensor(float(eps_h_fixed)), eps_floor_t)

    if eps_m_fixed is None:
        eps_m = _safe_quantile(mom_true_norm, q_m, eps_floor)
    else:
        eps_m = torch.maximum(mom_true_norm.new_tensor(float(eps_m_fixed)), eps_floor_t)

    ham_true_abs_safe = torch.maximum(ham_true_abs, eps_h)
    mom_true_norm_safe = torch.maximum(mom_true_norm, eps_m)

    alpha_h_val = float(getattr(loss_obj, "alpha_improve", 0.3))
    alpha_h_val = max(min(alpha_h_val, 1.0), 1e-8)
    alpha_h = ham_pred_abs.new_tensor(alpha_h_val)

    alpha_m_val = float(getattr(loss_obj, "mom_alpha_improve", alpha_h_val))
    alpha_m_val = max(min(alpha_m_val, 1.0), 1e-8)
    alpha_m = mom_pred_norm.new_tensor(alpha_m_val)

    v_h = torch.log(ham_pred_abs + eps_h) - torch.log(ham_true_abs_safe + eps_h) - torch.log(alpha_h)
    v_m = torch.log(mom_pred_norm + eps_m) - torch.log(mom_true_norm_safe + eps_m) - torch.log(alpha_m)

    penalty_h = F.softplus(v_h)
    penalty_m = F.softplus(v_m)

    ham_ref = float(getattr(loss_obj, "ham_rel_ref", 1e-4))
    mom_ref = float(getattr(loss_obj, "mom_rel_ref", 1e-6))
    ham_pow = float(getattr(loss_obj, "ham_rel_power", 2.0))
    mom_pow = float(getattr(loss_obj, "mom_rel_power", 2.0))

    ham_ref_t = torch.maximum(ham_true_abs_safe.new_tensor(ham_ref), eps_h)
    mom_ref_t = torch.maximum(mom_true_norm_safe.new_tensor(mom_ref), eps_m)

    base_w_h = torch.pow(torch.maximum(ham_true_abs_safe, ham_ref_t) / ham_ref_t, ham_pow)
    base_w_m = torch.pow(torch.maximum(mom_true_norm_safe, mom_ref_t) / mom_ref_t, mom_pow)

    gate_h = ham_true_abs / (ham_true_abs + eps_h)
    gate_m = mom_true_norm / (mom_true_norm + eps_m)

    w_h_raw = base_w_h * gate_h
    w_m_raw = base_w_m * gate_m

    cap_mode = str(getattr(loss_obj, "rel_weight_cap_mode", "none"))
    cap_q = float(getattr(loss_obj, "rel_weight_cap_quantile", 0.99))
    cap_h = getattr(loss_obj, "rel_weight_cap_h", None)
    cap_m = getattr(loss_obj, "rel_weight_cap_m", None)

    w_h, cap_h_used = _apply_weight_cap(w_h_raw, cap_mode, cap_h, cap_q)
    w_m, cap_m_used = _apply_weight_cap(w_m_raw, cap_mode, cap_m, cap_q)

    loss_h = torch.sum(w_h * (penalty_h ** 2)) / torch.clamp(w_h.sum(), min=1.0)
    loss_m = torch.sum(w_m * (penalty_m ** 2)) / torch.clamp(w_m.sum(), min=1.0)

    if getattr(loss_obj, "_collect_metrics_this_call", True):
        with torch.no_grad():
            if getattr(loss_obj, "last_metrics", None) is None:
                loss_obj.last_metrics = {}
            ham_true_log = torch.log10(ham_true_abs + 1e-30).detach().cpu().reshape(-1)
            mom_true_log = torch.log10(mom_true_norm + 1e-30).detach().cpu().reshape(-1)
            loss_obj.last_metrics.update(
                {
                    "ham_true_log_flat": ham_true_log,
                    "mom_true_log_flat": mom_true_log,
                    "rel_floor_h": float(eps_h.item()),
                    "rel_floor_m": float(eps_m.item()),
                    "rel_weight_cap_mode": cap_mode,
                    "rel_weight_cap_h_used": (
                        float(cap_h_used.item()) if torch.is_tensor(cap_h_used) else cap_h_used
                    ),
                    "rel_weight_cap_m_used": (
                        float(cap_m_used.item()) if torch.is_tensor(cap_m_used) else cap_m_used
                    ),
                }
            )

    return loss_h, loss_m
