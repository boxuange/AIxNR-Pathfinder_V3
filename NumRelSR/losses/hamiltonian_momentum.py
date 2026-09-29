"""Constraint-aware loss for Hamiltonian and Momentum constraints.

The active balanced objective compares four dimensionless diagnostics -- Hamiltonian
and Momentum L1/L2 ratios relative to the reference state -- and combines them with
a smooth maximum.  A weak data-fidelity anchor keeps the corrected state near the
reference state.  The historical relative/absolute objective is retained only for
backward compatibility.

All computations assume input tensors are laid out as (B, C, D, H, W) before
being internally rearranged to (B, D, H, W, C) for geometry/constraint ops.

To keep the handling of ghost cells and physical-region cropping consistent
across the codebase, all GR constraint computations are delegated to the
shared helper ``NumRelSR.utils.compute_constraints_physical_region``. This
loss class itself never calls ``constraint_equations`` directly and only sees
already-cropped physical-region tensors.
"""
import torch
from typing import Optional, Sequence

import numpy as np
import torch.nn as nn
from NumRelSR.utils import compute_constraints_physical_region, crop_data_to_physical_region
from NumRelSR.utils.gradient_normalization import gradient_balance_multipliers
from NumRelSR.utils.grad_bins_plot import plot_grad_bin_statistics
from .data_loss import DataLoss
from .rel_loss import RelativeImprovementLoss
from .abs_loss import AbsoluteImprovementLoss


def _stats_per_int_bin(log_vals: torch.Tensor, grads: torch.Tensor) -> dict[int, dict[str, float]]:
    """Compute per-integer-bin scalar gradient statistics.

    Args:
        log_vals: 1D tensor of log10(|value|) magnitudes.
        grads: 1D tensor of corresponding gradient magnitudes.

    Returns:
        Mapping from integer bin p to a dict with keys "min", "median",
        "mean", "max" giving scalar summaries over that bin.
    """
    result: dict[int, dict[str, float]] = {}
    if log_vals.numel() == 0 or grads.numel() == 0:
        return result
    min_int = int(torch.floor(log_vals.min()).item())
    max_int = int(torch.ceil(log_vals.max()).item())
    for p in range(min_int, max_int + 1):
        mask = (log_vals >= p) & (log_vals < p + 1)
        if mask.any():
            vals = grads[mask]
            result[p] = {
                "min": float(vals.min().item()),
                "median": float(vals.median().item()),
                "mean": float(vals.mean().item()),
                "max": float(vals.max().item()),
            }
    return result


class Hamiltonian_and_momentum_loss(nn.Module):
    """Improvement-mode composite loss for Hamiltonian and Momentum.

    This implementation only supports 'improvement' mode. Other historical
    modes (logscale/uncertainty) have been removed to keep the code focused
    and aligned with the current training setup.
    """

    def __init__(
            self,
            oneoverdx: float,
            precision: torch.dtype = torch.float64,
            constraint_compute_device: torch.device | str | None = None,
            constraint_return_device: torch.device | str | None = None,
            data_weight: float = 0.0,
            rel_weight: float = 1.0,
            abs_weight: float = 0.0,
            alpha_improve: float = 1e-2,
            mom_alpha_improve: float = 1e-1,
            mom_improve_weight: float = 1.0,
            mode: str = "improvement",
            use_grad_norm: bool = False,
            init_data: Optional[list] = None,
            u_exponent: float = 1.0,
            variable_set: str | None = None,
            scalar_mass: float = 1.0,
            G_Newton: float = 1.0,
            **extra: dict,
    ) -> None:
        super().__init__()

        if mode != "improvement":
            raise ValueError(f"Hamiltonian_and_momentum_loss now only supports mode='improvement', got mode={mode!r}")

        self.oneoverdx = oneoverdx
        self.precision = precision
        self.constraint_compute_device = constraint_compute_device
        self.constraint_return_device = constraint_return_device

        # Boson-star / matter settings
        self.variable_set = variable_set
        self.scalar_mass = float(scalar_mass)
        self.G_Newton = float(G_Newton)

        # Improvement-mode hyperparameters
        self.data_weight = float(data_weight)
        self.rel_weight = float(rel_weight)
        self.abs_weight = float(abs_weight)
        self.alpha_improve = float(alpha_improve)
        self.mom_alpha_improve = float(mom_alpha_improve)
        # Relative weighting between Hamiltonian and Momentum terms in improvement mode
        self.mom_improve_weight = float(mom_improve_weight)
        self.use_grad_norm = bool(use_grad_norm)

        # Active physics objective.  ``balanced_smoothmax`` is the simplified
        # objective used by the current training configuration.  ``legacy``
        # retains the older relative+absolute composite for reproducibility.
        objective = str(extra.get("constraint_objective", "legacy")).strip().lower()
        aliases = {
            "balanced": "balanced_smoothmax",
            "smoothmax": "balanced_smoothmax",
            "four_metric": "balanced_smoothmax",
            "four-metric": "balanced_smoothmax",
        }
        self.constraint_objective = aliases.get(objective, objective)
        if self.constraint_objective not in {"legacy", "balanced_smoothmax"}:
            raise ValueError(
                "constraint_objective must be 'legacy' or 'balanced_smoothmax', "
                f"got {self.constraint_objective!r}"
            )
        self.constraint_smoothmax_tau = float(extra.get("constraint_smoothmax_tau", 0.20))
        self.constraint_ratio_eps = float(extra.get("constraint_ratio_eps", 1e-30))
        if self.constraint_smoothmax_tau <= 0.0:
            raise ValueError(
                f"constraint_smoothmax_tau must be > 0, got {self.constraint_smoothmax_tau}"
            )
        if self.constraint_ratio_eps <= 0.0:
            raise ValueError(
                f"constraint_ratio_eps must be > 0, got {self.constraint_ratio_eps}"
            )

        # Bounded/smoothed gradient balancing.  It is only used by the legacy
        # objective.  The balanced smooth-max objective already performs
        # value-aware multi-objective weighting and intentionally bypasses
        # branch-wise GradNorm.
        # Bounded/smoothed gradient balancing.  The fixed physical coefficients
        # remain authoritative; GradNorm only supplies a limited multiplier
        # around unity.
        self.grad_norm_update_every = max(1, int(extra.get("grad_norm_update_every", 5)))
        self.grad_norm_alpha = float(extra.get("grad_norm_alpha", 0.5))
        self.grad_norm_multiplier_min = float(extra.get("grad_norm_multiplier_min", 0.5))
        self.grad_norm_multiplier_max = float(extra.get("grad_norm_multiplier_max", 2.0))
        self.grad_norm_ema_beta = float(extra.get("grad_norm_ema_beta", 0.95))
        if not (0.0 <= self.grad_norm_ema_beta < 1.0):
            raise ValueError(
                f"grad_norm_ema_beta must be in [0,1), got {self.grad_norm_ema_beta}"
            )
        self._grad_norm_call_count = 0
        self._grad_norm_cached_multipliers: torch.Tensor | None = None
        self._grad_norm_cached_grad_norms: torch.Tensor | None = None
        self._grad_norm_cached_num_terms: int | None = None
        self.last_balance_metrics: dict[str, torch.Tensor] | None = None

        # Loss-shaping hyperparameters (robust defaults; may be overridden from config).
        self.train_channel_indices = extra.get("train_channel_indices", None)
        self.data_charbonnier_eps = float(extra.get("data_charbonnier_eps", 1e-8))
        self.constraint_charbonnier_eps = float(extra.get("constraint_charbonnier_eps", 1e-8))
        self.ham_rel_floor_quantile = float(extra.get("ham_rel_floor_quantile", 0.05))
        self.mom_rel_floor_quantile = float(extra.get("mom_rel_floor_quantile", 0.05))
        self.ham_rel_ref = float(extra.get("ham_rel_ref", 1e-4))
        self.mom_rel_ref = float(extra.get("mom_rel_ref", 1e-6))
        self.ham_rel_power = float(extra.get("ham_rel_power", 2.0))
        self.mom_rel_power = float(extra.get("mom_rel_power", 2.0))
        self.abs_scale_quantile = float(extra.get("abs_scale_quantile", 0.75))
        self.mom_abs_weight = float(extra.get("mom_abs_weight", self.mom_improve_weight))

        # Maximum number of log-space constraint samples cached per batch to
        # limit device-to-host transfers in training loops.
        self.max_log_points: int | None = 4096

        # Adaptive absolute-loss scaling: reference scales S_h and S_m derived
        # from initialization data using per-box spatial medians and an
        # aggregation across batches in log space. See accompanying
        # documentation for the mathematical definition.
        self.u_exponent = float(u_exponent)
        self.use_consistent_masked_data_loss = bool(extra.get("use_consistent_masked_data_loss", True))
        self.use_masked_abs_scale_init = bool(extra.get("use_masked_abs_scale_init", True))
        self.use_masked_rel_floor_init = bool(extra.get("use_masked_rel_floor_init", True))
        self.use_eager_abs_scale_init = bool(extra.get("use_eager_abs_scale_init", False))

        self.rel_weight_cap_mode = str(extra.get("rel_weight_cap_mode", "none"))
        self.rel_weight_cap_h = extra.get("rel_weight_cap_h", None)
        self.rel_weight_cap_m = extra.get("rel_weight_cap_m", None)
        self.rel_weight_cap_quantile = float(extra.get("rel_weight_cap_quantile", 0.99))

        self.abs_scale_h = 1.0  # S_h
        self.abs_scale_m = 1.0  # S_m
        self.abs_scales_initialized = False

        self.eps_improve_h: float | None = None
        self.eps_improve_m: float | None = None

        # Numerical stability constant for RMS-style statistics and log10 histograms.
        self.eps_rms = 1e-30

        # Cache last forward-pass constraint statistics for logging
        self.last_metrics = None
        self.data_loss = DataLoss()
        self.rel_loss = RelativeImprovementLoss()
        self.abs_loss = AbsoluteImprovementLoss()

        # Optional gradient-bin logging for relative-improvement terms.
        # When enabled, rel_loss can record per-magnitude max gradients for
        # Ham/Mom into a text file during training.
        self.log_grad_bins: bool = False
        self.grad_bins_file: str | None = None
        self.grad_bins_every: int = 1
        self._grad_bins_last_step: int | None = None
        self._grad_bins_last_step_data_abs: int | None = None

        # Optional initialization step to estimate absolute-loss reference
        # scales S_h and S_m from a small set of batches.
        self._initialize_weights(init_data)

    def _initialize_weights(self, init_data: Optional[list]) -> None:  # pragma: no cover - kept for API compatibility
        """Initialize absolute-loss reference scales S_h and S_m.

        The initialization follows the user's specification:

          1) For each batch in ``init_data``, compute spatial medians
             of |Ham| and ||Mom||_2 over the physical region to obtain
             per-sample median scales ``med_h`` and ``med_m``.

          2) Collect all such medians across batches into
             ``{med_h^(k)}`` and ``{med_m^(k)}``.

          3) Define reference scales using an RMS in log-space:

                 S_h = exp( sqrt( mean_k( log(med_h^(k))^2 ) ) )
                 S_m = exp( sqrt( mean_k( log(med_m^(k))^2 ) ) )

        These scales are then used only as denominators in the absolute
        loss and to form the adaptive weight

              omega = (S_h / S_m)^u_exponent * mom_improve_weight.

        No additional normalization of the loss value itself is applied
        beyond this reference scaling.
        """

        if init_data is None or len(init_data) == 0:
            return

        med_h_list: list[float] = []
        med_m_list: list[float] = []

        eps = self.eps_rms

        with torch.no_grad():
            for batch in init_data:
                # batch: (B, C, D, H, W) from the training distribution
                output = batch.to(dtype=self.precision)
                if output.dim() != 5 or output.size(2) < 22 or output.size(3) < 22 or output.size(4) < 22:
                    # Skip initialization if halo cells are not available.
                    continue
                ham_phys, mom_phys = compute_constraints_physical_region(
                    output,
                    oneoverdx=self.oneoverdx,
                    precision=self.precision,
                    compute_device=self.constraint_compute_device,
                    return_device=self.constraint_return_device,
                    variable_set=self.variable_set,
                    scalar_mass=self.scalar_mass,
                    G_Newton=self.G_Newton,
                )

                ham_abs = torch.abs(ham_phys).double()
                mom_norm = torch.linalg.norm(mom_phys, dim=-1).double()

                if ham_abs.numel() == 0 or mom_norm.numel() == 0:
                    continue

                # Per-sample (per-box) spatial medians of |Ham| and ||Mom||.
                # We treat the leading dimension as batch/box and compute a
                # median over all spatial points for each element, then
                # aggregate these medians across batches.
                B = ham_abs.shape[0]
                ham_flat = ham_abs.view(B, -1)
                mom_flat = mom_norm.view(B, -1)

                med_h_batch = torch.median(ham_flat, dim=1).values
                med_m_batch = torch.median(mom_flat, dim=1).values

                for val_h, val_m in zip(med_h_batch, med_m_batch):
                    h_val = float(max(val_h.item(), eps))
                    m_val = float(max(val_m.item(), eps))
                    if np.isfinite(h_val):
                        med_h_list.append(h_val)
                    if np.isfinite(m_val):
                        med_m_list.append(m_val)

                if (not self.use_masked_rel_floor_init) and self.eps_improve_h is None and ham_abs.numel() > 0:
                    self.eps_improve_h = float(max(torch.quantile(ham_abs.reshape(-1), self.ham_rel_floor_quantile).item(), eps))
                if (not self.use_masked_rel_floor_init) and self.eps_improve_m is None and mom_norm.numel() > 0:
                    self.eps_improve_m = float(max(torch.quantile(mom_norm.reshape(-1), self.mom_rel_floor_quantile).item(), eps))

        if self.use_masked_abs_scale_init:
            return

        if not med_h_list or not med_m_list:
            return

        ham_meds = np.asarray(med_h_list, dtype=float)
        mom_meds = np.asarray(med_m_list, dtype=float)

        q = float(min(max(self.abs_scale_quantile, 0.0), 1.0))
        S_h = float(np.quantile(np.clip(ham_meds, eps, None), q))
        S_m = float(np.quantile(np.clip(mom_meds, eps, None), q))

        self.abs_scale_h = max(S_h, eps)
        self.abs_scale_m = max(S_m, eps)
        self.abs_scales_initialized = True
        self.abs_scales_initialized = True

    def initialize_improve_eps_from_cached_constraints(
            self,
            ham_true: torch.Tensor,
            mom_true: torch.Tensor,
    ) -> None:
        if ham_true is None or mom_true is None:
            return
        if ham_true.numel() == 0 or mom_true.numel() == 0:
            return

        eps = self.eps_rms
        with torch.no_grad():
            ham_abs = torch.abs(ham_true).double()
            mom_norm = torch.linalg.norm(mom_true, dim=-1).double()
            if ham_abs.numel() > 0:
                self.eps_improve_h = float(max(torch.quantile(ham_abs.reshape(-1), self.ham_rel_floor_quantile).item(), eps))
            if mom_norm.numel() > 0:
                self.eps_improve_m = float(max(torch.quantile(mom_norm.reshape(-1), self.mom_rel_floor_quantile).item(), eps))

    def initialize_abs_scales_from_cached_constraints(
            self,
            ham_true: torch.Tensor,
            mom_true: torch.Tensor,
    ) -> None:
        """Initialize absolute-loss scales from cached true constraints.

        This avoids recomputing GR constraints when cached Ham/Mom tensors
        are already available on the physical region.
        """
        if ham_true is None or mom_true is None:
            return
        if ham_true.numel() == 0 or mom_true.numel() == 0:
            return

        eps = self.eps_rms
        with torch.no_grad():
            ham_abs = torch.abs(ham_true).double()
            mom_norm = torch.linalg.norm(mom_true, dim=-1).double()

            if ham_abs.dim() == 3:
                ham_abs = ham_abs.unsqueeze(0)
            if mom_norm.dim() == 3:
                mom_norm = mom_norm.unsqueeze(0)

            if ham_abs.size(0) != mom_norm.size(0):
                raise ValueError(
                    "ham_true and mom_true must have matching batch sizes; "
                    f"got {ham_abs.size(0)} vs {mom_norm.size(0)}"
                )

            B = ham_abs.size(0)
            ham_flat = ham_abs.view(B, -1)
            mom_flat = mom_norm.view(B, -1)

            med_h = torch.median(ham_flat, dim=1).values
            med_m = torch.median(mom_flat, dim=1).values

            med_h = torch.clamp(med_h, min=eps)
            med_m = torch.clamp(med_m, min=eps)

            q = float(min(max(self.abs_scale_quantile, 0.0), 1.0))
            S_h = float(torch.quantile(med_h, q).item())
            S_m = float(torch.quantile(med_m, q).item())

        self.abs_scale_h = max(S_h, eps)
        self.abs_scale_m = max(S_m, eps)

    def _validate_initialization(self) -> None:  # pragma: no cover - kept for API compatibility
        return

    def forward(
            self,
            output: torch.Tensor,
            target: torch.Tensor = torch.tensor([], dtype=torch.double),
            physics_weight: float = 1.0,
            ham_true_cached: Optional[torch.Tensor] = None,
            mom_true_cached: Optional[torch.Tensor] = None,
            shared_parameters: Optional[Sequence[nn.Parameter]] = None,
            ham_pred_override: Optional[torch.Tensor] = None,
            mom_pred_override: Optional[torch.Tensor] = None,
            constraint_mask: Optional[torch.Tensor] = None,
            collect_metrics: bool = True,
    ) -> tuple:
        """Compute the composite loss and basic statistics.

        Args:
            output: network prediction, shape (B, C, D, H, W)
            target: not directly used by this loss; kept for unified API
            physics_weight: global multiplier for curriculum/annealing

        Returns:
            tuple: (loss, ham_max, mom_max, ham_min, mom_min)
        """
        output = output.to(self.precision)

        # Compute constraints on the physical region only (central 16^3), using
        # the same helper that is shared with initialization and analysis code.
        if ham_pred_override is not None and mom_pred_override is not None:
            ham = ham_pred_override.to(dtype=self.precision)
            mom = mom_pred_override.to(dtype=self.precision)
        else:
            ham, mom = self._compute_physical_constraints(output)

        # Permute output for any downstream operations that expect
        # layout (B, D, H, W, C), e.g. data fidelity term.
        output_perm = output.permute(0, 2, 3, 4, 1)

        mask = self._prepare_constraint_mask(constraint_mask, ham)
        ham, mom = self._apply_constraint_mask(ham, mom, mask)

        # Expensive monitoring (especially .item()/.cpu()) is optional.  During
        # training we already compute exact distributed constraint statistics
        # from ham_pred/mom_pred in the outer loop, so repeating histogram and
        # host-transfer work here only forces CUDA synchronisation.
        self._collect_metrics_this_call = bool(collect_metrics)
        if collect_metrics:
            ham_max, mom_max, ham_min, mom_min = self._compute_constraint_metrics(ham, mom)
        else:
            zero = ham.new_zeros(())
            ham_max = mom_max = ham_min = mom_min = zero
            self.last_metrics = {}

        # Improvement mode: combine a data fidelity term and a
        # relative-improvement physics term comparing pred vs. true
        # constraints. This mode REQUIRES a valid target tensor with the
        # same shape as output.
        if target is None or target.numel() == 0:
            raise ValueError("Improvement loss mode requires a non-empty target tensor")

        # Always bring target into the same (B, D, H, W, C) layout as
        # output_perm so that both the data term and any auxiliary GR
        # computations can reuse it.
        target_cast = target.to(self.precision)
        target_perm = target_cast.permute(0, 2, 3, 4, 1)

        # Reference constraints: prefer cached tensors if provided. Callers
        # (training loops, caching utilities) are expected to pass tensors
        # that are already restricted to the physical region (e.g. 16^3),
        # so we only cast dtype/device here without additional cropping.
        if ham_true_cached is not None and mom_true_cached is not None:
            ham_true = ham_true_cached.to(device=ham.device, dtype=self.precision)
            mom_true = mom_true_cached.to(device=mom.device, dtype=self.precision)
        else:
            # Fallback: compute true constraints for the target tensor on
            # the physical region using the same helper as for pred.
            ham_true, mom_true = compute_constraints_physical_region(
                target_cast,
                oneoverdx=self.oneoverdx,
                precision=self.precision,
                compute_device=self.constraint_compute_device,
                return_device=self.constraint_return_device,
                variable_set=self.variable_set,
                scalar_mass=self.scalar_mass,
                G_Newton=self.G_Newton,
            )

        ham_true, mom_true = self._apply_constraint_mask(ham_true, mom_true, mask)

        # ------------------------------------------------------------------
        # Simplified balanced objective
        # ------------------------------------------------------------------
        # The four diagnostics are exactly the quantities used to judge the
        # reconstructed state: mean-absolute (L1-type) and RMS (L2-type)
        # Hamiltonian/Momentum residuals.  Each is normalized by the same
        # diagnostic on the reference state, so all four equal one at the
        # reference state and are directly comparable.  A smooth maximum then
        # concentrates gradient weight on whichever diagnostic is currently
        # worst without introducing hand-tuned Ham/Mom or L1/L2 coefficients.
        if self.constraint_objective == "balanced_smoothmax":
            data_term = self._compute_data_fidelity_term(
                output_perm=output_perm,
                target_perm=target_perm,
                mask=mask,
            )
            physics_term, ratio_terms, smooth_weights = self._compute_balanced_constraint_objective(
                ham_pred=ham,
                mom_pred=mom,
                ham_true=ham_true,
                mom_true=mom_true,
            )

            loss = physics_weight * physics_term + self.data_weight * data_term

            names = ("h_l1", "h_l2", "m_l1", "m_l2")
            self.last_balance_metrics = {
                "loss_physics": physics_term.detach(),
            }
            for name, ratio, weight in zip(names, ratio_terms, smooth_weights):
                self.last_balance_metrics[f"ratio_{name}"] = ratio.detach()
                self.last_balance_metrics[f"smooth_weight_{name}"] = weight.detach()

            if collect_metrics:
                if self.last_metrics is None:
                    self.last_metrics = {}
                self.last_metrics.update(
                    {
                        "loss_data": float(data_term.detach()),
                        "loss_physics": float(physics_term.detach()),
                        "ratio_h_l1": float(ratio_terms[0].detach()),
                        "ratio_h_l2": float(ratio_terms[1].detach()),
                        "ratio_m_l1": float(ratio_terms[2].detach()),
                        "ratio_m_l2": float(ratio_terms[3].detach()),
                        "smooth_weight_h_l1": float(smooth_weights[0].detach()),
                        "smooth_weight_h_l2": float(smooth_weights[1].detach()),
                        "smooth_weight_m_l1": float(smooth_weights[2].detach()),
                        "smooth_weight_m_l2": float(smooth_weights[3].detach()),
                    }
                )

            return loss, ham_max, mom_max, ham_min, mom_min

        # ------------------------------------------------------------------
        # Legacy relative+absolute objective (kept for reproducibility only).
        # ------------------------------------------------------------------
        if self.use_masked_rel_floor_init and (self.eps_improve_h is None or self.eps_improve_m is None):
            self.initialize_improve_eps_from_cached_constraints(ham_true, mom_true)
        elif self.eps_improve_h is None or self.eps_improve_m is None:
            self.initialize_improve_eps_from_cached_constraints(ham_true, mom_true)

        if self.abs_weight > 0.0 and self.use_masked_abs_scale_init and not self.abs_scales_initialized:
            self.initialize_abs_scales_from_cached_constraints(ham_true, mom_true)

        # Data fidelity term: use the same DataLoss helper with or without a
        # constraint mask so that the definition stays consistent.
        if self.data_weight > 0.0:
            if target_perm.shape != output_perm.shape:
                raise ValueError(
                    f"Target (permuted) shape {tuple(target_perm.shape)} does not match output shape {tuple(output_perm.shape)} in improvement mode"
                )

            if self.use_consistent_masked_data_loss:
                data_term = self.data_loss(self, output_perm, target_perm, constraint_mask=mask)
            else:
                if mask is not None:
                    output_phys = crop_data_to_physical_region(output_perm)
                    target_phys = crop_data_to_physical_region(target_perm.to(output_perm.dtype))
                    if mask.shape != output_phys.shape[:4]:
                        raise ValueError(
                            f"constraint_mask shape {tuple(mask.shape)} does not match physical data shape {tuple(output_phys.shape[:4])}"
                        )
                    mask_ch = mask.unsqueeze(-1)
                    diff = output_phys - target_phys
                    masked_diff = diff * mask_ch
                    # Tensor-native normalization avoids a host synchronization
                    # through mask.sum().item() on every batch.  An empty mask
                    # naturally gives a zero numerator and a clamped denominator.
                    denom = torch.clamp(mask.sum().to(diff.dtype), min=1.0) * float(diff.shape[-1])
                    data_term = (masked_diff ** 2).sum() / denom
                else:
                    data_term = self.data_loss(self, output_perm, target_perm)
        else:
            data_term = output_perm.new_tensor(0.0)

        rel_h_term, rel_m_term = self._compute_rel_terms_separate(
            ham_pred=ham,
            mom_pred=mom,
            ham_true=ham_true,
            mom_true=mom_true,
        )
        rel_term = rel_h_term + self.mom_improve_weight * rel_m_term

        abs_h_term, abs_m_term = self._compute_abs_terms_separate(ham, mom)
        abs_term = abs_h_term + self.mom_abs_weight * abs_m_term

        # Optional gradient-bin logging for data and absolute terms. This
        # complements the relative-term logging implemented inside rel_loss
        # and uses the same scheduling attributes (current_step,
        # grad_bins_every) but a separate last-step tracker so that all three
        # figures (rel/data/abs) are produced once per logging step.
        if getattr(self, "log_grad_bins", False) and getattr(self, "grad_bins_plot_dir", None):
            with torch.no_grad():
                current_step = getattr(self, "current_step", None)
                last_step_da = getattr(self, "_grad_bins_last_step_data_abs", None)
                every = max(int(getattr(self, "grad_bins_every", 1)), 1)

                should_log = True
                if current_step is not None:
                    if last_step_da is not None and current_step == last_step_da:
                        should_log = False
                    if (current_step % every) != 0:
                        should_log = False

                if should_log:
                    step_for_plot = int(current_step) if current_step is not None else -1
                    eps_rms = self.eps_rms

                    try:
                        # Data-term gradients w.r.t. the physical-region
                        # output, binned by the magnitude of the target field.
                        if self.data_weight != 0.0:
                            output_phys = crop_data_to_physical_region(output_perm)
                            target_phys = crop_data_to_physical_region(target_perm.to(output_perm.dtype))
                            diff = output_phys - target_phys
                            numel = diff.numel()
                            if numel > 0:
                                grad_data = (2.0 / float(numel)) * diff

                                target_abs = target_phys.abs().double()
                                # Use channel-0 magnitude as a scalar proxy for
                                # the "Ham-like" panel and an L2 norm across
                                # channels for the "Mom-like" panel.
                                ham_mag_data = target_abs[..., 0] + eps_rms
                                mom_mag_data = torch.linalg.norm(target_abs, dim=-1) + eps_rms

                                g_data_h = grad_data[..., 0].detach().double().abs()
                                g_data_m = torch.linalg.norm(grad_data.detach().double(), dim=-1)

                                ham_log_data = torch.log10(ham_mag_data).view(-1)
                                mom_log_data = torch.log10(mom_mag_data).view(-1)

                                ham_stats_data = _stats_per_int_bin(ham_log_data, g_data_h.view(-1))
                                mom_stats_data = _stats_per_int_bin(mom_log_data, g_data_m.view(-1))

                                plot_grad_bin_statistics(
                                    step=step_for_plot,
                                    ham_stats=ham_stats_data,
                                    mom_stats=mom_stats_data,
                                    output_dir=self.grad_bins_plot_dir,
                                    tag="data",
                                )

                        # Absolute-term gradients w.r.t. |Ham| and ||Mom||,
                        # binned by their own magnitudes.
                        S_h = float(self.abs_scale_h) if self.abs_scale_h > 0.0 else 1.0
                        S_m = float(self.abs_scale_m) if self.abs_scale_m > 0.0 else 1.0

                        ham_abs = ham.abs().double()
                        mom_norm = torch.linalg.norm(mom, dim=-1).double()

                        numel_h = ham_abs.numel()
                        numel_m = mom_norm.numel()
                        if numel_h > 0 and numel_m > 0:
                            g_abs_h = (2.0 / ((S_h ** 2) * float(numel_h))) * ham_abs
                            g_abs_m = (2.0 / ((S_m ** 2) * float(numel_m))) * mom_norm

                            ham_log_abs = torch.log10(ham_abs + eps_rms).view(-1)
                            mom_log_abs = torch.log10(mom_norm + eps_rms).view(-1)

                            ham_stats_abs = _stats_per_int_bin(ham_log_abs, g_abs_h.view(-1))
                            mom_stats_abs = _stats_per_int_bin(mom_log_abs, g_abs_m.view(-1))

                            plot_grad_bin_statistics(
                                step=step_for_plot,
                                ham_stats=ham_stats_abs,
                                mom_stats=mom_stats_abs,
                                output_dir=self.grad_bins_plot_dir,
                                tag="abs",
                            )
                    except Exception:
                        # Diagnostic-only path: ignore any plotting failures.
                        pass

                    if current_step is not None:
                        self._grad_bins_last_step_data_abs = int(current_step)

        # Cache scalar components only when requested. Converting CUDA tensors
        # to Python floats here synchronises the device, so the training path
        # disables this and validation keeps it enabled.
        if collect_metrics:
            with torch.no_grad():
                if self.last_metrics is None:
                    self.last_metrics = {}
                self.last_metrics.update(
                    {
                        "loss_data": float(data_term.detach()),
                        "loss_rel": float(rel_term.detach()),
                        "loss_abs": float(abs_term.detach()),
                        "loss_rel_h": float(rel_h_term.detach()),
                        "loss_rel_m": float(rel_m_term.detach()),
                        "loss_abs_h": float(abs_h_term.detach()),
                        "loss_abs_m": float(abs_m_term.detach()),
                    }
                )

        loss = self._combine_loss_terms(
            data_term=data_term,
            rel_h_term=rel_h_term * physics_weight,
            rel_m_term=rel_m_term * physics_weight,
            abs_h_term=abs_h_term * physics_weight,
            abs_m_term=abs_m_term * physics_weight,
            shared_parameters=shared_parameters,
            base_tensor=output_perm,
        )

        return loss, ham_max, mom_max, ham_min, mom_min

    def _compute_data_fidelity_term(
            self,
            output_perm: torch.Tensor,
            target_perm: torch.Tensor,
            mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Return the weak field-space proximity anchor.

        This deliberately reuses the existing DataLoss definition and its
        train-channel restriction.  The physics-objective redesign is therefore
        isolated from the fidelity-anchor definition.
        """
        if self.data_weight <= 0.0:
            return output_perm.new_tensor(0.0)
        if target_perm.shape != output_perm.shape:
            raise ValueError(
                f"Target (permuted) shape {tuple(target_perm.shape)} does not match "
                f"output shape {tuple(output_perm.shape)}"
            )
        if self.use_consistent_masked_data_loss:
            return self.data_loss(self, output_perm, target_perm, constraint_mask=mask)
        if mask is None:
            return self.data_loss(self, output_perm, target_perm)

        output_phys = crop_data_to_physical_region(output_perm)
        target_phys = crop_data_to_physical_region(target_perm.to(output_perm.dtype))
        if mask.shape != output_phys.shape[:4]:
            raise ValueError(
                f"constraint_mask shape {tuple(mask.shape)} does not match "
                f"physical data shape {tuple(output_phys.shape[:4])}"
            )
        diff = output_phys - target_phys
        train_idx = self.train_channel_indices
        if train_idx is not None:
            idx = [int(i) for i in train_idx]
            if len(idx) == 0:
                return output_perm.new_tensor(0.0)
            diff = diff[..., idx]
        masked_diff = diff * mask.unsqueeze(-1).to(diff.dtype)
        denom = torch.clamp(mask.sum().to(diff.dtype), min=1.0) * float(diff.shape[-1])
        return (masked_diff ** 2).sum() / denom

    def _compute_balanced_constraint_objective(
            self,
            ham_pred: torch.Tensor,
            mom_pred: torch.Tensor,
            ham_true: torch.Tensor,
            mom_true: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the four reference-normalized diagnostics and smooth max.

        Returns:
            physics_loss: scalar smooth maximum of the four ratios.
            ratios: tensor [H_L1, H_L2, M_L1, M_L2].
            weights: softmax derivative weights assigned to the four ratios.
        """
        if ham_pred.numel() == 0 or mom_pred.numel() == 0:
            zero = ham_pred.new_tensor(0.0)
            ratios = torch.zeros(4, device=ham_pred.device, dtype=ham_pred.dtype)
            weights = torch.full_like(ratios, 0.25)
            return zero, ratios, weights

        eps = ham_pred.new_tensor(self.constraint_ratio_eps)

        ham_abs = ham_pred.abs()
        ham_true_abs = ham_true.abs()
        mom_norm = torch.linalg.norm(mom_pred, dim=-1)
        mom_true_norm = torch.linalg.norm(mom_true, dim=-1)

        h_l1 = (ham_abs.mean() + eps) / (ham_true_abs.mean() + eps)
        h_l2 = torch.sqrt(torch.mean(ham_pred * ham_pred) + eps * eps) / torch.sqrt(
            torch.mean(ham_true * ham_true) + eps * eps
        )
        m_l1 = (mom_norm.mean() + eps) / (mom_true_norm.mean() + eps)
        m_l2 = torch.sqrt(torch.mean(mom_norm * mom_norm) + eps * eps) / torch.sqrt(
            torch.mean(mom_true_norm * mom_true_norm) + eps * eps
        )

        ratios = torch.stack((h_l1, h_l2, m_l1, m_l2))
        tau = ratios.new_tensor(self.constraint_smoothmax_tau)
        logits = ratios / tau
        physics_loss = tau * (
                torch.logsumexp(logits, dim=0) - ratios.new_tensor(np.log(float(ratios.numel())))
        )
        weights = torch.softmax(logits, dim=0)
        return physics_loss, ratios, weights

    def _compute_physical_constraints(
            self,
            output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Hamiltonian and Momentum constraints on the physical region."""
        ham, mom = compute_constraints_physical_region(
            output,
            oneoverdx=self.oneoverdx,
            precision=self.precision,
            compute_device=self.constraint_compute_device,
            return_device=self.constraint_return_device,
            variable_set=self.variable_set,
            scalar_mass=self.scalar_mass,
            G_Newton=self.G_Newton,
        )
        return ham, mom

    def _prepare_constraint_mask(
            self,
            constraint_mask: Optional[torch.Tensor],
            ref: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if constraint_mask is None:
            return None
        mask = constraint_mask.to(device=ref.device, dtype=torch.bool)
        if mask.dim() == 3:
            mask = mask.unsqueeze(0)
        if mask.dim() != 4:
            raise ValueError(f"constraint_mask must have dim 3 or 4, got dim={mask.dim()}")
        if mask.shape[0] == 1 and ref.shape[0] > 1:
            mask = mask.expand(ref.shape[0], -1, -1, -1)
        if mask.shape[:4] != ref.shape[:4]:
            raise ValueError(
                f"constraint_mask shape {tuple(mask.shape)} does not match constraints shape {tuple(ref.shape[:4])}"
            )
        return mask

    def _apply_constraint_mask(
            self,
            ham: torch.Tensor,
            mom: torch.Tensor,
            mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mask is None:
            return ham, mom
        mask_flat = mask.reshape(-1)
        # Boolean indexing naturally returns empty tensors for an empty mask;
        # avoid synchronising CUDA just to test ``mask.any()``.
        return ham.reshape(-1)[mask_flat], mom.reshape(-1, 3)[mask_flat]

    def _compute_constraint_metrics(
            self,
            ham: torch.Tensor,
            mom: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute RMS, min/max, and optional log10 histograms for constraints."""
        with torch.no_grad():
            ham_abs = torch.abs(ham).double()
            # Use L2 norm for the Momentum constraint per spatial point
            mom_norm = torch.linalg.norm(mom, dim=-1).double()

            eps_rms = self.eps_rms
            if ham_abs.numel() == 0 or mom_norm.numel() == 0:
                zero = ham.new_tensor(0.0)
                metrics = {
                    "ham_l2_rms": 0.0,
                    "mom_l2_rms": 0.0,
                    "ham_max": 0.0,
                    "ham_min": 0.0,
                    "mom_max": 0.0,
                    "mom_min": 0.0,
                    "ham_log_flat": torch.empty(0),
                    "mom_log_flat": torch.empty(0),
                }
                self.last_metrics = metrics
                return zero, zero, zero, zero

            dx = 1.0 / float(self.oneoverdx)
            cell_volume = dx ** 3
            ham_rms = torch.sqrt(torch.sum(ham_abs**2) * cell_volume + eps_rms).item()
            mom_rms = torch.sqrt(torch.sum(mom_norm**2) * cell_volume + eps_rms).item()
            ham_max = torch.max(ham_abs)
            mom_max = torch.max(mom_norm)
            ham_min = torch.min(ham_abs)
            mom_min = torch.min(mom_norm)
            metrics = {
                "ham_l2_rms": ham_rms,
                "mom_l2_rms": mom_rms,
                "ham_max": ham_max.item(),
                "ham_min": ham_min.item(),
                "mom_max": mom_max.item(),
                "mom_min": mom_min.item(),
            }

            # Always compute log10 constraint distributions for monitoring.
            ham_log = torch.log10(ham_abs + eps_rms).detach().reshape(-1)
            mom_log = torch.log10(mom_norm + eps_rms).detach().reshape(-1)

            # Downsample for histogram-style visualization to avoid large
            # device-to-host transfers. Apply even when record_histograms is
            # False, so we never move full volumes to CPU.
            max_hist_points = getattr(self, "max_log_points", None)
            if max_hist_points is not None:
                max_hist_points = int(max_hist_points)
                if max_hist_points > 0:
                    if ham_log.numel() > max_hist_points:
                        idx = torch.randperm(ham_log.numel(), device=ham_log.device)[:max_hist_points]
                        ham_log = ham_log[idx]
                    if mom_log.numel() > max_hist_points:
                        idx = torch.randperm(mom_log.numel(), device=mom_log.device)[:max_hist_points]
                        mom_log = mom_log[idx]

            metrics["ham_log_flat"] = ham_log.cpu()
            metrics["mom_log_flat"] = mom_log.cpu()

            self.last_metrics = metrics

        return ham_max, mom_max, ham_min, mom_min

    def _combine_loss_terms(
            self,
            data_term: torch.Tensor,
            rel_h_term: torch.Tensor,
            rel_m_term: torch.Tensor,
            abs_h_term: torch.Tensor,
            abs_m_term: torch.Tensor,
            shared_parameters: Optional[Sequence[nn.Parameter]],
            base_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Combine loss branches while preserving fixed physical priorities.

        GradNorm is deliberately used as a *bounded correction* rather than a
        replacement for ``data_weight`` / ``rel_weight`` / ``abs_weight`` /
        Momentum emphasis.  Gradient norms are measured on the unweighted
        branch losses.  The resulting multipliers are clipped, EMA-smoothed,
        and kept centred around one.
        """
        branch_terms: list[torch.Tensor] = []
        base_weights: list[float] = []
        branch_names: list[str] = []

        if self.data_weight != 0.0:
            branch_terms.append(data_term)
            base_weights.append(float(self.data_weight))
            branch_names.append("data")
        if self.rel_weight != 0.0:
            branch_terms.append(rel_h_term)
            base_weights.append(float(self.rel_weight))
            branch_names.append("rel_h")

            branch_terms.append(rel_m_term)
            base_weights.append(float(self.rel_weight * self.mom_improve_weight))
            branch_names.append("rel_m")
        if self.abs_weight != 0.0:
            branch_terms.append(abs_h_term)
            base_weights.append(float(self.abs_weight))
            branch_names.append("abs_h")

            branch_terms.append(abs_m_term)
            base_weights.append(float(self.abs_weight * self.mom_abs_weight))
            branch_names.append("abs_m")

        if len(branch_terms) == 0:
            self.last_balance_metrics = None
            return base_tensor.new_tensor(0.0)

        base_w = branch_terms[0].new_tensor(base_weights).detach()

        if self.use_grad_norm and shared_parameters is not None:
            self._grad_norm_call_count += 1
            need_refresh = (
                    self._grad_norm_cached_multipliers is None
                    or self._grad_norm_cached_num_terms != len(branch_terms)
                    or ((self._grad_norm_call_count - 1) % self.grad_norm_update_every == 0)
            )

            raw_multipliers = None
            if need_refresh:
                raw_multipliers, grad_norms = gradient_balance_multipliers(
                    losses=branch_terms,
                    shared_parameters=shared_parameters,
                    alpha=self.grad_norm_alpha,
                    multiplier_min=self.grad_norm_multiplier_min,
                    multiplier_max=self.grad_norm_multiplier_max,
                )

                if (
                        self._grad_norm_cached_multipliers is None
                        or self._grad_norm_cached_num_terms != len(branch_terms)
                ):
                    smoothed = raw_multipliers
                else:
                    previous = self._grad_norm_cached_multipliers.to(
                        device=raw_multipliers.device, dtype=raw_multipliers.dtype
                    )
                    beta = float(self.grad_norm_ema_beta)
                    smoothed = beta * previous + (1.0 - beta) * raw_multipliers

                # Preserve the intended bounded correction after smoothing and
                # keep the mean multiplier at unity so GradNorm does not act as
                # a hidden global learning-rate schedule.
                smoothed = torch.clamp(
                    smoothed,
                    min=self.grad_norm_multiplier_min,
                    max=self.grad_norm_multiplier_max,
                )
                smoothed = smoothed / torch.clamp_min(smoothed.mean(), 1e-12)
                smoothed = torch.clamp(
                    smoothed,
                    min=self.grad_norm_multiplier_min,
                    max=self.grad_norm_multiplier_max,
                ).detach()

                self._grad_norm_cached_multipliers = smoothed
                self._grad_norm_cached_grad_norms = grad_norms.detach()
                self._grad_norm_cached_num_terms = len(branch_terms)

            multipliers = self._grad_norm_cached_multipliers.to(
                device=branch_terms[0].device, dtype=branch_terms[0].dtype
            )
            grad_norms = (
                self._grad_norm_cached_grad_norms.to(
                    device=branch_terms[0].device, dtype=branch_terms[0].dtype
                )
                if self._grad_norm_cached_grad_norms is not None
                else torch.full_like(multipliers, float("nan"))
            )
        else:
            need_refresh = False
            raw_multipliers = None
            multipliers = torch.ones_like(base_w)
            grad_norms = torch.full_like(base_w, float("nan"))

        combined = base_tensor.new_tensor(0.0)
        for coeff, multiplier, term in zip(base_w, multipliers, branch_terms):
            combined = combined + coeff * multiplier * term

        # Device-resident detached diagnostics; train_loop aggregates them once
        # per outer step without forcing a host synchronisation per mini-batch.
        diag: dict[str, torch.Tensor] = {
            "grad_norm_refreshed": base_w.new_tensor(1.0 if need_refresh else 0.0),
        }
        for ii, (name, term, coeff, multiplier, grad_norm) in enumerate(
                zip(branch_names, branch_terms, base_w, multipliers, grad_norms)
        ):
            diag[f"branch_loss_{name}"] = term.detach()
            diag[f"branch_base_weight_{name}"] = coeff.detach()
            diag[f"grad_norm_value_{name}"] = grad_norm.detach()
            diag[f"grad_norm_multiplier_{name}"] = multiplier.detach()
        self.last_balance_metrics = diag

        if getattr(self, "_collect_metrics_this_call", True):
            if self.last_metrics is None:
                self.last_metrics = {}
            self.last_metrics["grad_norm_refreshed"] = float(need_refresh)
            for name, multiplier, grad_norm in zip(branch_names, multipliers, grad_norms):
                self.last_metrics[f"grad_norm_multiplier_{name}"] = float(multiplier)
                self.last_metrics[f"grad_norm_value_{name}"] = float(grad_norm)

        return combined

    def _compute_improvement_rel_loss(
            self,
            ham_pred: torch.Tensor,
            mom_pred: torch.Tensor,
            ham_true: torch.Tensor,
            mom_true: torch.Tensor,
    ) -> torch.Tensor:
        """Wrapper that combines separate Ham/Mom relative-improvement terms.

        This method preserves the original public API while delegating the
        actual computation to helpers in ``rel_loss`` so that visualization
        utilities can access the individual components.
        """
        return self.rel_loss(
            self,
            ham_pred=ham_pred,
            mom_pred=mom_pred,
            ham_true=ham_true,
            mom_true=mom_true,
        )

    def _compute_rel_terms_separate(
            self,
            ham_pred: torch.Tensor,
            mom_pred: torch.Tensor,
            ham_true: torch.Tensor,
            mom_true: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Relative-improvement terms for Ham and Mom returned separately.

        The definition matches the original ``_compute_improvement_rel_loss``
        implementation but exposes ``(loss_h, loss_m)`` so that downstream
        code can form different linear combinations (e.g., for gradient
        attribution/visualization) without duplicating the internal logic.
        """
        return self.rel_loss.compute_terms_separate(
            self,
            ham_pred=ham_pred,
            mom_pred=mom_pred,
            ham_true=ham_true,
            mom_true=mom_true,
        )

    def _compute_improvement_abs_loss(
            self,
            ham: torch.Tensor,
            mom: torch.Tensor,
    ) -> torch.Tensor:
        """Wrapper that combines separate Ham/Mom absolute-magnitude terms.

        The absolute term uses adaptive reference scales S_h and S_m derived
        from initialization data and an exponent u_exponent:

            L_abs = mean(Ham^2 / S_h) + omega * mean(||Mom||^2 / S_m),

        where omega = (S_h / S_m) ** u_exponent * mom_improve_weight.
        """
        return self.abs_loss(self, ham, mom)

    def _compute_abs_terms_separate(
            self,
            ham: torch.Tensor,
            mom: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Absolute Ham/Mom magnitude terms returned separately.

        These correspond to the components that were previously summed inside
        ``_compute_improvement_abs_loss`` and allow downstream code to inspect
        or weight them independently (e.g., for gradient visualization).
        """
        return self.abs_loss.compute_terms_separate(
            self,
            ham=ham,
            mom=mom,
        )

    def get_current_metrics(self) -> dict:
        """Return basic monitoring metrics for the current improvement loss.

        For now we only expose the last recorded constraint statistics plus
        the configured improvement hyperparameters.
        """
        metrics = {"mode": "improvement"}
        if self.last_metrics is not None:
            metrics.update(self.last_metrics)
        metrics.update(
            {
                "data_weight": self.data_weight,
                "rel_weight": self.rel_weight,
                "abs_weight": self.abs_weight,
                "alpha_improve": self.alpha_improve,
                "mom_alpha_improve": self.mom_alpha_improve,
                "mom_improve_weight": self.mom_improve_weight,
                "constraint_objective": self.constraint_objective,
                "constraint_smoothmax_tau": self.constraint_smoothmax_tau,
                "abs_scale_h": float(self.abs_scale_h),
                "abs_scale_m": float(self.abs_scale_m),
                "u_exponent": self.u_exponent,
            }
        )
        return metrics