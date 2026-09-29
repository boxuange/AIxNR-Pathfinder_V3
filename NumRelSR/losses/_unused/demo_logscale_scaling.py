"""Demo script to visualize how dynamic RMS-based scaling behaves
compared to a fixed reference scaling.

This script uses the same core formulas as the old `logscale_dynamic`
implementation (in `hm_old.py`) and the updated implementation
(in `hamiltonian_momentum.py`) to construct *toy* losses L(s) as a
function of a global scale factor s.

It does **NOT** depend on any GR geometry code; it just operates on a
synthetic positive "constraint" field, so it can be run standalone to
illustrate the scale-invariance issue.

Usage (from repo root):

    python -m NumRelSR.losses.demo_logscale_scaling

It will save a figure `toy_logscale_dynamic_comparison.png` next to this
script.
"""

import os

import numpy as np
import torch
import matplotlib.pyplot as plt

# Import the two loss modules so that the demo is clearly tied to them.
# We do not instantiate the full classes here; instead we mirror the
# key formulas in a simplified 1D setting.
from NumRelSR.losses import hm_old  # noqa: F401
from NumRelSR.losses import hamiltonian_momentum  # noqa: F401


def _generate_synthetic_constraints(n: int = 100_000) -> torch.Tensor:
    """Generate a synthetic positive "constraint" field.

    We use a log-normal distribution to roughly mimic a wide dynamic
    range similar to |Ham| or ||Mom||.
    """
    # Center around exp(-4) with moderate spread.
    base = torch.randn(n, dtype=torch.float64) * 0.5 - 4.0
    vals = torch.exp(base)
    return vals


def toy_logscale_dynamic_rms(vals: torch.Tensor, s: float, eps: float = 1e-30) -> float:
    """Toy version of the original logscale_dynamic behavior.

    For a given global scale factor s, we form

        c = s * vals
        mu = RMS(c)
        L(s) = mean( (log(c^2+eps) - log(mu^2+eps))^2 ).

    This corresponds to the situation where the denominator scale `mu`
    is always tied to the *current* RMS of the constraint field.
    """
    c = s * vals
    mu = torch.sqrt(torch.mean(c ** 2))
    log_c2 = torch.log(c ** 2 + eps)
    log_mu2 = torch.log(mu ** 2 + eps)
    l = (log_c2 - log_mu2) ** 2
    return float(l.mean().item())


def toy_fixed_ref(vals: torch.Tensor, s: float, ref: float, eps: float = 1e-30) -> float:
    """Toy version of a fixed-reference scaling loss.

    Here we fix a reference scale `ref` (e.g. taken from initialization)
    and define

        c = s * vals
        L_fixed(s) = mean(c^2) / (ref + eps).

    This captures the behavior of logscale_manual / the updated
    logscale_dynamic that no longer fully follows the current RMS.
    """
    c = s * vals
    loss = torch.mean(c ** 2) / (ref + eps)
    return float(loss.item())


def main() -> None:
    torch.set_default_dtype(torch.float64)

    # Separate synthetic fields to mimic Ham and Mom constraints. The exact
    # distributions are not important; what matters is the scaling behavior.
    ham_vals = _generate_synthetic_constraints(n=100_000)
    mom_vals = _generate_synthetic_constraints(n=100_000)
    eps = 1e-30

    # Use the RMS at s = 1 as reasonable fixed reference scales.
    ham_rms_base = float(torch.sqrt(torch.mean(ham_vals ** 2)).item())
    mom_rms_base = float(torch.sqrt(torch.mean(mom_vals ** 2)).item())
    ham_ref = max(ham_rms_base, 1e-30)
    mom_ref = max(mom_rms_base, 1e-30)

    # Global scale factors spanning two orders of magnitude.
    scales = np.logspace(-1.0, 1.0, 41)

    ham_old_losses = []  # dynamic RMS-based toy loss (hm_old style) for Ham
    ham_new_losses = []  # fixed-reference toy loss (updated style) for Ham
    mom_old_losses = []  # dynamic RMS-based toy loss (hm_old style) for Mom
    mom_new_losses = []  # fixed-reference toy loss (updated style) for Mom

    for s in scales:
        s_val = float(s)
        ham_old_losses.append(toy_logscale_dynamic_rms(ham_vals, s_val, eps=eps))
        ham_new_losses.append(toy_fixed_ref(ham_vals, s_val, ref=ham_ref, eps=eps))
        mom_old_losses.append(toy_logscale_dynamic_rms(mom_vals, s_val, eps=eps))
        mom_new_losses.append(toy_fixed_ref(mom_vals, s_val, ref=mom_ref, eps=eps))

    # Convert to numpy for plotting.
    ham_old_losses = np.asarray(ham_old_losses, dtype=np.float64)
    ham_new_losses = np.asarray(ham_new_losses, dtype=np.float64)
    mom_old_losses = np.asarray(mom_old_losses, dtype=np.float64)
    mom_new_losses = np.asarray(mom_new_losses, dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    ax_ham = axes[0]
    ax_ham.plot(scales, ham_old_losses, marker="o", label="Ham dynamic RMS (hm_old style)")
    ax_ham.plot(scales, ham_new_losses, marker="s", linestyle="--", label="Ham fixed ref (updated style)")
    ax_ham.set_xscale("log")
    ax_ham.set_xlabel("global scale factor s")
    ax_ham.set_ylabel("toy loss")
    ax_ham.set_title("Ham toy scaling")
    ax_ham.legend()

    ax_mom = axes[1]
    ax_mom.plot(scales, mom_old_losses, marker="o", label="Mom dynamic RMS (hm_old style)")
    ax_mom.plot(scales, mom_new_losses, marker="s", linestyle="--", label="Mom fixed ref (updated style)")
    ax_mom.set_xscale("log")
    ax_mom.set_xlabel("global scale factor s")
    ax_mom.set_title("Mom toy scaling")
    ax_mom.legend()

    fig.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), "toy_logscale_dynamic_comparison.png")
    fig.savefig(out_path, dpi=200)
    print(f"[DEMO] Saved toy logscale dynamic comparison figure to: {out_path}")


if __name__ == "__main__":
    main()
