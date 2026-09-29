import os
from typing import Dict, Mapping

import numpy as np
import matplotlib.pyplot as plt


ScalarStats = Mapping[int, Mapping[str, float]]


def _prepare_series(stats: ScalarStats, keys=("median", "mean", "max")):
    """Convert per-bin scalar statistics into x-values and named series.

    Args:
        stats: Mapping from integer log10(|true|) bin to a dict with keys
            like "min", "median", "mean", "max" and float values.
        keys: Ordered sequence of statistic names to extract.

    Returns:
        tuple (x, series) where x is a 1D np.ndarray of sorted bin edges and
        series is a dict mapping each key in `keys` to a 1D np.ndarray of the
        corresponding values aligned with x.
    """
    if not stats:
        return np.array([], dtype=float), {k: np.array([], dtype=float) for k in keys}

    sorted_bins = sorted(stats.keys())
    x = np.asarray(sorted_bins, dtype=float)
    series: Dict[str, np.ndarray] = {}
    for name in keys:
        vals = [float(stats[b].get(name, np.nan)) for b in sorted_bins]
        series[name] = np.asarray(vals, dtype=float)
    return x, series


def plot_grad_bin_statistics(
    step: int,
    ham_stats: ScalarStats,
    mom_stats: ScalarStats,
    output_dir: str,
    tag: str = "rel",
) -> None:
    """Plot Ham/Mom gradient statistics vs. log10(|true|) bins.

    For each of Ham and Mom, this function creates a line plot over integer
    log10(|true|) bins with curves for the requested statistics (median/mean/max)
    of the gradient magnitude in that bin. Values are shown on a log10 scale for
    readability.

    Args:
        step: Global training/validation step index used in titles/filenames.
        ham_stats: Per-bin statistics for the "Ham" panel.
        mom_stats: Per-bin statistics for the "Mom" panel.
        output_dir: Directory where the figure will be written.
        tag: Short identifier for the loss component (e.g. "rel", "data", "abs").

    The resulting figure is saved under ``output_dir`` with a filename of the
    form ``grad_bins_{tag}_step_XXXXXX.png``.
    """
    os.makedirs(output_dir, exist_ok=True)

    # We visualize median/mean/max only; 'min' is typically very noisy.
    keys = ("median", "mean", "max")
    colors = {
        "median": "tab:blue",
        "mean": "tab:orange",
        "max": "tab:red",
    }
    labels = {
        "median": "median",
        "mean": "mean",
        "max": "max",
    }

    x_ham, ham_series = _prepare_series(ham_stats, keys=keys)
    x_mom, mom_series = _prepare_series(mom_stats, keys=keys)

    if x_ham.size == 0 and x_mom.size == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    def _plot_one(ax, x, series, title: str) -> None:
        if x.size == 0:
            ax.set_title(title + " (no data)")
            ax.set_xlabel("log10(|true|) bin")
            ax.set_ylabel("log10(gradient)")
            return
        eps = 1e-30
        for name in keys:
            y = series[name]
            y_log = np.log10(np.maximum(y, eps))
            ax.plot(x, y_log, marker="o", color=colors[name], label=labels[name])
        ax.set_title(title)
        ax.set_xlabel("log10(|true|) bin")
        ax.set_ylabel("log10(gradient)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    _plot_one(axes[0], x_ham, ham_series, "Ham grad stats")
    _plot_one(axes[1], x_mom, mom_series, "Mom grad stats")

    fig.suptitle(f"{tag} gradient statistics per log10(|true|) bin (step {step})")
    fig.tight_layout(rect=(0, 0.0, 1, 0.95))

    step_safe = int(step) if isinstance(step, (int, np.integer)) else -1
    out_path = os.path.join(output_dir, f"grad_bins_{tag}_step_{step_safe:06d}.png")
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
