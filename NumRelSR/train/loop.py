"""Training and validation loops for the NumRelSR pipeline.

These loops optimize the network output relative to an interpolation baseline
while logging Hamiltonian/Momentum constraint statistics, gradient norms, and
learning-rate schedules.

Momentum is summarized both via its per-voxel Euclidean norm (L2 magnitude)
and, when useful for diagnostics, via separate Cartesian component statistics
(Mx, My, Mz).
"""

import math
import os
import time
import csv
from contextlib import contextmanager

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from tqdm.auto import trange


def _fetch_many(data_all, indices, *, device, dtype=torch.double):
    """Fetch boxes by indices from either an in-memory tensor or a Dataset-like object.

    - If data_all is a torch.Tensor: use advanced indexing.
    - Else if it has get_many(indices): call it and return a tensor.
    """
    if data_all is None:
        raise ValueError("data_all is required for halo expansion, but is None.")
    if isinstance(data_all, torch.Tensor):
        return data_all[indices].to(device, dtype=dtype)
    get_many = getattr(data_all, "get_many", None)
    if callable(get_many):
        t = get_many([int(i) for i in indices])
        return t.to(device, dtype=dtype)
    raise TypeError(f"data_all must be a torch.Tensor or provide get_many(indices). Got: {type(data_all).__name__}")


def _runtime_cache_rows(
        idx_list,
        *,
        cache_index_lookup: torch.Tensor | None,
        ham_true_all_runtime: torch.Tensor | None,
        mom_true_all_runtime: torch.Tensor | None,
        mask_valid_all_runtime: torch.Tensor | None,
        device: torch.device,
):
    """Fetch cached reference constraints/masks directly from resident GPU tensors."""
    if (cache_index_lookup is None or ham_true_all_runtime is None
            or mom_true_all_runtime is None or mask_valid_all_runtime is None):
        return None
    gidx = torch.as_tensor(idx_list, dtype=torch.long, device=device)
    if gidx.numel() == 0:
        return None
    # index_select raises immediately on out-of-range/negative lookup entries;
    # avoid synchronising CUDA with max()/any() checks on every mini-batch.
    rows = cache_index_lookup.index_select(0, gidx)
    return (
        ham_true_all_runtime.index_select(0, rows),
        mom_true_all_runtime.index_select(0, rows),
        mask_valid_all_runtime.index_select(0, rows),
    )


def _model_forward(net, x: torch.Tensor, config: dict):
    """Run the CNN under optional BF16 autocast while keeping FP32 parameters.

    The SuperResolution3DNet adds its small learned correction back to the
    FP64 reference tensor, so the externally visible NR state and all GR
    constraint calculations remain FP64.
    """
    use_bf16 = bool(config.get("cnn_amp_bfloat16", False)) and x.device.type == "cuda"
    if use_bf16:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return net(x)
    return net(x)


def _get_iterative_neighbor_update_enabled(config: dict, phase: str) -> bool:
    """Return whether iterative neighbor-state reuse is enabled for the given phase."""
    base = bool(config.get("use_iterative_neighbor_update", False))
    if phase == "train":
        return bool(config.get("use_iterative_neighbor_update_in_train", base))
    if phase == "val":
        return bool(config.get("use_iterative_neighbor_update_in_val", base))
    return base


def _get_iterative_state_cache(config: dict, phase: str) -> dict[int, torch.Tensor] | None:
    """Return a persistent per-phase box-state cache stored inside config.

    Each entry stores the latest detached prediction for one box index with shape (C, D, H, W).
    The cache persists across batches and across repeated calls to train_loop/val_loop as long as
    the same config dictionary instance is reused by the caller.
    """
    if not _get_iterative_neighbor_update_enabled(config, phase):
        return None
    key = f"__iterative_neighbor_state_cache_{phase}__"
    cache = config.get(key, None)
    if cache is None:
        cache = {}
        config[key] = cache
    if not isinstance(cache, dict):
        raise TypeError(f"Internal cache {key} must be a dict, got {type(cache).__name__}")
    return cache


def _maybe_reset_iterative_state_cache(config: dict, phase: str, cache: dict[int, torch.Tensor] | None) -> None:
    """Optionally clear the iterative cache at the start of each loop call."""
    if cache is None:
        return
    reset_each_loop = bool(config.get("reset_iterative_neighbor_cache_each_loop", False))
    if phase == "train":
        reset_each_loop = bool(config.get("reset_iterative_neighbor_cache_each_train_loop", reset_each_loop))
    elif phase == "val":
        reset_each_loop = bool(config.get("reset_iterative_neighbor_cache_each_val_loop", reset_each_loop))
    if reset_each_loop:
        cache.clear()


def _get_iterative_update_mode(config: dict, phase: str) -> str:
    """Return iterative neighbor update mode for the given phase.

    Modes
    -----
    online:
        New predictions are written immediately and may be reused by later batches in the same loop.
    synchronous:
        The loop reads from a frozen snapshot taken at the start of the loop and writes updates to a
        separate cache that becomes active only after the full loop finishes.
    """
    mode = str(config.get("iterative_neighbor_update_mode", "online")).strip().lower()
    phase_key = f"iterative_neighbor_update_mode_in_{phase}"
    if phase_key in config:
        mode = str(config.get(phase_key, mode)).strip().lower()
    if mode not in {"online", "synchronous"}:
        raise ValueError(
            f"Unsupported iterative_neighbor_update_mode={mode!r}. Use 'online' or 'synchronous'."
        )
    return mode


def _copy_state_cache(cache: dict[int, torch.Tensor] | None) -> dict[int, torch.Tensor] | None:
    """Deep-copy an iterative state cache, preserving tensor values by clone()."""
    if cache is None:
        return None
    return {int(k): v.clone() for k, v in cache.items()}


def _prepare_iterative_state_caches(config: dict, phase: str):
    """Prepare read/write caches for iterative state reuse.

    Returns
    -------
    persistent_cache, read_cache, write_cache, mode
    """
    persistent_cache = _get_iterative_state_cache(config, phase)
    _maybe_reset_iterative_state_cache(config, phase, persistent_cache)
    mode = _get_iterative_update_mode(config, phase)

    if persistent_cache is None:
        return None, None, None, mode

    if mode == "online":
        return persistent_cache, persistent_cache, persistent_cache, mode

    read_cache = _copy_state_cache(persistent_cache)
    write_cache = _copy_state_cache(persistent_cache)
    return persistent_cache, read_cache, write_cache, mode


def _finalize_iterative_state_caches(
        persistent_cache: dict[int, torch.Tensor] | None,
        write_cache: dict[int, torch.Tensor] | None,
        *,
        mode: str,
) -> None:
    """Commit synchronous-loop updates at loop end."""
    if persistent_cache is None or write_cache is None:
        return
    if mode != "synchronous":
        return
    persistent_cache.clear()
    persistent_cache.update(write_cache)


def _fetch_many_with_state_cache(
        data_all,
        indices,
        *,
        device,
        dtype=torch.double,
        state_cache: dict[int, torch.Tensor] | None = None,
        blend: float = 1.0,
):
    """Fetch boxes and, when available, replace/blend them with cached updated states.

    Parameters
    ----------
    state_cache:
        Maps global box index -> latest detached predicted box tensor of shape (C, D, H, W).
    blend:
        1.0 means fully use the cached updated state when available.
        0.0 means ignore cache and use raw data.
        Intermediate values linearly blend raw and cached states.
    """
    raw = _fetch_many(data_all, indices, device=device, dtype=dtype)
    if state_cache is None or len(indices) == 0:
        return raw

    blend = float(blend)
    if blend <= 0.0:
        return raw
    if blend > 1.0:
        blend = 1.0

    out = raw.clone()
    for bi, idx in enumerate(indices):
        cached = state_cache.get(int(idx), None)
        if cached is None:
            continue
        cached_t = cached.to(device=device, dtype=dtype)
        if tuple(cached_t.shape) != tuple(out[bi].shape):
            raise ValueError(
                f"Cached box shape mismatch for idx={int(idx)}: cache={tuple(cached_t.shape)} vs raw={tuple(out[bi].shape)}"
            )
        if blend >= 1.0:
            out[bi] = cached_t
        else:
            out[bi] = (1.0 - blend) * out[bi] + blend * cached_t
    return out


def _update_iterative_state_cache(
        state_cache: dict[int, torch.Tensor] | None,
        indices,
        boxes: torch.Tensor,
        *,
        cache_on_cpu: bool = True,
) -> None:
    """Write the latest predicted boxes into the persistent iterative cache."""
    if state_cache is None:
        return
    if boxes.dim() != 5:
        raise ValueError(f"boxes must be 5D (B, C, D, H, W), got shape {tuple(boxes.shape)}")
    if len(indices) != int(boxes.shape[0]):
        raise ValueError(f"indices length {len(indices)} does not match batch size {int(boxes.shape[0])}")

    det = boxes.detach()
    if cache_on_cpu:
        det = det.to(device='cpu', dtype=torch.double)
    for bi, idx in enumerate(indices):
        state_cache[int(idx)] = det[bi].clone()


from gr_core.GeneralRelativity_IC.Utils import TensorDict, cut_ghosts, keys
from gr_core.GeneralRelativity_IC.FourthOrderDerivatives import diff1, diff2
from gr_core.GeneralRelativity_IC.TensorAlgebra import compute_christoffel
from gr_core.GeneralRelativity_IC.Constraints import constraint_equations

from NumRelSR.utils import crop_data_to_physical_region, compute_constraints_physical_region
from NumRelSR.utils.constraints import (
    _build_halo_patches,
    _center_crop_5d,
    _expand_indices,
    _extract_neighbor_faces,
)
from NumRelSR.utils.channel_utils import apply_physical_postprocess

# ----------------------------
# Helpers
# ----------------------------


class _TrainingBatchProfiler:
    """Low-overhead stage timing using CUDA events.

    Events are recorded around stages without synchronising.  A single
    synchronisation is performed at the end of a *profiled* batch.  This is
    intentionally separate from the memory logger, which synchronises much
    more frequently.
    """

    def __init__(self, *, active: bool, device, csv_path: str | None, outer_step: int,
                 batch_i: int, global_batch: int, rank: int, center_boxes: int,
                 extra_boxes: int):
        self.active = bool(active)
        self.device = torch.device(device)
        self.csv_path = csv_path
        self.outer_step = int(outer_step)
        self.batch_i = int(batch_i)
        self.global_batch = int(global_batch)
        self.rank = int(rank)
        self.center_boxes = int(center_boxes)
        self.extra_boxes = int(extra_boxes)
        self.events: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
        self.cpu_times: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        if not self.active:
            yield
            return
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                self.events[name] = (start, end)
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                self.cpu_times[name] = (time.perf_counter() - t0) * 1000.0

    def finish(self) -> dict[str, float]:
        if not self.active:
            return {}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            timings = {name: float(a.elapsed_time(b)) for name, (a, b) in self.events.items()}
        else:
            timings = dict(self.cpu_times)

        total_ms = float(sum(timings.values()))
        row = {
            "outer_step": self.outer_step,
            "batch_i": self.batch_i,
            "global_batch": self.global_batch,
            "rank": self.rank,
            "center_boxes": self.center_boxes,
            "extra_neighbor_boxes": self.extra_boxes,
            "profiled_total_ms": total_ms,
            **{f"{k}_ms": v for k, v in timings.items()},
        }

        if self.rank == 0:
            msg = " ".join(f"{k}={v:.1f}ms" for k, v in timings.items())
            print(
                f"[PROFILE] step={self.outer_step} batch={self.batch_i} "
                f"center={self.center_boxes} extra_neigh={self.extra_boxes} {msg}"
            )
            if self.csv_path:
                os.makedirs(os.path.dirname(os.path.abspath(self.csv_path)) or ".", exist_ok=True)
                exists = os.path.exists(self.csv_path)
                # Use a stable superset of stage columns so later rows remain parseable.
                stages = [
                    "center_fetch", "center_forward", "postprocess", "neighbor_forward",
                    "mask_halo", "constraints", "loss_gradnorm", "backward", "optimizer",
                ]
                fields = [
                             "outer_step", "batch_i", "global_batch", "rank", "center_boxes",
                             "extra_neighbor_boxes", "profiled_total_ms",
                         ] + [f"{k}_ms" for k in stages]
                with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                    if not exists:
                        writer.writeheader()
                    writer.writerow(row)
        return timings


def _make_training_profiler(config: dict, *, device, outer_step: int, batch_i: int,
                            rank: int, center_boxes: int, extra_boxes: int):
    g = int(config.get("__profile_global_batch", 0))
    config["__profile_global_batch"] = g + 1
    enabled = bool(config.get("profile_training_stages", False))
    warmup = max(0, int(config.get("profile_warmup_batches", 2)))
    every = max(1, int(config.get("profile_every_batches", 20)))
    max_batches = int(config.get("profile_max_batches", 20))
    profiled = int(config.get("__profiled_batch_count", 0))
    active = enabled and g >= warmup and ((g - warmup) % every == 0)
    if max_batches >= 0 and profiled >= max_batches:
        active = False
    if active:
        config["__profiled_batch_count"] = profiled + 1
    return _TrainingBatchProfiler(
        active=active,
        device=device,
        csv_path=config.get("__training_timing_csv", None),
        outer_step=outer_step,
        batch_i=batch_i,
        global_batch=g,
        rank=rank,
        center_boxes=center_boxes,
        extra_boxes=extra_boxes,
    )


def _select_gradnorm_parameters(net, config: dict):
    """Return the small shared-parameter set used for gradient normalisation."""
    if not bool(config.get("use_grad_norm", False)):
        return None
    base = net.module if hasattr(net, "module") else net
    scope = str(config.get("grad_norm_parameter_scope", "all")).strip().lower()
    if scope in {"prediction", "center_prediction", "output"}:
        return None
    if scope == "all":
        params = list(base.parameters())
    elif scope in {"last_block_tail", "last+tail", "body_tail"}:
        params = []
        body = getattr(base, "body", None)
        if body is not None and len(body) > 0:
            params.extend(list(body[-1].parameters()))
        tail = getattr(base, "tail", None)
        if tail is not None:
            params.extend(list(tail.parameters()))
    else:  # default: tail only
        tail = getattr(base, "tail", None)
        params = list(tail.parameters()) if tail is not None else list(base.parameters())
    params = [p for p in params if p.requires_grad]
    if not params:
        raise RuntimeError(f"GradNorm parameter scope {scope!r} selected no trainable parameters.")
    return params

def _dist_on(distributed: bool, world_size: int) -> bool:
    return (
            distributed
            and world_size > 1
            and dist.is_available()
            and dist.is_initialized()
    )

def _downsample_1d_tensor(z: torch.Tensor, max_points: int | None) -> torch.Tensor:
    """Randomly downsample a 1D tensor to at most max_points elements (device-aware)."""
    z = z.view(-1)
    if max_points is None:
        return z
    max_points = int(max_points)
    if max_points <= 0 or z.numel() <= max_points:
        return z
    idx = torch.randperm(z.numel(), device=z.device)[:max_points]
    return z[idx]

def _bounded_accumulate_1d(
        res: torch.Tensor | None, new: torch.Tensor | None, max_points: int | None
) -> torch.Tensor | None:
    """Append new into res (both 1D-ish), then keep at most max_points via random downsampling."""
    if new is None:
        return res
    new = new.view(-1)
    if res is None or res.numel() == 0:
        res2 = new
    else:
        res2 = torch.cat([res.view(-1), new], dim=0)
    return _downsample_1d_tensor(res2, max_points)

def _masked_flatten(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Flatten x and apply boolean mask (mask is broadcast/reshaped as needed)."""
    x = x.reshape(-1)
    if mask is None:
        return x
    m = mask
    if not torch.is_tensor(m):
        return x
    if m.dtype != torch.bool:
        m = m.bool()
    m = m.to(device=x.device).reshape(-1)
    if m.numel() != x.numel():
        raise ValueError(f"mask size mismatch: mask={m.numel()} vs x={x.numel()}")
    if m.any():
        return x[m]
    return x.new_empty((0,))


def _parse_optional_float_config_value(value, key_name: str) -> float | None:
    """Parse optional float values from config.

    Accepts Python None, YAML null, and string forms like "none"/"null"/"".
    """
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"", "none", "null"}:
            return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key_name} must be a float or null, got {value!r}") from exc


def _get_config_value_with_aliases(
        config: dict,
        primary_key: str,
        legacy_keys: tuple[str, ...],
        default=None,
):
    """Read a config value from the preferred key, with optional legacy aliases."""
    if primary_key in config:
        return config[primary_key], primary_key
    for key in legacy_keys:
        if key in config:
            return config[key], key
    return default, None


def _build_effective_constraint_mask(
        y_true_center: torch.Tensor,
        mask_valid_batch: torch.Tensor | None,
        config: dict,
        *,
        device: torch.device,
) -> torch.Tensor | None:
    """Build the final boolean mask for both constraint terms and data term.

    final_mask = mask_valid_batch & channel_range_mask

    where channel_range_mask keeps points satisfying
        range_mask_min <= selected_channel <= range_mask_max
    for any bound that is provided. If one bound is omitted, the interval stays
    open on that side.

    Safety behavior:
    - If channel range mask is disabled, return mask_valid_batch directly.
    - If the combined mask becomes all-False for the whole batch, fall back to
      mask_valid_batch when possible, otherwise raise an error.
    """
    base_mask = None
    if mask_valid_batch is not None:
        base_mask = mask_valid_batch.to(device=device, dtype=torch.bool)

    use_channel_range_mask_value, _ = _get_config_value_with_aliases(
        config,
        "use_channel_range_mask",
        ("use_chi_hard_mask",),
        False,
    )
    use_channel_range_mask = bool(use_channel_range_mask_value)
    if not use_channel_range_mask:
        return base_mask

    range_mask_channel_value, _ = _get_config_value_with_aliases(
        config,
        "range_mask_channel",
        ("chi_hard_mask_channel",),
        0,
    )
    range_mask_channel = int(range_mask_channel_value)

    range_mask_min_value, _ = _get_config_value_with_aliases(
        config,
        "range_mask_min",
        ("chi_hard_mask_min",),
        0.1,
    )
    range_mask_min = _parse_optional_float_config_value(
        range_mask_min_value,
        "range_mask_min",
    )

    range_mask_max_value, _ = _get_config_value_with_aliases(
        config,
        "range_mask_max",
        ("chi_hard_mask_max",),
        None,
    )
    range_mask_max = _parse_optional_float_config_value(
        range_mask_max_value,
        "range_mask_max",
    )

    if (
            range_mask_min is not None
            and range_mask_max is not None
            and range_mask_min > range_mask_max
    ):
        raise ValueError(
            f"Invalid channel range mask: min={range_mask_min} > max={range_mask_max}."
        )

    if range_mask_min is None and range_mask_max is None:
        return base_mask

    if y_true_center.dim() != 5:
        raise ValueError(
            f"y_true_center must have shape (B, C, D, H, W), got {tuple(y_true_center.shape)}"
        )

    if not (0 <= range_mask_channel < y_true_center.shape[1]):
        raise ValueError(
            f"range_mask_channel={range_mask_channel} is out of range for input with "
            f"{y_true_center.shape[1]} channels."
        )

    selected_channel = y_true_center[:, range_mask_channel, ...]
    channel_range_mask = torch.ones_like(selected_channel, dtype=torch.bool, device=selected_channel.device)
    if range_mask_min is not None:
        channel_range_mask = channel_range_mask & (selected_channel >= range_mask_min)
    if range_mask_max is not None:
        channel_range_mask = channel_range_mask & (selected_channel <= range_mask_max)

    if base_mask is None:
        final_mask = channel_range_mask
    else:
        if base_mask.shape != channel_range_mask.shape:
            raise ValueError(
                f"mask_valid_batch shape {tuple(base_mask.shape)} does not match "
                f"channel_range_mask shape {tuple(channel_range_mask.shape)}"
            )
        final_mask = base_mask & channel_range_mask

    if not final_mask.any():
        if base_mask is not None and base_mask.any():
            return base_mask
        raise ValueError(
            "Channel range mask removed all points in the current batch. "
            "Please relax range_mask_min / range_mask_max or disable use_channel_range_mask."
        )

    return final_mask

# ---- exact distributed reductions for constraint monitoring (global, strict) ----
# We track:
#   cnt        = N
#   sum_abs    = sum |c|
#   sum_sq     = sum c^2
#   abs_max    = max |c|
#   abs_min    = min |c|
# From these we compute:
#   l2_rms     = sqrt(sum_sq / cnt)
#   abs_mean   = sum_abs / cnt

def _init_reduction_stats(device: torch.device) -> dict[str, torch.Tensor]:
    """Stats container for exact distributed reductions in absolute domain."""
    return {
        "cnt": torch.zeros((), device=device, dtype=torch.float64),
        "sum_abs": torch.zeros((), device=device, dtype=torch.float64),
        "sum_sq": torch.zeros((), device=device, dtype=torch.float64),
        "abs_max": torch.tensor(-float("inf"), device=device, dtype=torch.float64),
        "abs_min": torch.tensor(+float("inf"), device=device, dtype=torch.float64),
    }

def _update_reduction_stats(stats: dict[str, torch.Tensor], x1d: torch.Tensor) -> None:
    """Update stats with a 1D tensor x1d."""
    if x1d is None or x1d.numel() == 0:
        return
    x64 = x1d.detach().to(torch.float64)
    ax = x64.abs()
    stats["cnt"] += float(x64.numel())
    stats["sum_abs"] += ax.sum()
    stats["sum_sq"] += (x64 * x64).sum()
    stats["abs_max"] = torch.maximum(stats["abs_max"], ax.max())
    stats["abs_min"] = torch.minimum(stats["abs_min"], ax.min())

def _allreduce_reduction_stats(stats: dict[str, torch.Tensor], distributed: bool, world_size: int) -> None:
    """All-reduce the stats to global exact values."""
    if not _dist_on(distributed, world_size):
        return
    dist.all_reduce(stats["cnt"], op=dist.ReduceOp.SUM)
    dist.all_reduce(stats["sum_abs"], op=dist.ReduceOp.SUM)
    dist.all_reduce(stats["sum_sq"], op=dist.ReduceOp.SUM)
    dist.all_reduce(stats["abs_max"], op=dist.ReduceOp.MAX)
    dist.all_reduce(stats["abs_min"], op=dist.ReduceOp.MIN)

def _finalize_reduction_stats(stats: dict[str, torch.Tensor]) -> tuple[float, float, float, float]:
    """Return (l2_rms, abs_mean, abs_max, abs_min) as Python floats."""
    cnt = float(stats["cnt"].item())
    if cnt <= 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    abs_mean = float((stats["sum_abs"] / (stats["cnt"] + 1e-12)).item())
    l2_rms = float(torch.sqrt(stats["sum_sq"] / (stats["cnt"] + 1e-12)).item())
    abs_max = float(stats["abs_max"].item())
    abs_min = float(stats["abs_min"].item())
    return l2_rms, abs_mean, abs_max, abs_min

def _compute_res_scale(step: int, config: dict | None = None) -> float:
    """Return the residual-block scale for the current training step.

    ``res_scale_mode: fixed`` keeps the architecture stationary throughout
    training and uses ``res_scale_fixed`` (default 1.0).  The legacy dynamic
    schedule is still available with ``res_scale_mode: schedule``.
    """
    cfg = {} if config is None else config
    mode = str(cfg.get("res_scale_mode", "schedule")).strip().lower()

    if mode == "fixed":
        value = float(cfg.get("res_scale_fixed", 1.0))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"res_scale_fixed must be a finite positive number, got {value!r}."
            )
        return value

    if mode != "schedule":
        raise ValueError(
            f"Unsupported res_scale_mode={mode!r}. Use 'fixed' or 'schedule'."
        )

    # Original dynamic schedule retained for reproducibility.
    if step <= 200:
        t = max(step, 0) / 200.0
        start, end = 0.1, 1.0
    elif step <= 10200:
        t = (step - 200) / 10000.0
        start, end = 1.0, 1.3
    else:
        return 1.3
    return end + (start - end) * 0.5 * (1.0 + math.cos(math.pi * t))

def _update_res_scale(net: torch.nn.Module, step: int, config: dict | None = None) -> float:
    res_scale = _compute_res_scale(step, config)
    for m in net.modules():
        if hasattr(m, "res_scale"):
            m.res_scale = res_scale
    return res_scale


CHANNEL_INDEX_TO_NAME = {
    0: "chi",
    1: "h11",
    2: "h12",
    3: "h13",
    4: "h22",
    5: "h23",
    6: "h33",
    7: "K",
    8: "A11",
    9: "A12",
    10: "A13",
    11: "A22",
    12: "A23",
    13: "A33",
    14: "Theta",
    15: "Gamma1",
    16: "Gamma2",
    17: "Gamma3",
    18: "lapse",
    19: "shift1",
    20: "shift2",
    21: "shift3",
    22: "B1",
    23: "B2",
    24: "B3",
    25: "phi_Re",
    26: "phi_Im",
    27: "Pi_Re",
    28: "Pi_Im",
}


def _resolve_important_info_dir(config: dict) -> str:
    """Choose an output directory for important_info.dat."""
    for key in ("save_dir", "output_dir", "model_dir", "run_dir", "logs_dir"):
        value = config.get(key, None)
        if isinstance(value, str) and value.strip():
            return value
    return "."


def append_important_info(config: dict, text: str, filename: str = "important_info.dat") -> None:
    """Append one line to a fixed runtime info file.

    Only rank 0 writes in distributed mode, preventing duplicated lines.
    """
    if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
        return

    out_dir = _resolve_important_info_dir(config)
    os.makedirs(out_dir, exist_ok=True)

    file_path = os.path.join(out_dir, filename)
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def _num_voxels_from_5d(x: torch.Tensor) -> int:
    """Return the number of spatial voxels in a (B, C, D, H, W) tensor."""
    if x.dim() != 5:
        raise ValueError(f"Expected a 5D tensor (B, C, D, H, W), got shape {tuple(x.shape)}")
    return int(x.shape[0] * x.shape[2] * x.shape[3] * x.shape[4])


def _count_candidate_points(mask_valid_batch: torch.Tensor | None, y_true_center: torch.Tensor) -> torch.Tensor:
    """Count eligible points without synchronising CUDA to the host."""
    if mask_valid_batch is None:
        return torch.tensor(
            _num_voxels_from_5d(y_true_center), device=y_true_center.device, dtype=torch.int64
        )
    return mask_valid_batch.to(dtype=torch.int64).sum()


def _count_selected_points(
        final_mask_batch: torch.Tensor | None,
        candidate_points: torch.Tensor,
        y_true_center: torch.Tensor,
) -> torch.Tensor:
    """Count participating points without a per-batch ``.item()``."""
    if final_mask_batch is None:
        return candidate_points
    return final_mask_batch.to(dtype=torch.int64).sum()


def _allreduce_int_count(value, device: torch.device, distributed: bool, world_size: int) -> int:
    """All-reduce an integer count and synchronise only once at loop end."""
    if torch.is_tensor(value):
        t = value.detach().to(device=device, dtype=torch.int64).clone()
    else:
        t = torch.tensor(int(value), device=device, dtype=torch.int64)
    if _dist_on(distributed, world_size):
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return int(t.item())


def _channel_indices_to_names(channel_indices) -> list[str]:
    """Translate integer channel indices to human-readable variable names."""
    names = []
    for idx in channel_indices:
        try:
            idx_int = int(idx)
        except Exception:
            names.append(f"unknown({idx})")
            continue
        names.append(CHANNEL_INDEX_TO_NAME.get(idx_int, f"unknown({idx_int})"))
    return names


def _maybe_log_train_channel_info(config: dict, channel_indices) -> None:
    """Log selected training channels once per run."""
    if channel_indices is None:
        return
    if config.get("_logged_train_channel_info", False):
        return

    channel_names = _channel_indices_to_names(channel_indices)
    append_important_info(
        config,
        f"train_variable_channel_indices = {list(channel_indices)}",
    )
    append_important_info(
        config,
        f"train_variable_channel_names = {channel_names}",
    )
    config["_logged_train_channel_info"] = True


# ----------------------------
# Training loop
# ----------------------------

def train_loop(
        net,
        train_loader,
        optimizer,
        my_loss,
        device,
        writer,
        wandb,
        counter,
        config,
        stats_train=None,
        param_logger=None,
        oneoverdx=None,
        data_all: torch.Tensor | None = None,
        neighbor_map: dict[int, dict[str, int | None]] | None = None,
        ham_true_all_runtime: torch.Tensor | None = None,
        mom_true_all_runtime: torch.Tensor | None = None,
        mask_valid_all_runtime: torch.Tensor | None = None,
        cache_index_lookup: torch.Tensor | None = None,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        scheduler=None,
        scheduler_step_per_batch: bool = False,
        max_grad_norm: float | None = None,
        mem_logger=None,
):
    net.train()
    if hasattr(my_loss, "current_step") or hasattr(my_loss, "log_grad_bins"):
        setattr(my_loss, "current_step", counter)

    is_main = (not distributed) or (rank == 0)

    current_res_scale = _update_res_scale(net, counter, config)
    if writer is not None:
        writer.add_scalar("hyperparams/res_scale", current_res_scale, counter)

    total_loss_train = torch.zeros((), device=device, dtype=torch.float64)
    need_grad_stats = (writer is not None) or (stats_train is not None)
    train_scalar_log_every = max(1, int(config.get("train_scalar_log_every", 20)))

    iterative_state_cache, iterative_state_read_cache, iterative_state_write_cache, iterative_state_mode = (
        _prepare_iterative_state_caches(config, "train")
    )
    iterative_state_blend = float(config.get("iterative_neighbor_update_blend", 1.0))
    cache_on_cpu = bool(config.get("iterative_neighbor_cache_on_cpu", True))

    if is_main and not config.get("_logged_iterative_update_mode_train", False):
        append_important_info(
            config,
            f"iterative_neighbor_update_train = enabled={iterative_state_cache is not None}, "
            f"mode={iterative_state_mode}, blend={iterative_state_blend}, cache_on_cpu={cache_on_cpu}",
        )
        config["_logged_iterative_update_mode_train"] = True

    # Global-exact constraint statistics accumulators (predicted constraints).
    ham_stats = _init_reduction_stats(device)
    mom_stats = _init_reduction_stats(device)
    mom_x_stats = _init_reduction_stats(device)
    mom_y_stats = _init_reduction_stats(device)
    mom_z_stats = _init_reduction_stats(device)

    grad_before_sum = torch.zeros((), device=device, dtype=torch.float64)
    grad_after_sum = torch.zeros((), device=device, dtype=torch.float64)
    grad_stat_count = 0

    train_candidate_points_local = torch.zeros((), device=device, dtype=torch.int64)
    train_selected_points_local = torch.zeros((), device=device, dtype=torch.int64)
    gradnorm_static_shared = _select_gradnorm_parameters(net, config)
    gradnorm_scope = str(config.get("grad_norm_parameter_scope", "all")).strip().lower()
    # Optional device-resident accumulation of loss-balance diagnostics.
    # V2-compatible GradNorm reports its detailed weights through last_metrics;
    # newer objectives may additionally expose last_balance_metrics here.
    balance_metric_sums: dict[str, torch.Tensor] = {}
    balance_metric_count = 0

    for batch_i, batch in enumerate(train_loader):
        # Support both data-inclusive batches (y, ham_true, mom_true, mask, idx[, logs])
        # and index-only batches (idx, ham_true, mom_true, mask[, logs]).
        y_batch = None
        ham_true_batch = None
        mom_true_batch = None
        mask_valid_batch = None
        idx_batch = None

        if isinstance(batch, (list, tuple)):
            first = batch[0]
            if torch.is_tensor(first) and first.dim() == 1:
                idx_batch = first
                if len(batch) >= 4:
                    ham_true_batch, mom_true_batch, mask_valid_batch = batch[1], batch[2], batch[3]
            elif len(batch) >= 5:
                y_batch, ham_true_batch, mom_true_batch, mask_valid_batch, idx_batch = (
                    batch[0], batch[1], batch[2], batch[3], batch[4]
                )
            elif len(batch) >= 1:
                y_batch = batch[0]
        else:
            y_batch = batch

        net.train()

        if data_all is None or neighbor_map is None or idx_batch is None:
            raise ValueError("train_loop requires neighbor_map and batch indices for halo expansion (data_all may be a Tensor or Dataset with get_many).")

        idx_list = [int(i) for i in idx_batch]
        resident_rows = _runtime_cache_rows(
            idx_list,
            cache_index_lookup=cache_index_lookup,
            ham_true_all_runtime=ham_true_all_runtime,
            mom_true_all_runtime=mom_true_all_runtime,
            mask_valid_all_runtime=mask_valid_all_runtime,
            device=device,
        )
        if resident_rows is not None:
            ham_true_batch, mom_true_batch, mask_valid_batch = resident_rows
        idx_set = set(idx_list)
        ext_indices, idx_to_pos = _expand_indices(idx_list, neighbor_map)
        neighbor_indices = [i for i in ext_indices if i not in idx_set]
        stage_profiler = _make_training_profiler(
            config, device=device, outer_step=counter, batch_i=batch_i, rank=rank,
            center_boxes=len(idx_list), extra_boxes=len(neighbor_indices),
        )

        context_ghost = int(config.get("context_ghost", 3))
        constraint_ghost = 3
        physical_spatial_size = 16
        constraint_compute_device = config.get("constraint_compute_device", None)
        neighbor_requires_grad = bool(config.get("neighbor_requires_grad", True))
        neighbor_checkpoint = bool(config.get("neighbor_checkpoint", True))

        # Center + unique-neighbour prediction.  The optimized path fetches and
        # forwards every required box exactly once.  This removes the historical
        # center/neighbor duplicate scheduling and maximises GPU batch size.
        channel_indices = config.get("train_variable_channel_indices", None)
        _maybe_log_train_channel_info(config, channel_indices)
        unified_forward = bool(config.get("unified_center_neighbor_forward", True)) and neighbor_requires_grad

        if unified_forward:
            with stage_profiler.stage("center_fetch"):
                y_ext = _fetch_many_with_state_cache(
                    data_all,
                    ext_indices,
                    device=device,
                    dtype=torch.double,
                    state_cache=iterative_state_read_cache,
                    blend=iterative_state_blend,
                )
                X_ext = y_ext[:, :, ::config["downsample"], ::config["downsample"], ::config["downsample"]]

            if mem_logger is not None:
                mem_logger.reset_peak()
            with stage_profiler.stage("center_forward"):
                forward_bs = int(config.get("unified_forward_batch_size", 0))
                if forward_bs <= 0:
                    forward_bs = len(ext_indices)
                pred_chunks = []
                interp_chunks = []
                for fs in range(0, len(ext_indices), forward_bs):
                    x_chunk = X_ext[fs:fs + forward_bs]
                    if neighbor_checkpoint:
                        def _net_pair(inp: torch.Tensor):
                            return _model_forward(net, inp, config)
                        pred_chunk, interp_chunk = checkpoint.checkpoint(
                            _net_pair, x_chunk, use_reentrant=False
                        )
                    else:
                        pred_chunk, interp_chunk = _model_forward(net, x_chunk, config)
                    pred_chunks.append(pred_chunk)
                    interp_chunks.append(interp_chunk)
                y_pred_ext = torch.cat(pred_chunks, dim=0)
                y_interp_ext = torch.cat(interp_chunks, dim=0)
            if mem_logger is not None:
                mem_logger.log(counter, f"train/b{batch_i}/forward_extended")

            y_pred_ext = _center_crop_5d(y_pred_ext, physical_spatial_size)
            y_interp_ext = _center_crop_5d(y_interp_ext, physical_spatial_size)
            with stage_profiler.stage("postprocess"):
                y_pred_ext = apply_physical_postprocess(
                    pred=y_pred_ext,
                    ref=y_ext,
                    train_channel_indices=channel_indices,
                    use_unit_det_projection=bool(config.get("use_unit_det_projection", False)),
                    use_traceless_projection=bool(config.get("use_traceless_projection", False)),
                )

            center_pos = torch.as_tensor(
                [idx_to_pos[int(i)] for i in idx_list],
                dtype=torch.long,
                device=y_pred_ext.device,
            )
            y_center = y_ext.index_select(0, center_pos)
            y_pred_center = y_pred_ext.index_select(0, center_pos)
            y_interp_center = y_interp_ext.index_select(0, center_pos)

            inner_size = int(y_pred_center.shape[2])
            if int(y_center.shape[2]) != inner_size:
                raise ValueError(
                    f"[train_loop] size mismatch: y_center={int(y_center.shape[2])} vs y_pred_center={inner_size}"
                )

            neighbor_faces: dict[int, dict[str, torch.Tensor]] = {}
            with stage_profiler.stage("neighbor_forward"):
                for pos, idx in enumerate(ext_indices):
                    neighbor_faces[int(idx)] = _extract_neighbor_faces(
                        y_pred_ext[pos], inner_size=inner_size, ghost=constraint_ghost
                    )
                _update_iterative_state_cache(
                    iterative_state_write_cache,
                    ext_indices,
                    y_pred_ext,
                    cache_on_cpu=cache_on_cpu,
                )
            del X_ext, y_pred_ext, y_interp_ext, y_ext
        else:
            # Compatibility path for configurations that intentionally detach
            # neighbour predictions from the gradient graph.
            with stage_profiler.stage("center_fetch"):
                y_center = _fetch_many_with_state_cache(
                    data_all,
                    idx_list,
                    device=device,
                    dtype=torch.double,
                    state_cache=iterative_state_read_cache,
                    blend=iterative_state_blend,
                )
                X_center = y_center[:, :, ::config["downsample"], ::config["downsample"], ::config["downsample"]]

            if mem_logger is not None:
                mem_logger.reset_peak()
            with stage_profiler.stage("center_forward"):
                y_pred_center, y_interp_center = _model_forward(net, X_center, config)
            if mem_logger is not None:
                mem_logger.log(counter, f"train/b{batch_i}/forward")

            y_pred_center = _center_crop_5d(y_pred_center, physical_spatial_size)
            y_interp_center = _center_crop_5d(y_interp_center, physical_spatial_size)
            with stage_profiler.stage("postprocess"):
                y_pred_center = apply_physical_postprocess(
                    pred=y_pred_center,
                    ref=y_center,
                    train_channel_indices=channel_indices,
                    use_unit_det_projection=bool(config.get("use_unit_det_projection", False)),
                    use_traceless_projection=bool(config.get("use_traceless_projection", False)),
                )

            inner_size = int(y_pred_center.shape[2])
            if int(y_center.shape[2]) != inner_size:
                raise ValueError(
                    f"[train_loop] size mismatch: y_center={int(y_center.shape[2])} vs y_pred_center={inner_size}"
                )

            neighbor_faces: dict[int, dict[str, torch.Tensor]] = {}
            for bi, idx in enumerate(idx_list):
                neighbor_faces[int(idx)] = _extract_neighbor_faces(
                    y_pred_center[bi], inner_size=inner_size, ghost=constraint_ghost
                )
            _update_iterative_state_cache(
                iterative_state_write_cache,
                idx_list,
                y_pred_center,
                cache_on_cpu=cache_on_cpu,
            )

            with stage_profiler.stage("neighbor_forward"):
                if len(neighbor_indices) > 0:
                    neigh_bs = max(int(config.get("neighbor_forward_batch_size", len(idx_list))), 1)
                    with torch.no_grad():
                        for ns in range(0, len(neighbor_indices), neigh_bs):
                            chunk = neighbor_indices[ns: ns + neigh_bs]
                            y_neigh = _fetch_many_with_state_cache(
                                data_all,
                                chunk,
                                device=device,
                                dtype=torch.double,
                                state_cache=iterative_state_read_cache,
                                blend=iterative_state_blend,
                            )
                            X_neigh = y_neigh[:, :, ::config["downsample"], ::config["downsample"], ::config["downsample"]]
                            y_pred_neigh, _ = _model_forward(net, X_neigh, config)
                            y_pred_neigh = _center_crop_5d(y_pred_neigh, physical_spatial_size)
                            y_pred_neigh = apply_physical_postprocess(
                                pred=y_pred_neigh,
                                ref=y_neigh,
                                train_channel_indices=channel_indices,
                                use_unit_det_projection=bool(config.get("use_unit_det_projection", False)),
                                use_traceless_projection=bool(config.get("use_traceless_projection", False)),
                            )
                            _update_iterative_state_cache(
                                iterative_state_write_cache,
                                chunk,
                                y_pred_neigh,
                                cache_on_cpu=cache_on_cpu,
                            )
                            for ni, idx in enumerate(chunk):
                                neighbor_faces[int(idx)] = _extract_neighbor_faces(
                                    y_pred_neigh[ni], inner_size=inner_size, ghost=constraint_ghost
                                )
                            del y_neigh, X_neigh, y_pred_neigh
            del X_center

        y_pred = y_pred_center
        y_interp = y_interp_center
        mask_valid_batch = mask_valid_batch.to(device) if mask_valid_batch is not None else None

        with stage_profiler.stage("mask_halo"):
            y_true_center = _center_crop_5d(y_center, inner_size)
            final_mask_batch = _build_effective_constraint_mask(
                y_true_center=y_true_center,
                mask_valid_batch=mask_valid_batch,
                config=config,
                device=device,
            )
            candidate_points_batch = _count_candidate_points(mask_valid_batch, y_true_center)
            selected_points_batch = _count_selected_points(final_mask_batch, candidate_points_batch, y_true_center)
            train_candidate_points_local += candidate_points_batch
            train_selected_points_local += selected_points_batch

            # Build halo patches and compute constraints on the physical region.
            halo_patches = _build_halo_patches(
                y_pred_center,
                idx_list,
                neighbor_faces,
                neighbor_map,
                inner_size=inner_size,
                ghost=constraint_ghost,
            )

        if mem_logger is not None:
            mem_logger.reset_peak()
        with stage_profiler.stage("constraints"):
            ham_pred, mom_pred = compute_constraints_physical_region(
                halo_patches,
                oneoverdx=oneoverdx,
                precision=torch.float64,
                compute_device=constraint_compute_device,
                return_device=device,
                variable_set=config.get("variable_set", None),
                scalar_mass=float(config.get("scalar_mass", 1.0)),
                G_Newton=float(config.get("G_Newton", 1.0)),
                use_sparse_derivatives=bool(config.get("use_sparse_constraint_derivatives", True)),
            )
        if mem_logger is not None:
            mem_logger.log(counter, f"train/b{batch_i}/constraints")

        # Update global-exact stats (predicted constraints).
        # Ham: signed scalar -> stats keep |Ham| extrema, but L2 uses Ham^2.
        ham_vals = _masked_flatten(ham_pred, final_mask_batch)
        _update_reduction_stats(ham_stats, ham_vals)

        # Mom: keep both the usual per-voxel magnitude summary and
        # component-wise diagnostics for geometry-aware analysis.
        if mom_pred is not None:
            if mom_pred.dim() == ham_pred.dim() + 1:
                mom_mag = torch.linalg.norm(mom_pred, dim=-1)
                mom_x_vals = _masked_flatten(mom_pred[..., 0], final_mask_batch)
                mom_y_vals = _masked_flatten(mom_pred[..., 1], final_mask_batch)
                mom_z_vals = _masked_flatten(mom_pred[..., 2], final_mask_batch)
                _update_reduction_stats(mom_x_stats, mom_x_vals)
                _update_reduction_stats(mom_y_stats, mom_y_vals)
                _update_reduction_stats(mom_z_stats, mom_z_vals)
            else:
                mom_mag = mom_pred
            mom_vals = _masked_flatten(mom_mag, final_mask_batch)
            _update_reduction_stats(mom_stats, mom_vals)

        # Loss (optimize relative to interpolation baseline).
        if mem_logger is not None:
            mem_logger.reset_peak()
        gradnorm_shared = (
            [y_pred_center]
            if bool(config.get("use_grad_norm", False)) and gradnorm_scope in {"prediction", "center_prediction", "output"}
            else gradnorm_static_shared
        )
        with stage_profiler.stage("loss_gradnorm"):
            loss_train, ham_max_train, mom_max_train, ham_min_train, mom_min_train = my_loss(
                y_pred,
                y_true_center,
                ham_true_cached=ham_true_batch,
                mom_true_cached=mom_true_batch,
                shared_parameters=gradnorm_shared,
                ham_pred_override=ham_pred,
                mom_pred_override=mom_pred,
                constraint_mask=final_mask_batch,
                collect_metrics=False,
            )
        if mem_logger is not None:
            mem_logger.log(counter, f"train/b{batch_i}/loss")

        balance_diag = getattr(my_loss, "last_balance_metrics", None)
        if balance_diag:
            for key, value in balance_diag.items():
                if not torch.is_tensor(value) or value.numel() != 1:
                    continue
                v = value.detach().to(device=device, dtype=torch.float64)
                if key in balance_metric_sums:
                    balance_metric_sums[key] = balance_metric_sums[key] + v
                else:
                    balance_metric_sums[key] = v.clone()
            balance_metric_count += 1

        batch_loss_scalar = None
        if writer is not None and (batch_i % train_scalar_log_every == 0):
            batch_loss_scalar = float(loss_train.detach().item())
            writer.add_scalar("loss/total_train", batch_loss_scalar, counter)

        # Backward
        if mem_logger is not None:
            mem_logger.reset_peak()
        with stage_profiler.stage("backward"):
            loss_train.backward()
        if mem_logger is not None:
            mem_logger.log(counter, f"train/b{batch_i}/backward")

        # Grad norms.  Keep the values as device tensors for epoch statistics so
        # ordinary batches do not force a CUDA -> host synchronisation.  We only
        # materialise Python scalars at the configured sparse logging interval.
        if need_grad_stats:
            if max_grad_norm is not None and max_grad_norm > 0:
                # clip_grad_norm_ already computes the global pre-clip norm.
                # The post-clip norm follows analytically, so do not rescan all
                # parameters and synchronise once per parameter.
                total_norm_t = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), max_norm=max_grad_norm
                )
                if not torch.is_tensor(total_norm_t):
                    total_norm_t = torch.as_tensor(total_norm_t, device=device, dtype=torch.float64)
                else:
                    total_norm_t = total_norm_t.detach().to(device=device, dtype=torch.float64)
                max_norm_t = total_norm_t.new_tensor(float(max_grad_norm))
                total_norm_after_t = torch.minimum(total_norm_t, max_norm_t)
            else:
                grad_norms = [p.grad.detach().norm(2) for p in net.parameters() if p.grad is not None]
                if grad_norms:
                    total_norm_t = torch.linalg.vector_norm(torch.stack(grad_norms), ord=2).to(torch.float64)
                else:
                    total_norm_t = torch.zeros((), device=device, dtype=torch.float64)
                total_norm_after_t = total_norm_t

            grad_before_sum = grad_before_sum + total_norm_t
            grad_after_sum = grad_after_sum + total_norm_after_t
            grad_stat_count += 1

            if writer is not None and (batch_i % train_scalar_log_every == 0):
                total_norm_scalar = float(total_norm_t.item())
                total_norm_after_scalar = float(total_norm_after_t.item())
                writer.add_scalar("grad_norm/train_before_clip", total_norm_scalar, counter)
                writer.add_scalar("grad_norm/train_after_clip", total_norm_after_scalar, counter)
        else:
            if max_grad_norm is not None and max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=max_grad_norm)

        # Optimizer step
        if mem_logger is not None:
            mem_logger.reset_peak()
        with stage_profiler.stage("optimizer"):
            optimizer.step()
        if mem_logger is not None:
            mem_logger.log(counter, f"train/b{batch_i}/optim_step")

        if scheduler_step_per_batch and scheduler is not None:
            scheduler.step()

        if mem_logger is not None:
            mem_logger.reset_peak()
        optimizer.zero_grad(set_to_none=True)
        if mem_logger is not None:
            mem_logger.log(counter, f"train/b{batch_i}/zero_grad")

        stage_profiler.finish()

        if writer is not None:
            current_lr = optimizer.param_groups[0]["lr"]
            writer.add_scalar("lr", float(current_lr), counter)

        total_loss_train = total_loss_train + loss_train.detach().to(torch.float64)

        # Optional host logging is deliberately sparse to avoid forcing CUDA
        # synchronisation every mini-batch.
        if wandb is not None and is_main and (batch_i % train_scalar_log_every == 0):
            if batch_loss_scalar is None:
                batch_loss_scalar = float(loss_train.detach().item())
            wandb.log({"loss/train": batch_loss_scalar, "step": counter})

        # Keep existing scalar diagnostics from the loss, if present.
        metrics = getattr(my_loss, "last_metrics", None)
        if metrics is not None and writer is not None:
            if "loss_data" in metrics:
                writer.add_scalar("loss/data_train", metrics["loss_data"], counter)
            if "loss_physics" in metrics:
                writer.add_scalar("loss/physics_train", metrics["loss_physics"], counter)
            if "loss_rel" in metrics:
                writer.add_scalar("loss/rel_train", metrics["loss_rel"], counter)
            if "loss_abs" in metrics:
                writer.add_scalar("loss/abs_train", metrics["loss_abs"], counter)
            if "rel_h_worst_bin_log10" in metrics:
                writer.add_scalar("GroupDRO/ham_worst_bin_log10_train", metrics["rel_h_worst_bin_log10"], counter)
            if "rel_m_worst_bin_log10" in metrics:
                writer.add_scalar("GroupDRO/mom_worst_bin_log10_train", metrics["rel_m_worst_bin_log10"], counter)
            if "rel_h_q_max" in metrics:
                writer.add_scalar("GroupDRO/ham_q_max_train", metrics["rel_h_q_max"], counter)
            if "rel_m_q_max" in metrics:
                writer.add_scalar("GroupDRO/mom_q_max_train", metrics["rel_m_q_max"], counter)

    _finalize_iterative_state_caches(
        iterative_state_cache,
        iterative_state_write_cache,
        mode=iterative_state_mode,
    )

    # Global exact reductions for constraint stats.
    _allreduce_reduction_stats(ham_stats, distributed, world_size)
    _allreduce_reduction_stats(mom_stats, distributed, world_size)
    _allreduce_reduction_stats(mom_x_stats, distributed, world_size)
    _allreduce_reduction_stats(mom_y_stats, distributed, world_size)
    _allreduce_reduction_stats(mom_z_stats, distributed, world_size)

    ham_l2_rms, ham_abs_mean, ham_abs_max, ham_abs_min = _finalize_reduction_stats(ham_stats)
    mom_l2_rms, mom_abs_mean, mom_abs_max, mom_abs_min = _finalize_reduction_stats(mom_stats)
    mom_x_l2_rms, mom_x_abs_mean, mom_x_abs_max, mom_x_abs_min = _finalize_reduction_stats(mom_x_stats)
    mom_y_l2_rms, mom_y_abs_mean, mom_y_abs_max, mom_y_abs_min = _finalize_reduction_stats(mom_y_stats)
    mom_z_l2_rms, mom_z_abs_mean, mom_z_abs_max, mom_z_abs_min = _finalize_reduction_stats(mom_z_stats)

    if grad_stat_count > 0:
        grad_before_epoch = float((grad_before_sum / float(grad_stat_count)).item())
        grad_after_epoch = float((grad_after_sum / float(grad_stat_count)).item())
    else:
        grad_before_epoch = float("nan")
        grad_after_epoch = float("nan")
    current_lr_epoch = float(optimizer.param_groups[0]["lr"])

    balance_metrics_epoch: dict[str, float] = {}
    if balance_metric_count > 0 and balance_metric_sums:
        names = sorted(balance_metric_sums.keys())
        packed = torch.stack([balance_metric_sums[name] for name in names]) / float(balance_metric_count)
        if _dist_on(distributed, world_size):
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            packed = packed / float(world_size)
        balance_metrics_epoch = {name: float(value.item()) for name, value in zip(names, packed)}

    train_candidate_points_global = _allreduce_int_count(
        train_candidate_points_local,
        device=device,
        distributed=distributed,
        world_size=world_size,
    )
    train_selected_points_global = _allreduce_int_count(
        train_selected_points_local,
        device=device,
        distributed=distributed,
        world_size=world_size,
    )
    train_selected_fraction = (
        float(train_selected_points_global) / float(train_candidate_points_global)
        if train_candidate_points_global > 0 else float("nan")
    )

    if is_main:
        append_important_info(
            config,
            (
                f"step={counter} train_participating_points={train_selected_points_global} "
                f"train_candidate_points={train_candidate_points_global} "
                f"train_participating_fraction={train_selected_fraction:.8f}"
            ),
        )

    # Record stats only on rank-0, but values are global-reduced.
    # NOTE: dict insertion order is preserved (Python 3.7+), so column order follows this rule.
    if stats_train is not None and is_main:
        stats_train.append(
            {
                "step": counter,

                # Rule: L2 (RMS) Ham first, then L2 (RMS) Mom
                "ham_l2_rms": ham_l2_rms,
                "mom_l2_rms": mom_l2_rms,

                # Then mean absolute value (constraints can be +/-)
                "ham_abs_mean": ham_abs_mean,
                "mom_abs_mean": mom_abs_mean,

                # Component-wise Momentum diagnostics
                "mom_x_l2_rms": mom_x_l2_rms,
                "mom_y_l2_rms": mom_y_l2_rms,
                "mom_z_l2_rms": mom_z_l2_rms,
                "mom_x_abs_mean": mom_x_abs_mean,
                "mom_y_abs_mean": mom_y_abs_mean,
                "mom_z_abs_mean": mom_z_abs_mean,

                # Then absolute-domain extrema
                "ham_abs_max": ham_abs_max,
                "mom_abs_max": mom_abs_max,
                "ham_abs_min": ham_abs_min,
                "mom_abs_min": mom_abs_min,
                "mom_x_abs_max": mom_x_abs_max,
                "mom_y_abs_max": mom_y_abs_max,
                "mom_z_abs_max": mom_z_abs_max,
                "mom_x_abs_min": mom_x_abs_min,
                "mom_y_abs_min": mom_y_abs_min,
                "mom_z_abs_min": mom_z_abs_min,

                # Other logs
                "grad_norm_before": grad_before_epoch,
                "grad_norm_after": grad_after_epoch,
                "lr": current_lr_epoch,
                "res_scale": current_res_scale,
                **balance_metrics_epoch,
            }
        )

    if writer is not None:
        writer.add_scalar("constraints/ham_l2_rms_train", ham_l2_rms, counter)
        writer.add_scalar("constraints/mom_l2_rms_train", mom_l2_rms, counter)
        for key, value in balance_metrics_epoch.items():
            prefix = "loss_balance" if (key.startswith("ratio_") or key.startswith("smooth_weight_") or key == "loss_physics") else "grad_balance"
            writer.add_scalar(f"{prefix}/{key}", value, counter)

        writer.add_scalar("mask/train_participating_points", float(train_selected_points_global), counter)
        writer.add_scalar("mask/train_candidate_points", float(train_candidate_points_global), counter)
        writer.add_scalar("mask/train_participating_fraction", train_selected_fraction, counter)

        writer.add_scalar("constraints/ham_abs_mean_train", ham_abs_mean, counter)
        writer.add_scalar("constraints/mom_abs_mean_train", mom_abs_mean, counter)
        writer.add_scalar("constraints/mom_x_l2_rms_train", mom_x_l2_rms, counter)
        writer.add_scalar("constraints/mom_y_l2_rms_train", mom_y_l2_rms, counter)
        writer.add_scalar("constraints/mom_z_l2_rms_train", mom_z_l2_rms, counter)
        writer.add_scalar("constraints/mom_x_abs_mean_train", mom_x_abs_mean, counter)
        writer.add_scalar("constraints/mom_y_abs_mean_train", mom_y_abs_mean, counter)
        writer.add_scalar("constraints/mom_z_abs_mean_train", mom_z_abs_mean, counter)

        writer.add_scalar("constraints/ham_abs_max_train", ham_abs_max, counter)
        writer.add_scalar("constraints/mom_abs_max_train", mom_abs_max, counter)
        writer.add_scalar("constraints/ham_abs_min_train", ham_abs_min, counter)
        writer.add_scalar("constraints/mom_abs_min_train", mom_abs_min, counter)

    # Global average loss (per local-batch average, reduced across ranks).
    loss_sum_t = total_loss_train
    nb_t = torch.tensor(len(train_loader), device=device, dtype=torch.float64)
    if _dist_on(distributed, world_size):
        dist.all_reduce(loss_sum_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(nb_t, op=dist.ReduceOp.SUM)
    average_loss_train = float((loss_sum_t / (nb_t + 1e-12)).item())
    return average_loss_train


# ----------------------------
# Validation loop
# ----------------------------

def val_loop(
        net,
        val_loader,
        my_loss,
        device,
        writer,
        wandb,
        counter,
        config,
        stats_val=None,
        param_logger=None,
        oneoverdx=None,
        data_all: torch.Tensor | None = None,
        neighbor_map: dict[int, dict[str, int | None]] | None = None,
        ham_true_all_runtime: torch.Tensor | None = None,
        mom_true_all_runtime: torch.Tensor | None = None,
        mask_valid_all_runtime: torch.Tensor | None = None,
        cache_index_lookup: torch.Tensor | None = None,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        mem_logger=None,
):
    net.eval()
    if hasattr(my_loss, "current_step") or hasattr(my_loss, "log_grad_bins"):
        setattr(my_loss, "current_step", counter)

    is_main = (not distributed) or (rank == 0)

    current_res_scale = _update_res_scale(net, counter, config)
    if writer is not None:
        writer.add_scalar("hyperparams/res_scale", current_res_scale, counter)

    total_loss_val = 0.0
    interp_val = 0.0

    iterative_state_cache, iterative_state_read_cache, iterative_state_write_cache, iterative_state_mode = (
        _prepare_iterative_state_caches(config, "val")
    )
    iterative_state_blend = float(config.get("iterative_neighbor_update_blend", 1.0))
    cache_on_cpu = bool(config.get("iterative_neighbor_cache_on_cpu", True))

    if is_main and not config.get("_logged_iterative_update_mode_val", False):
        append_important_info(
            config,
            f"iterative_neighbor_update_val = enabled={iterative_state_cache is not None}, "
            f"mode={iterative_state_mode}, blend={iterative_state_blend}, cache_on_cpu={cache_on_cpu}",
        )
        config["_logged_iterative_update_mode_val"] = True

    # Keep original distribution caches for curriculum/W1 (unchanged).
    ham_all_val_cat_cpu: torch.Tensor | None = None
    mom_all_val_cat_cpu: torch.Tensor | None = None
    ham_true_cat_cpu: torch.Tensor | None = None
    mom_true_cat_cpu: torch.Tensor | None = None

    max_log_points = getattr(my_loss, "max_log_points", 4096)
    max_log_points_total = int(config.get("max_log_points_total", max_log_points))

    worst_ratio_test = None

    # Global-exact constraint statistics accumulators (predicted constraints).
    ham_stats = _init_reduction_stats(device)
    mom_stats = _init_reduction_stats(device)
    mom_x_stats = _init_reduction_stats(device)
    mom_y_stats = _init_reduction_stats(device)
    mom_z_stats = _init_reduction_stats(device)

    for batch_i, batch in enumerate(val_loader):
        y_val_batch = None
        ham_true_batch = None
        mom_true_batch = None
        mask_valid_batch = None
        idx_batch = None
        ham_true_log_batch = None
        mom_true_log_batch = None

        if isinstance(batch, (list, tuple)):
            first = batch[0]
            if torch.is_tensor(first) and first.dim() == 1:
                idx_batch = first
                if len(batch) >= 4:
                    ham_true_batch, mom_true_batch, mask_valid_batch = batch[1], batch[2], batch[3]
                if len(batch) >= 6:
                    ham_true_log_batch, mom_true_log_batch = batch[4], batch[5]
            elif len(batch) >= 7:
                (
                    y_val_batch,
                    ham_true_batch,
                    mom_true_batch,
                    mask_valid_batch,
                    idx_batch,
                    ham_true_log_batch,
                    mom_true_log_batch,
                ) = batch[:7]
            elif len(batch) >= 5:
                y_val_batch, ham_true_batch, mom_true_batch, mask_valid_batch, idx_batch = (
                    batch[0], batch[1], batch[2], batch[3], batch[4]
                )
            elif len(batch) >= 1:
                y_val_batch = batch[0]
        else:
            y_val_batch = batch

        if data_all is None or neighbor_map is None or idx_batch is None:
            raise ValueError("val_loop requires neighbor_map and batch indices for halo expansion (data_all may be a Tensor or Dataset with get_many).")

        idx_list = [int(i) for i in idx_batch]
        resident_rows = _runtime_cache_rows(
            idx_list,
            cache_index_lookup=cache_index_lookup,
            ham_true_all_runtime=ham_true_all_runtime,
            mom_true_all_runtime=mom_true_all_runtime,
            mask_valid_all_runtime=mask_valid_all_runtime,
            device=device,
        )
        if resident_rows is not None:
            ham_true_batch, mom_true_batch, mask_valid_batch = resident_rows
        idx_set = set(idx_list)
        ext_indices, idx_to_pos = _expand_indices(idx_list, neighbor_map)
        neighbor_indices = [i for i in ext_indices if i not in idx_set]

        context_ghost = int(config.get("context_ghost", 3))
        constraint_ghost = 3
        physical_spatial_size = 16
        constraint_compute_device = config.get("constraint_compute_device", None)

        with torch.no_grad():
            # Validation always uses the unified extended-box path: every
            # centre/neighbour box is fetched and forwarded once.
            y_ext = _fetch_many_with_state_cache(
                data_all,
                ext_indices,
                device=device,
                dtype=torch.double,
                state_cache=iterative_state_read_cache,
                blend=iterative_state_blend,
            )
            X_ext = y_ext[:, :, ::config["downsample"], ::config["downsample"], ::config["downsample"]]

            if mem_logger is not None:
                mem_logger.reset_peak()
            forward_bs = int(config.get("unified_forward_batch_size", 0))
            if forward_bs <= 0:
                forward_bs = len(ext_indices)
            pred_chunks = []
            interp_chunks = []
            for fs in range(0, len(ext_indices), forward_bs):
                pred_chunk, interp_chunk = _model_forward(net, X_ext[fs:fs + forward_bs], config)
                pred_chunks.append(pred_chunk)
                interp_chunks.append(interp_chunk)
            y_pred_ext = torch.cat(pred_chunks, dim=0)
            y_interp_ext = torch.cat(interp_chunks, dim=0)
            if mem_logger is not None:
                mem_logger.log(counter, f"val/b{batch_i}/forward_extended")

            y_pred_ext = _center_crop_5d(y_pred_ext, physical_spatial_size)
            y_interp_ext = _center_crop_5d(y_interp_ext, physical_spatial_size)
            channel_indices = config.get("train_variable_channel_indices", None)
            _maybe_log_train_channel_info(config, channel_indices)
            y_pred_ext = apply_physical_postprocess(
                pred=y_pred_ext,
                ref=y_ext,
                train_channel_indices=channel_indices,
                use_unit_det_projection=bool(config.get("use_unit_det_projection", False)),
                use_traceless_projection=bool(config.get("use_traceless_projection", False)),
            )

            center_pos = torch.as_tensor(
                [idx_to_pos[int(i)] for i in idx_list],
                dtype=torch.long,
                device=y_pred_ext.device,
            )
            y_center = y_ext.index_select(0, center_pos)
            y_val_pred_center = y_pred_ext.index_select(0, center_pos)
            y_val_interp_center = y_interp_ext.index_select(0, center_pos)

            inner_size = int(y_val_pred_center.shape[2])
            if int(y_center.shape[2]) != inner_size:
                raise ValueError(
                    f"[val_loop] size mismatch: y_center={int(y_center.shape[2])} vs y_val_pred_center={inner_size}"
                )

            neighbor_faces: dict[int, dict[str, torch.Tensor]] = {}
            for ext_pos, idx in enumerate(ext_indices):
                neighbor_faces[int(idx)] = _extract_neighbor_faces(
                    y_pred_ext[ext_pos], inner_size=inner_size, ghost=constraint_ghost
                )
            _update_iterative_state_cache(
                iterative_state_write_cache,
                ext_indices,
                y_pred_ext,
                cache_on_cpu=cache_on_cpu,
            )
            del X_ext, y_pred_ext, y_interp_ext, y_ext

            y_val_pred = y_val_pred_center
            y_val_interp = y_val_interp_center
            mask_valid_batch = mask_valid_batch.to(device) if mask_valid_batch is not None else None
            y_val_batch = y_center

            y_true_center = _center_crop_5d(y_center, inner_size)
            final_mask_batch = _build_effective_constraint_mask(
                y_true_center=y_true_center,
                mask_valid_batch=mask_valid_batch,
                config=config,
                device=device,
            )

            halo_patches = _build_halo_patches(
                y_val_pred_center,
                idx_list,
                neighbor_faces,
                neighbor_map,
                inner_size=inner_size,
                ghost=constraint_ghost,
            )

            if mem_logger is not None:
                mem_logger.reset_peak()
            ham_pred, mom_pred = compute_constraints_physical_region(
                halo_patches,
                oneoverdx=oneoverdx,
                precision=torch.float64,
                compute_device=constraint_compute_device,
                return_device=device,
                variable_set=config.get("variable_set", None),
                scalar_mass=float(config.get("scalar_mass", 1.0)),
                G_Newton=float(config.get("G_Newton", 1.0)),
                use_sparse_derivatives=bool(config.get("use_sparse_constraint_derivatives", True)),
            )
            if mem_logger is not None:
                mem_logger.log(counter, f"val/b{batch_i}/constraints")

            # Update global-exact stats (predicted constraints).
            ham_vals = _masked_flatten(ham_pred, final_mask_batch)
            _update_reduction_stats(ham_stats, ham_vals)

            if mom_pred is not None:
                if mom_pred.dim() == ham_pred.dim() + 1:
                    mom_mag = torch.linalg.norm(mom_pred, dim=-1)
                else:
                    mom_mag = mom_pred
                mom_vals = _masked_flatten(mom_mag, final_mask_batch)
                _update_reduction_stats(mom_stats, mom_vals)

                if mom_pred.dim() == ham_pred.dim() + 1 and mom_pred.shape[-1] >= 3:
                    mom_x_vals = _masked_flatten(mom_pred[..., 0], final_mask_batch)
                    mom_y_vals = _masked_flatten(mom_pred[..., 1], final_mask_batch)
                    mom_z_vals = _masked_flatten(mom_pred[..., 2], final_mask_batch)
                    _update_reduction_stats(mom_x_stats, mom_x_vals)
                    _update_reduction_stats(mom_y_stats, mom_y_vals)
                    _update_reduction_stats(mom_z_stats, mom_z_vals)

            if mem_logger is not None:
                mem_logger.reset_peak()
            loss_val, ham_max_val, mom_max_val, _, _ = my_loss(
                y_val_pred,
                y_true_center,
                ham_true_cached=ham_true_batch,
                mom_true_cached=mom_true_batch,
                ham_pred_override=ham_pred,
                mom_pred_override=mom_pred,
                constraint_mask=final_mask_batch,
                collect_metrics=True,
            )
            if mem_logger is not None:
                mem_logger.log(counter, f"val/b{batch_i}/loss")

            total_loss_val += float(loss_val.item())

            if writer is not None:
                writer.add_scalar("loss/total_val", float(loss_val.item()), counter)

            if wandb is not None and is_main:
                wandb.log({"loss/val": float(loss_val.item()), "step": counter})

            # Keep original scalar diagnostics from the loss, if present.
            metrics = getattr(my_loss, "last_metrics", None)
            if metrics is not None:
                ham_all_val_cat_cpu = _bounded_accumulate_1d(
                    ham_all_val_cat_cpu, metrics.get("ham_log_flat"), max_log_points_total
                )
                mom_all_val_cat_cpu = _bounded_accumulate_1d(
                    mom_all_val_cat_cpu, metrics.get("mom_log_flat"), max_log_points_total
                )
                if writer is not None:
                    if "loss_data" in metrics:
                        writer.add_scalar("loss/data_val", metrics["loss_data"], counter)
                    if "loss_physics" in metrics:
                        writer.add_scalar("loss/physics_val", metrics["loss_physics"], counter)
                    for metric_name in (
                            "ratio_h_l1", "ratio_h_l2", "ratio_m_l1", "ratio_m_l2",
                            "smooth_weight_h_l1", "smooth_weight_h_l2",
                            "smooth_weight_m_l1", "smooth_weight_m_l2",
                    ):
                        if metric_name in metrics:
                            writer.add_scalar(f"loss_balance/{metric_name}_val", metrics[metric_name], counter)
                    if "loss_rel" in metrics:
                        writer.add_scalar("loss/rel_val", metrics["loss_rel"], counter)
                    if "loss_abs" in metrics:
                        writer.add_scalar("loss/abs_val", metrics["loss_abs"], counter)
                    if "rel_h_worst_bin_log10" in metrics:
                        writer.add_scalar(
                            "GroupDRO/ham_worst_bin_log10_val",
                            metrics["rel_h_worst_bin_log10"],
                            counter,
                        )
                    if "rel_m_worst_bin_log10" in metrics:
                        writer.add_scalar(
                            "GroupDRO/mom_worst_bin_log10_val",
                            metrics["rel_m_worst_bin_log10"],
                            counter,
                        )
                    if "rel_h_q_max" in metrics:
                        writer.add_scalar(
                            "GroupDRO/ham_q_max_val",
                            metrics["rel_h_q_max"],
                            counter,
                        )
                    if "rel_m_q_max" in metrics:
                        writer.add_scalar(
                            "GroupDRO/mom_q_max_val",
                            metrics["rel_m_q_max"],
                            counter,
                        )

        # True-constraint distributions for curriculum/W1 (unchanged).
        if ham_true_log_batch is not None and mom_true_log_batch is not None:
            ham_true_log = ham_true_log_batch.double()
            mom_true_log = mom_true_log_batch.double()
        elif ham_true_batch is not None and mom_true_batch is not None:
            ham_true_log = torch.log10(torch.abs(ham_true_batch).double() + 1e-30)
            mom_true_log = torch.log10(torch.linalg.norm(mom_true_batch, dim=-1).double() + 1e-30)
        else:
            ham_true_log = None
            mom_true_log = None

        if ham_true_log is not None and mom_true_log is not None:
            if final_mask_batch is not None:
                mask_flat = final_mask_batch.detach().reshape(-1).to(device=ham_true_log.device)
                if mask_flat.any():
                    ham_true_log = ham_true_log.reshape(-1)[mask_flat]
                    mom_true_log = mom_true_log.reshape(-1)[mask_flat]
            ham_true_log = ham_true_log.detach().cpu().reshape(-1)
            mom_true_log = mom_true_log.detach().cpu().reshape(-1)
            ham_true_cat_cpu = _bounded_accumulate_1d(ham_true_cat_cpu, ham_true_log, max_log_points_total)
            mom_true_cat_cpu = _bounded_accumulate_1d(mom_true_cat_cpu, mom_true_log, max_log_points_total)

        # Interpolation baseline MSE on physical region (monitor only).
        with torch.no_grad():
            interp_perm = y_val_interp.permute(0, 2, 3, 4, 1)
            true_perm = y_val_batch.permute(0, 2, 3, 4, 1)
            interp_phys = crop_data_to_physical_region(interp_perm)
            true_phys = crop_data_to_physical_region(true_perm.to(interp_phys.dtype))
            interp_loss_val = torch.mean((interp_phys - true_phys) ** 2)
        interp_val += float(interp_loss_val.item())

    _finalize_iterative_state_caches(
        iterative_state_cache,
        iterative_state_write_cache,
        mode=iterative_state_mode,
    )

    # Reduce global exact constraint stats.
    _allreduce_reduction_stats(ham_stats, distributed, world_size)
    _allreduce_reduction_stats(mom_stats, distributed, world_size)
    _allreduce_reduction_stats(mom_x_stats, distributed, world_size)
    _allreduce_reduction_stats(mom_y_stats, distributed, world_size)
    _allreduce_reduction_stats(mom_z_stats, distributed, world_size)

    ham_l2_rms, ham_abs_mean, ham_abs_max, ham_abs_min = _finalize_reduction_stats(ham_stats)
    mom_l2_rms, mom_abs_mean, mom_abs_max, mom_abs_min = _finalize_reduction_stats(mom_stats)
    mom_x_l2_rms, mom_x_abs_mean, mom_x_abs_max, mom_x_abs_min = _finalize_reduction_stats(mom_x_stats)
    mom_y_l2_rms, mom_y_abs_mean, mom_y_abs_max, mom_y_abs_min = _finalize_reduction_stats(mom_y_stats)
    mom_z_l2_rms, mom_z_abs_mean, mom_z_abs_max, mom_z_abs_min = _finalize_reduction_stats(mom_z_stats)

    # Distributed aggregation of loss/interp (existing behavior).
    total_loss_val_tensor = torch.tensor(total_loss_val, device=device, dtype=torch.float64)
    interp_val_tensor = torch.tensor(interp_val, device=device, dtype=torch.float64)
    num_batches_tensor = torch.tensor(len(val_loader), device=device, dtype=torch.long)

    if _dist_on(distributed, world_size):
        dist.all_reduce(total_loss_val_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(interp_val_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)

    total_loss_val = float(total_loss_val_tensor.item())
    interp_val = float(interp_val_tensor.item())
    num_batches = max(int(num_batches_tensor.item()), 1)

    # Record stats only on rank-0, but values are global-reduced.
    if stats_val is not None and is_main:
        stats_val.append(
            {
                "step": counter,

                "ham_l2_rms": ham_l2_rms,
                "mom_l2_rms": mom_l2_rms,

                "ham_abs_mean": ham_abs_mean,
                "mom_abs_mean": mom_abs_mean,

                "mom_x_l2_rms": mom_x_l2_rms,
                "mom_y_l2_rms": mom_y_l2_rms,
                "mom_z_l2_rms": mom_z_l2_rms,
                "mom_x_abs_mean": mom_x_abs_mean,
                "mom_y_abs_mean": mom_y_abs_mean,
                "mom_z_abs_mean": mom_z_abs_mean,

                "ham_abs_max": ham_abs_max,
                "mom_abs_max": mom_abs_max,
                "ham_abs_min": ham_abs_min,
                "mom_abs_min": mom_abs_min,
                "mom_x_abs_max": mom_x_abs_max,
                "mom_y_abs_max": mom_y_abs_max,
                "mom_z_abs_max": mom_z_abs_max,
                "mom_x_abs_min": mom_x_abs_min,
                "mom_y_abs_min": mom_y_abs_min,
                "mom_z_abs_min": mom_z_abs_min,

                "res_scale": current_res_scale,
            }
        )

    if writer is not None:
        writer.add_scalar("constraints/ham_l2_rms_val", ham_l2_rms, counter)
        writer.add_scalar("constraints/mom_l2_rms_val", mom_l2_rms, counter)

        writer.add_scalar("constraints/ham_abs_mean_val", ham_abs_mean, counter)
        writer.add_scalar("constraints/mom_abs_mean_val", mom_abs_mean, counter)
        writer.add_scalar("constraints/mom_x_l2_rms_val", mom_x_l2_rms, counter)
        writer.add_scalar("constraints/mom_y_l2_rms_val", mom_y_l2_rms, counter)
        writer.add_scalar("constraints/mom_z_l2_rms_val", mom_z_l2_rms, counter)
        writer.add_scalar("constraints/mom_x_abs_mean_val", mom_x_abs_mean, counter)
        writer.add_scalar("constraints/mom_y_abs_mean_val", mom_y_abs_mean, counter)
        writer.add_scalar("constraints/mom_z_abs_mean_val", mom_z_abs_mean, counter)

        writer.add_scalar("constraints/ham_abs_max_val", ham_abs_max, counter)
        writer.add_scalar("constraints/mom_abs_max_val", mom_abs_max, counter)
        writer.add_scalar("constraints/ham_abs_min_val", ham_abs_min, counter)
        writer.add_scalar("constraints/mom_abs_min_val", mom_abs_min, counter)

    # ----------------------------
    # Keep your existing curriculum/W1 logic below (unchanged in spirit).
    # It uses gathered log-space distributions. We leave it as-is to avoid breaking behavior.
    # ----------------------------

    ham_all_val_cat = ham_all_val_cat_cpu.to(device) if ham_all_val_cat_cpu is not None else torch.empty(0, device=device)
    mom_all_val_cat = mom_all_val_cat_cpu.to(device) if mom_all_val_cat_cpu is not None else torch.empty(0, device=device)
    ham_true_cat = ham_true_cat_cpu.to(device) if ham_true_cat_cpu is not None else torch.empty(0, device=device)
    mom_true_cat = mom_true_cat_cpu.to(device) if mom_true_cat_cpu is not None else torch.empty(0, device=device)

    ham_all_val_cat = _downsample_1d_tensor(ham_all_val_cat, max_log_points)
    mom_all_val_cat = _downsample_1d_tensor(mom_all_val_cat, max_log_points)
    ham_true_cat = _downsample_1d_tensor(ham_true_cat, max_log_points)
    mom_true_cat = _downsample_1d_tensor(mom_true_cat, max_log_points)

    def _gather_1d_tensor_to_rank0(z: torch.Tensor) -> torch.Tensor:
        z = z.view(-1)
        size = torch.tensor([z.numel()], device=device, dtype=torch.long)
        size_list = [torch.zeros_like(size) for _ in range(world_size)]
        dist.all_gather(size_list, size)
        sizes = [int(s.item()) for s in size_list]
        max_size = max(sizes) if sizes else 0
        if max_size == 0:
            return z.new_empty((0,))
        if z.numel() < max_size:
            pad = torch.zeros(max_size - z.numel(), device=device, dtype=z.dtype)
            z_padded = torch.cat([z, pad], dim=0)
        else:
            z_padded = z
        gather_list = [torch.zeros(max_size, device=device, dtype=z.dtype) for _ in range(world_size)]
        dist.all_gather(gather_list, z_padded)
        if rank != 0:
            return z.new_empty((0,))
        chunks = [g[:sizes[i]] for i, g in enumerate(gather_list) if sizes[i] > 0]
        return torch.cat(chunks, dim=0) if chunks else z.new_empty((0,))

    if _dist_on(distributed, world_size):
        ham_all_val_cat = _gather_1d_tensor_to_rank0(ham_all_val_cat)
        mom_all_val_cat = _gather_1d_tensor_to_rank0(mom_all_val_cat)
        ham_true_cat = _gather_1d_tensor_to_rank0(ham_true_cat)
        mom_true_cat = _gather_1d_tensor_to_rank0(mom_true_cat)
        if rank == 0:
            ham_all_val_cat = _downsample_1d_tensor(ham_all_val_cat, max_log_points)
            mom_all_val_cat = _downsample_1d_tensor(mom_all_val_cat, max_log_points)
            ham_true_cat = _downsample_1d_tensor(ham_true_cat, max_log_points)
            mom_true_cat = _downsample_1d_tensor(mom_true_cat, max_log_points)

    ham_all_val_cat = ham_all_val_cat.detach().cpu()
    mom_all_val_cat = mom_all_val_cat.detach().cpu()
    ham_true_cat = ham_true_cat.detach().cpu()
    mom_true_cat = mom_true_cat.detach().cpu()

    ham_w1 = None
    mom_w1 = None
    ham_shift = None
    mom_shift = None
    ham_gap = None
    mom_gap = None

    if ham_all_val_cat.numel() > 0 and ham_true_cat.numel() > 0 and (not distributed or rank == 0):
        def _wasserstein_and_shift(z_pred: torch.Tensor, z_true: torch.Tensor):
            z_pred = z_pred.view(-1)
            z_true = z_true.view(-1)
            if z_pred.numel() != z_true.numel():
                target = min(z_pred.numel(), z_true.numel())
                if z_pred.numel() > target:
                    idx = torch.randperm(z_pred.numel())[:target]
                    z_pred = z_pred[idx]
                if z_true.numel() > target:
                    idx = torch.randperm(z_true.numel())[:target]
                    z_true = z_true[idx]
            z_pred_sorted, _ = torch.sort(z_pred)
            z_true_sorted, _ = torch.sort(z_true)
            w1 = torch.mean(torch.abs(z_pred_sorted - z_true_sorted)).item()
            shift = (torch.median(z_pred) - torch.median(z_true)).item()
            return w1, shift

        ham_w1, ham_shift = _wasserstein_and_shift(ham_all_val_cat, ham_true_cat)
        mom_w1, mom_shift = _wasserstein_and_shift(mom_all_val_cat, mom_true_cat)

        alpha_h_val = float(getattr(my_loss, "alpha_improve", 1e-2))
        alpha_m_val = float(getattr(my_loss, "mom_alpha_improve", alpha_h_val))
        alpha_h_clamped = max(min(alpha_h_val, 1.0), 1e-12)
        alpha_m_clamped = max(min(alpha_m_val, 1.0), 1e-12)
        shift_target_ham = math.log10(alpha_h_clamped)
        shift_target_mom = math.log10(alpha_m_clamped)
        ham_gap = max(ham_shift - shift_target_ham, 0.0)
        mom_gap = max(mom_shift - shift_target_mom, 0.0)
        worst_ratio_test = max(ham_gap, mom_gap)

        if writer is not None:
            writer.add_scalar("curriculum_test/ham_wasserstein", ham_w1, counter)
            writer.add_scalar("curriculum_test/mom_wasserstein", mom_w1, counter)
            writer.add_scalar("curriculum_test/ham_median_shift", ham_shift, counter)
            writer.add_scalar("curriculum_test/mom_median_shift", mom_shift, counter)
            writer.add_scalar("curriculum_test/ham_gap_to_target", ham_gap, counter)
            writer.add_scalar("curriculum_test/mom_gap_to_target", mom_gap, counter)
            writer.add_scalar("curriculum_test/worst_ratio", worst_ratio_test, counter)

    if _dist_on(distributed, world_size):
        if rank == 0 and ham_w1 is not None:
            vals = torch.tensor(
                [ham_w1, mom_w1, ham_shift, mom_shift, ham_gap, mom_gap, worst_ratio_test],
                device=device,
                dtype=torch.float64,
            )
        else:
            vals = torch.full((7,), float("nan"), device=device, dtype=torch.float64)
        dist.broadcast(vals, src=0)
        if torch.isfinite(vals[-1]):
            ham_w1, mom_w1, ham_shift, mom_shift, ham_gap, mom_gap, worst_ratio_test = vals.tolist()
        else:
            worst_ratio_test = None

    if ham_shift is not None and mom_shift is not None and hasattr(my_loss, "__dict__"):
        setattr(my_loss, "last_ham_median_shift", float(ham_shift))
        setattr(my_loss, "last_mom_median_shift", float(mom_shift))

    average_loss_val = total_loss_val / max(num_batches, 1)
    average_interp_val = interp_val / max(num_batches, 1)
    return average_loss_val, average_interp_val, worst_ratio_test