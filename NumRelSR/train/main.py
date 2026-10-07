"""Training entry for the NumRelSR test pipeline.

This script wires together data loading, model initialization, physics-based
losses, logging (TensorBoard/W&B), visualization utilities, and the training
loop. It relies on shared GR core utilities from gr_core/GeneralRelativity_IC.
"""

import sys
import os
import argparse
import glob
import csv
import shutil
import time
import atexit

# ==== Path injection: ensure local repo + gr_core are importable ====
try:
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
    GR_CORE_DIR = os.path.join(REPO_ROOT, "gr_core")

    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    if GR_CORE_DIR not in sys.path:
        sys.path.insert(0, GR_CORE_DIR)
except Exception:
    pass

import NumRelSR
print(f"[INFO] NumRelSR imported from: {NumRelSR.__file__}")
print(f"[INFO] train.main file: {__file__}")
print(f"[INFO] cwd: {os.getcwd()}")

from datetime import timedelta
import wandb
import matplotlib.pylab as plt
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import math
from NumRelSR.utils import (
    load_config,
    copy_config_file,
    ParameterDistributionLogger,
    compute_constraints_physical_region,
)
from NumRelSR.utils.constraints import (
    _build_halo_patches,
    _center_crop_5d,
    _expand_indices,
    _extract_neighbor_faces,
    build_halo_patches_from_boxes,
)
from NumRelSR.utils.hdf5_io import load_level_volume
from NumRelSR.utils.channel_config import (
    configure_channel_layers,
    format_channel_layer_summary,
)
from NumRelSR.models import SuperResolution3DNet, initialize_model
from NumRelSR.losses import (
    Hamiltonian_loss,
    Hamiltonian_and_momentum_loss,
    Hamiltonian_and_momentum_loss_test,
    Hamiltonian_and_momentum_loss_boundary_condition,
)
from NumRelSR.train.data import (
    load_training_data,
    load_training_data_with_masks,
    split_dataset,
    split_dataset_with_constraints,
    split_dataset_with_constraints_and_masks,
    build_neighbor_index_map,
    build_neighbor_map_from_hdf5_paths,
)
from NumRelSR.train.constraint_cache import (
    compute_true_constraints,
    compute_true_constraints_from_hdf5,
)
from NumRelSR.train.logger import (
    init_wandb,
    init_tensorboard_writer,
    plot_and_save_loss,
    save_loss_history,
)
from NumRelSR.train.loop import train_loop, val_loop
from NumRelSR.train.chi_sampling import compute_chi_mad, select_topk_indices_by_chi_mad
from tqdm import trange
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as mcolors
from NumRelSR.utils.visualization import (
    visualize_3d_interpolation,
    visualize_interpolation_comparison,
    create_interpolation_summary,
)
from NumRelSR.utils.constraint_visualization import (
    visualize_constraint_space,
    ConstraintSpaceVisualizer,
)
from NumRelSR.utils.constraint_loss_visualization import (
    visualize_constraints_and_gradients_for_boxes,
    visualize_constraint_distributions_for_boxes,
    visualize_constraints_and_gradients_full_volume,
    visualize_overlap_inference_from_hdf5,
)

import pandas as pd
from gr_core.GeneralRelativity_IC.Utils import TensorDict, keys
from gr_core.GeneralRelativity_IC.FourthOrderDerivatives import diff1, diff2
from gr_core.GeneralRelativity_IC.TensorAlgebra import compute_christoffel
from gr_core.GeneralRelativity_IC.Constraints import constraint_equations
from NumRelSR.utils.lr_scheduler import get_scheduler
import torch.nn.functional as F
import threading


time_stamp = int(time.time())
torch.backends.cudnn.benchmark = True


class _GpuMemTBLogger:
    def __init__(
            self,
            writer: SummaryWriter,
            device: torch.device,
            interval_s: float = 0.1,
            tag_prefix: str = "gpu_mem",
    ) -> None:
        self.writer = writer
        self.device = device
        self.interval_s = float(interval_s)
        self.tag_prefix = str(tag_prefix)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = time.time()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        if self.writer is None:
            return
        if self.device.type != "cuda":
            return
        idx = self.device.index if self.device.index is not None else 0
        while not self._stop.is_set():
            try:
                alloc = float(torch.cuda.memory_allocated(idx))
                reserv = float(torch.cuda.memory_reserved(idx))
                max_alloc = float(torch.cuda.max_memory_allocated(idx))
                max_reserv = float(torch.cuda.max_memory_reserved(idx))
                t = time.time() - self._t0
                step = int(t * 10.0)

                gb = 1024.0 ** 3
                self.writer.add_scalar(f"{self.tag_prefix}/allocated_gb", alloc / gb, step)
                self.writer.add_scalar(f"{self.tag_prefix}/reserved_gb", reserv / gb, step)
                self.writer.add_scalar(f"{self.tag_prefix}/max_allocated_gb", max_alloc / gb, step)
                self.writer.add_scalar(f"{self.tag_prefix}/max_reserved_gb", max_reserv / gb, step)
            except Exception:
                pass
            self._stop.wait(self.interval_s)


class _GpuMemCSVLogger:
    def __init__(
            self,
            csv_path: str,
            device: torch.device,
    ) -> None:
        self.csv_path = str(csv_path)
        self.device = device
        self._initialized = False
        self._pending_step: int | None = None
        self._pending: dict[str, list[float]] = {}

    def _ensure_header(self) -> None:
        if self._initialized:
            return
        with open(self.csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(
                    [
                        "step",
                        "section",
                        "alloc_gb",
                        "reserv_gb",
                        "peak_alloc_gb",
                        "peak_reserv_gb",
                    ]
                )
        self._initialized = True

    def reset_peak(self) -> None:
        if self.device.type != "cuda":
            return
        idx = self.device.index if self.device.index is not None else 0
        torch.cuda.synchronize(idx)
        torch.cuda.reset_peak_memory_stats(idx)

    def _normalize_section(self, section: str) -> str:
        s = str(section)
        if "/" not in s:
            return s
        parts = [p for p in s.split("/") if p]
        if len(parts) <= 1:
            return s
        prefix = parts[0]
        leaf = parts[-1]
        return f"{prefix}/{leaf}"

    def flush(self) -> None:
        if not self._pending:
            self._pending_step = None
            return
        self._ensure_header()
        with open(self.csv_path, "a", newline="") as f:
            w = csv.writer(f)
            step = -1 if self._pending_step is None else int(self._pending_step)
            for section, vals in sorted(self._pending.items()):
                w.writerow([step, section] + vals)
        self._pending_step = None
        self._pending = {}

    def log(self, step: int, section: str) -> None:
        if self.device.type != "cuda":
            return
        step_i = int(step)
        if self._pending_step is None:
            self._pending_step = step_i
        elif step_i != self._pending_step:
            self.flush()
            self._pending_step = step_i

        idx = self.device.index if self.device.index is not None else 0
        torch.cuda.synchronize(idx)
        gb = 1024.0 ** 3
        alloc = float(torch.cuda.memory_allocated(idx)) / gb
        reserv = float(torch.cuda.memory_reserved(idx)) / gb
        peak_alloc = float(torch.cuda.max_memory_allocated(idx)) / gb
        peak_reserv = float(torch.cuda.max_memory_reserved(idx)) / gb

        section_norm = self._normalize_section(section)
        current = [alloc, reserv, peak_alloc, peak_reserv]
        prev = self._pending.get(section_norm)
        if prev is None:
            self._pending[section_norm] = current
        else:
            self._pending[section_norm] = [max(a, b) for a, b in zip(prev, current)]


def _build_positions_from_hdf5_paths(
        filenames_pattern: str | list[str],
        expected_boxes: int | None = None,
        level_name: str = "level_0",
        x_range=None,
        y_range=None,
        z_range=None,
        variable_set: str | None = None,
):
    """Auto-construct per-box positions from GRChombo HDF5 metadata."""
    if isinstance(filenames_pattern, str):
        h5_files = glob.glob(filenames_pattern)
    else:
        h5_files = list(filenames_pattern)
    if not h5_files:
        print(f"[WARN] No HDF5 files matched pattern {filenames_pattern!r}; skip auto positions.")
        return None

    positions_list = []
    for h5_path in h5_files:
        _, _, _, _, box_positions = load_level_volume(
            h5_path,
            level_name=level_name,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            variable_set=variable_set,
        )
        positions_list.append(box_positions)

    positions_all = np.vstack(positions_list)
    if expected_boxes is not None and positions_all.shape[0] != expected_boxes:
        print(
            f"[WARN] Auto positions rows {positions_all.shape[0]} != dataX boxes {expected_boxes}; "
            f"skip auto positions."
        )
        return None
    return positions_all




def _parse_model_dtype(value) -> torch.dtype:
    """Parse model_dtype from YAML without changing physics precision."""
    if isinstance(value, torch.dtype):
        return value
    name = str(value).strip().lower().replace("torch.", "")
    aliases = {
        "float32": torch.float32,
        "float": torch.float32,
        "fp32": torch.float32,
        "float64": torch.float64,
        "double": torch.float64,
        "fp64": torch.float64,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if name not in aliases:
        raise ValueError(
            f"Unsupported model_dtype={value!r}. Use float32, float64 or bfloat16."
        )
    return aliases[name]


def _set_loader_epoch(loader, epoch: int) -> None:
    """Advance either a DistributedSampler or the spatial batch sampler."""
    candidates = [getattr(loader, "sampler", None), getattr(loader, "batch_sampler", None)]
    for sampler in candidates:
        setter = getattr(sampler, "set_epoch", None)
        if callable(setter):
            setter(int(epoch))

def update_live_constraint_plots(folder_name: str) -> None:
    """Update live Hamiltonian/Momentum L2 and L1 plots from CSV statistics.

    This overwrites the same base PNG files in ``folder_name`` and, when
    component-wise momentum diagnostics are present in the CSV, also writes
    component plots for Mx/My/Mz.

    Here the L1 quantity is the mean absolute value stored in the CSV as
    ``ham_abs_mean`` and ``mom_abs_mean``.
    """
    train_csv = os.path.join(folder_name, "ham_mom_stats_train.csv")
    val_csv = os.path.join(folder_name, "ham_mom_stats_val.csv")

    if not (os.path.exists(train_csv) and os.path.exists(val_csv)):
        return

    try:
        df_train = pd.read_csv(train_csv)
        df_val = pd.read_csv(val_csv)
    except Exception as e:
        print(f"[WARN] Failed to read live-plot CSV files: {e}")
        return

    required_cols = {
        "step",
        "ham_l2_rms",
        "mom_l2_rms",
        "ham_abs_mean",
        "mom_abs_mean",
    }
    if not required_cols.issubset(df_train.columns):
        print("[WARN] Live plot skipped: train CSV missing required columns.")
        return
    if not required_cols.issubset(df_val.columns):
        print("[WARN] Live plot skipped: val CSV missing required columns.")
        return

    if len(df_train) == 0 or len(df_val) == 0:
        return

    def _save_two_panel_plot(
            train_y, val_y, ylabel, train_title, val_title, save_name, *, log_y=False
    ):
        fig = plt.figure(figsize=(10, 8))

        ax1 = fig.add_subplot(2, 1, 1)
        ax1.plot(df_train["step"], df_train[train_y], linewidth=1.0)
        ax1.set_xlabel("Step")
        ax1.set_ylabel(ylabel)
        ax1.set_title(train_title)
        if log_y:
            ax1.set_yscale("log")

        ax2 = fig.add_subplot(2, 1, 2)
        ax2.plot(df_val["step"], df_val[val_y], linewidth=1.0)
        ax2.set_xlabel("Step")
        ax2.set_ylabel(ylabel)
        ax2.set_title(val_title)
        if log_y:
            ax2.set_yscale("log")

        fig.tight_layout()
        fig.savefig(os.path.join(folder_name, save_name))
        plt.close(fig)

    _save_two_panel_plot(
        train_y="ham_l2_rms",
        val_y="ham_l2_rms",
        ylabel="Ham L2 RMS",
        train_title="Train Ham L2 RMS",
        val_title="Val Ham L2 RMS",
        save_name="ham_l2_live.png",
    )

    _save_two_panel_plot(
        train_y="mom_l2_rms",
        val_y="mom_l2_rms",
        ylabel="Mom L2 RMS",
        train_title="Train Mom L2 RMS",
        val_title="Val Mom L2 RMS",
        save_name="mom_l2_live.png",
    )

    # Log-y companions make late-time improvements visible after the
    # constraints have already fallen by one or more orders of magnitude.
    _save_two_panel_plot(
        train_y="ham_l2_rms",
        val_y="ham_l2_rms",
        ylabel="Ham L2 RMS",
        train_title="Train Ham L2 RMS (log y)",
        val_title="Val Ham L2 RMS (log y)",
        save_name="ham_l2_live_log.png",
        log_y=True,
    )

    _save_two_panel_plot(
        train_y="mom_l2_rms",
        val_y="mom_l2_rms",
        ylabel="Mom L2 RMS",
        train_title="Train Mom L2 RMS (log y)",
        val_title="Val Mom L2 RMS (log y)",
        save_name="mom_l2_live_log.png",
        log_y=True,
    )

    _save_two_panel_plot(
        train_y="ham_abs_mean",
        val_y="ham_abs_mean",
        ylabel="Ham L1 Mean",
        train_title="Train Ham L1 Mean",
        val_title="Val Ham L1 Mean",
        save_name="ham_l1_live.png",
    )

    _save_two_panel_plot(
        train_y="mom_abs_mean",
        val_y="mom_abs_mean",
        ylabel="Mom L1 Mean",
        train_title="Train Mom L1 Mean",
        val_title="Val Mom L1 Mean",
        save_name="mom_l1_live.png",
    )

    component_specs = [
        ("x", "mom_x_l2_rms", "Mom_x L2 RMS", "mom_x_l2_live.png"),
        ("y", "mom_y_l2_rms", "Mom_y L2 RMS", "mom_y_l2_live.png"),
        ("z", "mom_z_l2_rms", "Mom_z L2 RMS", "mom_z_l2_live.png"),
    ]
    for comp, col, ylabel, save_name in component_specs:
        if col in df_train.columns and col in df_val.columns:
            _save_two_panel_plot(
                train_y=col,
                val_y=col,
                ylabel=ylabel,
                train_title=f"Train Mom_{comp} L2 RMS",
                val_title=f"Val Mom_{comp} L2 RMS",
                save_name=save_name,
            )

    component_l1_specs = [
        ("x", "mom_x_abs_mean", "Mom_x L1 Mean", "mom_x_l1_live.png"),
        ("y", "mom_y_abs_mean", "Mom_y L1 Mean", "mom_y_l1_live.png"),
        ("z", "mom_z_abs_mean", "Mom_z L1 Mean", "mom_z_l1_live.png"),
    ]
    for comp, col, ylabel, save_name in component_l1_specs:
        if col in df_train.columns and col in df_val.columns:
            _save_two_panel_plot(
                train_y=col,
                val_y=col,
                ylabel=ylabel,
                train_title=f"Train Mom_{comp} L1 Mean",
                val_title=f"Val Mom_{comp} L1 Mean",
                save_name=save_name,
            )




def _strip_module_prefix_if_present(state_dict: dict) -> dict:
    """Remove a leading 'module.' prefix from checkpoint keys when present."""
    if not isinstance(state_dict, dict) or len(state_dict) == 0:
        return state_dict
    keys_list = list(state_dict.keys())
    if all(isinstance(k, str) and k.startswith("module.") for k in keys_list):
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def _safe_extract_checkpoint_state_dict(checkpoint_obj):
    """Return a plain model state_dict from several common checkpoint formats."""
    if isinstance(checkpoint_obj, dict):
        if "state_dict" in checkpoint_obj and isinstance(checkpoint_obj["state_dict"], dict):
            return checkpoint_obj["state_dict"]
        if "model" in checkpoint_obj and isinstance(checkpoint_obj["model"], dict):
            return checkpoint_obj["model"]
    if isinstance(checkpoint_obj, dict):
        return checkpoint_obj
    raise TypeError(f"Unsupported checkpoint type: {type(checkpoint_obj)}")


def _report_load_state_dict_result(load_result, prefix: str = "[CKPT]") -> None:
    missing = list(getattr(load_result, "missing_keys", []))
    unexpected = list(getattr(load_result, "unexpected_keys", []))
    print(f"{prefix} missing_keys={len(missing)}, unexpected_keys={len(unexpected)}")
    if missing:
        print(f"{prefix} First missing keys: {missing[:20]}")
    if unexpected:
        print(f"{prefix} First unexpected keys: {unexpected[:20]}")


def _check_named_tensors_finite(named_tensors, prefix: str) -> bool:
    """Print non-finite tensor names and return True iff all checked tensors are finite."""
    all_ok = True
    checked = 0
    for name, tensor in named_tensors:
        if tensor is None:
            continue
        checked += 1
        try:
            ok = bool(torch.isfinite(tensor).all().item())
        except Exception:
            ok = False
        if not ok:
            all_ok = False
            try:
                finite_mask = torch.isfinite(tensor)
                bad_count = int((~finite_mask).sum().item())
                total_count = int(tensor.numel())
            except Exception:
                bad_count = -1
                total_count = -1
            print(f"{prefix} Non-finite tensor detected: {name} (bad={bad_count}, total={total_count})")
    if checked == 0:
        print(f"{prefix} No tensors were checked.")
    else:
        print(f"{prefix} Checked {checked} tensors. all_finite={all_ok}")
    return all_ok


def _load_checkpoint_for_resume(checkpoint_path: str, device: torch.device):
    """Load checkpoint on CPU first for robustness, then return the raw object."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    print(f"[CKPT] Loaded raw checkpoint from: {checkpoint_path}")
    if isinstance(checkpoint, dict):
        print(f"[CKPT] Top-level keys: {sorted(checkpoint.keys())}")
    else:
        print(f"[CKPT] Checkpoint object type: {type(checkpoint)}")
    return checkpoint


def _precompute_true_constraints_ddp_sharded(
        *,
        dataX,
        oneoverdx: float,
        device: torch.device,
        batch_size: int,
        constraint_compute_device,
        neighbor_map,
        hdf5_paths,
        level_name: str,
        x_range,
        y_range,
        z_range,
        variable_set: str | None,
        scalar_mass: float,
        G_Newton: float,
        rank: int,
        world_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute reference constraints with all DDP ranks participating.

    Each rank owns a disjoint contiguous set of centre boxes.  Halo reads still
    access the full reference tensor, but expensive GR constraint evaluation is
    divided across GPUs.  CPU results are gathered once and reassembled in the
    original global box order on every rank.
    """
    n = int(dataX.shape[0])
    all_idx = torch.arange(n, dtype=torch.long)
    shards = torch.tensor_split(all_idx, int(world_size))
    local_idx = shards[int(rank)]
    print(
        f"[rank {rank}] true-constraint shard: {int(local_idx.numel())}/{n} boxes"
    )

    ham_local, mom_local = compute_true_constraints(
        dataX=dataX,
        oneoverdx=oneoverdx,
        device=device,
        batch_size=batch_size,
        constraint_compute_device=constraint_compute_device,
        neighbor_map=neighbor_map,
        hdf5_paths=hdf5_paths,
        level_name=level_name,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
        variable_set=variable_set,
        scalar_mass=scalar_mass,
        G_Newton=G_Newton,
        sample_indices=local_idx,
    )

    # Gather numeric tensors through NCCL instead of Python object collectives.
    # Shards differ by at most one box, so pad to the largest local count.
    local_n = int(local_idx.numel())
    count_t = torch.tensor([local_n], device=device, dtype=torch.int64)
    count_buf = [torch.zeros_like(count_t) for _ in range(int(world_size))]
    dist.all_gather(count_buf, count_t)
    counts = [int(t.item()) for t in count_buf]
    max_n = max(counts) if counts else 0
    if max_n <= 0:
        raise RuntimeError("DDP constraint precompute produced no boxes.")

    # In normal NR runs N >> world_size, hence every shard is non-empty.
    # If an empty shard ever occurs, infer the standard physical shape from a
    # non-empty rank through a tiny object gather before numeric tensor gather.
    local_shape = (tuple(ham_local.shape[1:]), tuple(mom_local.shape[1:])) if local_n > 0 else None
    shapes = [None for _ in range(int(world_size))]
    dist.all_gather_object(shapes, local_shape)
    ref_shape = next((x for x in shapes if x is not None), None)
    if ref_shape is None:
        raise RuntimeError("Could not infer true-constraint shard shapes.")
    ham_shape, mom_shape = ref_shape

    ham_pad = torch.zeros((max_n, *ham_shape), device=device, dtype=torch.float64)
    mom_pad = torch.zeros((max_n, *mom_shape), device=device, dtype=torch.float64)
    idx_pad = torch.full((max_n,), -1, device=device, dtype=torch.int64)
    if local_n > 0:
        ham_pad[:local_n].copy_(ham_local.to(device=device, dtype=torch.float64, non_blocking=True))
        mom_pad[:local_n].copy_(mom_local.to(device=device, dtype=torch.float64, non_blocking=True))
        idx_pad[:local_n].copy_(local_idx.to(device=device))

    ham_parts = [torch.empty_like(ham_pad) for _ in range(int(world_size))]
    mom_parts = [torch.empty_like(mom_pad) for _ in range(int(world_size))]
    idx_parts = [torch.empty_like(idx_pad) for _ in range(int(world_size))]
    dist.all_gather(ham_parts, ham_pad)
    dist.all_gather(mom_parts, mom_pad)
    dist.all_gather(idx_parts, idx_pad)

    ham_all = torch.empty((n, *ham_shape), dtype=torch.float64, device="cpu")
    mom_all = torch.empty((n, *mom_shape), dtype=torch.float64, device="cpu")
    for cnt, idx_part, ham_part, mom_part in zip(counts, idx_parts, ham_parts, mom_parts):
        if cnt <= 0:
            continue
        idx_cpu = idx_part[:cnt].cpu().long()
        ham_all.index_copy_(0, idx_cpu, ham_part[:cnt].cpu())
        mom_all.index_copy_(0, idx_cpu, mom_part[:cnt].cpu())

    del ham_pad, mom_pad, idx_pad, ham_parts, mom_parts, idx_parts
    return ham_all, mom_all


def _append_latest_stats_row(rows, path: str) -> None:
    """Append only the newest statistics row instead of rewriting history."""
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    pd.DataFrame([rows[-1]]).to_csv(
        path,
        mode="a",
        header=not exists,
        index=False,
    )


def _run_final_best_model_inference(
        *,
        config: dict,
        folder_name: str,
        config_path: str,
        h5_paths,
        hdf5_level: str,
        device: torch.device,
) -> None:
    """Export ``model_best.pth`` to a repaired HDF5 and recompute constraints.

    The implementation deliberately reuses ``apply_model_to_hdf5_native_valstyle.py``
    so the post-training export follows the same box-wise/native-validation convention
    as the current single-HDF5 feasibility experiment.
    """
    if not bool(config.get("enable_final_best_inference", False)):
        return

    if len(h5_paths) != 1:
        print(
            "[WARN] Final best-model HDF5 inference currently requires exactly one input HDF5; "
            f"got {len(h5_paths)}. Skipping automatic export."
        )
        return

    best_ckpt = os.path.abspath(os.path.join(folder_name, "model_best.pth"))
    if not os.path.isfile(best_ckpt):
        print(f"[WARN] Final inference skipped because best checkpoint was not found: {best_ckpt}")
        return

    input_hdf5 = os.path.abspath(str(h5_paths[0]))
    final_dir = os.path.abspath(os.path.join(folder_name, "final_inference_best"))
    os.makedirs(final_dir, exist_ok=True)

    in_base = os.path.basename(input_hdf5)
    if in_base.endswith(".3d.hdf5"):
        out_base = in_base[:-len(".3d.hdf5")] + ".best.repaired.3d.hdf5"
    elif in_base.endswith(".hdf5"):
        out_base = in_base[:-len(".hdf5")] + ".best.repaired.hdf5"
    else:
        out_base = in_base + ".best.repaired.hdf5"
    output_hdf5 = os.path.join(final_dir, out_base)

    # Recover the exact residual-block scale associated with the best checkpoint.
    # For this ablation res_scale_mode=fixed, this resolves to res_scale_fixed=1.0.
    try:
        try:
            ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(best_ckpt, map_location="cpu")
        best_step = int(ckpt.get("step", 0)) if isinstance(ckpt, dict) else 0
    except Exception as exc:
        print(f"[WARN] Could not read best checkpoint step ({exc}); using step=0 for res_scale resolution.")
        best_step = 0

    from NumRelSR.train.loop import _compute_res_scale
    infer_res_scale = float(_compute_res_scale(best_step, config))

    # The copied YAML in the run directory is preferred so the post-training
    # diagnostic remains self-contained with the saved experiment.
    copied_config = os.path.join(folder_name, os.path.basename(config_path))
    infer_config_path = copied_config if os.path.isfile(copied_config) else os.path.abspath(config_path)

    level_index = 0
    if str(hdf5_level).startswith("level_"):
        try:
            level_index = int(str(hdf5_level).split("_", 1)[1])
        except Exception:
            level_index = 0

    print("=" * 100)
    print("[FINAL INFERENCE] Exporting best checkpoint to repaired HDF5")
    print(f"[FINAL INFERENCE] checkpoint     : {best_ckpt}")
    print(f"[FINAL INFERENCE] checkpoint step: {best_step}")
    print(f"[FINAL INFERENCE] res_scale      : {infer_res_scale:.12g}")
    print(f"[FINAL INFERENCE] input HDF5     : {input_hdf5}")
    print(f"[FINAL INFERENCE] output HDF5    : {output_hdf5}")
    print("=" * 100)

    try:
        import apply_model_to_hdf5_native_valstyle as final_infer

        final_infer.INFERENCE_MODE = str(
            config.get("final_inference_mode", "exact_valloop_write")
        )
        final_infer.INFER_RES_SCALE = infer_res_scale
        final_infer.EXACT_VALLOOP_REFERENCE_VAL_CSV = os.path.join(
            folder_name, "ham_mom_stats_val.csv"
        )
        final_infer.ENABLE_TRAINING_STYLE_BOXWISE_DIAGNOSTIC = bool(
            config.get("final_inference_enable_boxwise_diagnostic", False)
        )
        final_infer.ENABLE_INTERFACE_INTERIOR_DIAGNOSTIC = bool(
            config.get("final_inference_enable_interface_diagnostic", False)
        )
        final_infer.BOXWISE_DIAGNOSTIC_BATCH_SIZE = int(
            config.get("final_inference_boxwise_diagnostic_batch_size", 32)
        )
        final_infer.BOXWISE_BATCH_SIZE = int(
            config.get("final_inference_boxwise_batch_size", 8)
        )
        final_infer.SHOW_PLOTS = False
        final_infer.SAVE_CONSTRAINT_ARRAYS_NPZ = bool(
            config.get("final_inference_save_constraint_arrays_npz", False)
        )
        final_infer.FIG_FORMATS = ["png"]
        final_infer.OVERWRITE_OUTPUT = True
        # The HDF5 effective mask is only an evaluation mask.  Do NOT restore
        # non-evaluated cells to the original field before constraint evaluation
        # or HDF5 export: those cells can be fourth-order finite-difference
        # stencil support for valid points.  Doing so creates artificial
        # pred/orig seams and was verified to inflate the exported constraints.
        final_infer.APPLY_HDF5_EFFECTIVE_MASK_TO_WRITE = bool(
            config.get("final_inference_apply_hdf5_effective_mask_to_write", False)
        )
        print(
            "[FINAL INFERENCE] apply effective mask to field write: "
            f"{final_infer.APPLY_HDF5_EFFECTIVE_MASK_TO_WRITE}"
        )

        result = final_infer.repair_one_hdf5(
            input_hdf5=input_hdf5,
            output_hdf5=output_hdf5,
            model_pth=best_ckpt,
            config_path=infer_config_path,
            levels=[level_index],
            device=str(config.get("final_inference_device", str(device))),
            ghost_width=None,
            x_range=config.get("data_x_range", None),
            y_range=config.get("data_y_range", None),
            z_range=config.get("data_z_range", None),
            write_back=True,
            diagnostics_dir=final_dir,
        )
        print(f"[FINAL INFERENCE] Finished. Repaired HDF5: {output_hdf5}")
        if isinstance(result, dict):
            summary_path = result.get("metrics_dat")
            if summary_path:
                print(f"[FINAL INFERENCE] Constraint summary: {summary_path}")
    except Exception as exc:
        import traceback
        print(f"[ERROR] Automatic final best-model inference failed: {exc}")
        traceback.print_exc()
        if bool(config.get("final_inference_strict", False)):
            raise


def main():
    parser = argparse.ArgumentParser(description="Process some integers.")
    parser.add_argument("config", type=str, help="Path to the configuration file")
    args = parser.parse_args()
    config = load_config(args.config)
    print(f"[INFO] config path: {os.path.abspath(args.config)}")

    # Selected-correction training can now be specified either by the new
    # name-based ``trainable_correction_variables`` key or by the legacy
    # integer ``train_variable_channel_indices`` key.  The complete three-layer
    # channel layout is resolved after variable_set/num_channels are known.
    _selected_default = (
            config.get("trainable_correction_variables", None) is not None
            or config.get("train_variable_channel_indices", None) is not None
    )
    config["enable_train_selected_vars"] = bool(
        config.get("enable_train_selected_vars", _selected_default)
    )

    os.environ.setdefault("NCCL_P2P_DISABLE", str(config.get("NCCL_P2P_DISABLE", "0")))
    if str(config.get("NCCL_ASYNC_ERROR_HANDLING", "1")) == "1":
        # PyTorch has used both names across releases.  Setting both is harmless
        # and makes collective failures surface as errors instead of silent hangs.
        os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    def _get_env_int(key: str, default: int | None = None) -> int | None:
        v = os.environ.get(key, None)
        if v is None or v == "":
            return default
        try:
            return int(v)
        except Exception:
            return default

    env_world_size = _get_env_int("WORLD_SIZE", None)
    env_rank = _get_env_int("RANK", None)
    env_local_rank = _get_env_int("LOCAL_RANK", None)

    slurm_world_size = _get_env_int("SLURM_NTASKS", None)
    slurm_rank = _get_env_int("SLURM_PROCID", None)
    slurm_local_rank = _get_env_int("SLURM_LOCALID", None)

    world_size = env_world_size if env_world_size is not None else (slurm_world_size or 1)
    rank = env_rank if env_rank is not None else (slurm_rank or 0)
    local_rank = env_local_rank if env_local_rank is not None else (slurm_local_rank or 0)

    use_ddp = world_size > 1
    ddp_backend = str(config.get("ddp_backend", "nccl"))
    ddp_init_method = str(config.get("ddp_init_method", "env://"))
    ddp_timeout_min = float(config.get("ddp_timeout_min", 30.0))

    # Bind each process to its local CUDA device *before* NCCL process-group
    # initialisation or any CUDA RNG call.  Initialising NCCL first can leave the
    # first collective/barrier with an ambiguous device mapping and is a common
    # source of multi-GPU startup hangs.
    if torch.cuda.is_available():
        if use_ddp:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            torch.cuda.set_device(0)
            device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    if use_ddp:
        if ddp_backend == "nccl" and device.type != "cuda":
            raise RuntimeError("DDP with NCCL requires CUDA for multi-GPU training.")
        print(
            f"[DDP rank={rank}] binding LOCAL_RANK={local_rank} to {device} before init_process_group",
            flush=True,
        )
        dist.init_process_group(
            backend=ddp_backend,
            init_method=ddp_init_method,
            timeout=timedelta(minutes=ddp_timeout_min),
        )
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        print(f"[DDP rank={rank}] process group initialised on {device}", flush=True)

    # Seed only after the local CUDA device has been selected.  In particular,
    # avoid torch.cuda.manual_seed_all() before set_device(), which needlessly
    # touches every visible GPU from every torchrun process.
    base_seed = int(config.get("seed", 3))
    torch.default_generator.manual_seed(base_seed)
    np.random.seed(base_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(base_seed)

    # Performance/reproducibility trade-off is explicit instead of forcing the
    # slow deterministic cuDNN path for every run.
    cudnn_deterministic = bool(config.get("cudnn_deterministic", False))
    cudnn_benchmark = bool(config.get("cudnn_benchmark", not cudnn_deterministic))
    if cudnn_deterministic and cudnn_benchmark:
        print("[WARN] cudnn_deterministic=True with cudnn_benchmark=True; disabling benchmark.")
        cudnn_benchmark = False
    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(config.get("allow_tf32", True))
        torch.backends.cudnn.allow_tf32 = bool(config.get("allow_tf32", True))
        try:
            torch.set_float32_matmul_precision(str(config.get("float32_matmul_precision", "high")))
        except Exception:
            pass

    is_main = rank == 0
    os.environ["WANDB_MODE"] = "offline" if is_main else "disabled"

    if not is_main:
        try:
            wandb.init(mode="disabled")
        except Exception as _e:
            print(f"[WARN] wandb.init(mode='disabled') failed on rank {rank}: {_e}")

    if is_main:
        master_addr = os.environ.get("MASTER_ADDR", "")
        master_port = os.environ.get("MASTER_PORT", "")
        slurm_nnodes = os.environ.get("SLURM_NNODES", "")
        slurm_nodelist = os.environ.get("SLURM_NODELIST", "")
        print("[DDP] use_ddp:", use_ddp)
        print("[DDP] backend:", ddp_backend)
        print("[DDP] init_method:", ddp_init_method)
        print("[DDP] world_size:", world_size)
        print("[DDP] master:", f"{master_addr}:{master_port}" if master_addr or master_port else "(env not set)")
        if slurm_nnodes or slurm_nodelist:
            print("[DDP] slurm:", f"NNODES={slurm_nnodes} NODELIST={slurm_nodelist}")
        print(
            "[DDP] env summary:",
            f"RANK={os.environ.get('RANK','')} LOCAL_RANK={os.environ.get('LOCAL_RANK','')} WORLD_SIZE={os.environ.get('WORLD_SIZE','')}",
            f"| SLURM_PROCID={os.environ.get('SLURM_PROCID','')} SLURM_LOCALID={os.environ.get('SLURM_LOCALID','')} SLURM_NTASKS={os.environ.get('SLURM_NTASKS','')}",
        )
        if use_ddp and ddp_init_method == "env://" and (not master_addr or not master_port):
            print(
                "[WARN] DDP init_method is env:// but MASTER_ADDR/MASTER_PORT are not fully set. "
                "For multi-node runs, launch with torchrun or ensure MASTER_ADDR and MASTER_PORT are exported."
            )

    def ddp_barrier(tag: str = "") -> None:
        if not use_ddp:
            return
        if bool(config.get("ddp_debug_barriers", False)):
            print(f"[DDP rank={rank}] ENTER barrier {tag}", flush=True)
        # Device selection has already happened before init_process_group, so a
        # plain barrier is sufficient and avoids version-specific device_ids
        # behaviour in NCCL.
        dist.barrier()
        if bool(config.get("ddp_debug_barriers", False)):
            print(f"[DDP rank={rank}] LEAVE barrier {tag}", flush=True)

    n_steps = config["n_steps"]
    batch_size = config["batch_size"]
    train_ratio = config["train_ratio"]
    write_out_freq = config["write_out_freq"]
    live_plot_enabled = bool(config.get("live_plot_enabled", False))
    live_plot_every = int(config.get("live_plot_every", 50))
    enable_interpolation_visualization = bool(
        config.get("enable_interpolation_visualization", False)
    )

    res_level = config["res_level"]
    scaling_factor = config["scaling_factor"]
    factor = config["factor"]
    kernel_size = config["kernel_size"]
    padding = config["padding"]
    padding_mode = config.get("padding_mode", "zeros")
    num_layers = config["num_layers"]
    nonlinearity = config["nonlinearity"]
    masking_percentage = config.get("masking_percentage", 0.1)
    mask_type = config.get("mask_type", "random")
    downsample = config["downsample"]
    align_corners = config["align_corners"]
    norm_type = config.get("norm_type", None)
    norm_num_groups = config.get("norm_num_groups", 8)
    hidden_channels = int(config.get("hidden_channels", 64))
    model_dtype = _parse_model_dtype(config.get("model_dtype", "float32"))
    require_fp64_model = bool(config.get("require_fp64_model", False))
    if require_fp64_model:
        if model_dtype is not torch.float64:
            raise RuntimeError(
                "require_fp64_model=true, but model_dtype is not float64. "
                f"Resolved model_dtype={model_dtype}."
            )
        if bool(config.get("cnn_amp_bfloat16", False)):
            raise RuntimeError(
                "require_fp64_model=true is incompatible with cnn_amp_bfloat16=true. "
                "Disable BF16 autocast for the FP64 NR baseline."
            )
    hdf5_level = str(config.get("hdf5_level", "level_0"))

    variable_set = str(config.get("variable_set", "gr")).strip().lower()
    if variable_set == "bosonstar":
        default_num_channels = 29
    else:
        default_num_channels = 25
    num_channels = int(config.get("num_channels", default_num_channels))

    # Resolve the three independent channel layers:
    #   (1) full NR state, (2) CNN-visible context, (3) learned correction set.
    # The resolved integer lists are written back into ``config`` so every
    # training, validation, checkpoint, visualization and inference path uses
    # exactly the same mapping.
    config = configure_channel_layers(
        config,
        variable_set=variable_set,
        num_channels=num_channels,
    )

    scalar_mass = float(config.get("scalar_mass", 1.0))
    G_Newton = float(config.get("G_Newton", 1.0))

    if is_main:
        print(
            "[INFO] variable configuration: "
            f"variable_set={variable_set}, "
            f"num_channels={num_channels}, "
            f"scalar_mass={scalar_mass}, "
            f"G_Newton={G_Newton}"
        )
        print(
            f"[INFO] model configuration: hidden_channels={hidden_channels}, "
            f"model_dtype={model_dtype}"
        )
        print("[INFO] Three-layer channel layout:")
        for _line in format_channel_layer_summary(config).splitlines():
            print(f"[INFO]   {_line}")

    filenamesX = config["filenamesX"].format(res_level=res_level)
    restart = config["restart"]
    file_path = config["file_path"]
    sample_size = config.get("sample_size", None)
    sample_ratio = config.get("sample_ratio", 1.0)
    positions_file = config.get("positions_file", None)
    data_x_range = config.get("data_x_range", None)
    data_y_range = config.get("data_y_range", None)
    data_z_range = config.get("data_z_range", None)
    use_chi_topk = config.get("use_chi_topk", False)
    chi_topk_k = config.get("chi_topk_k", None)

    def _parse_optional_float_config_value(value, key_name):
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

    def _get_config_value_with_aliases(cfg, primary_key, legacy_keys, default=None):
        if primary_key in cfg:
            return cfg[primary_key], primary_key
        for key in legacy_keys:
            if key in cfg:
                return cfg[key], key
        return default, None

    use_channel_range_mask_value, use_channel_range_mask_source = _get_config_value_with_aliases(
        config,
        "use_channel_range_mask",
        ("use_chi_hard_mask",),
        False,
    )
    use_channel_range_mask = bool(use_channel_range_mask_value)

    range_mask_min_value, range_mask_min_source = _get_config_value_with_aliases(
        config,
        "range_mask_min",
        ("chi_hard_mask_min",),
        0.1,
    )
    range_mask_min = _parse_optional_float_config_value(
        range_mask_min_value,
        "range_mask_min",
    )

    range_mask_max_value, range_mask_max_source = _get_config_value_with_aliases(
        config,
        "range_mask_max",
        ("chi_hard_mask_max",),
        None,
    )
    range_mask_max = _parse_optional_float_config_value(
        range_mask_max_value,
        "range_mask_max",
    )

    range_mask_channel_value, range_mask_channel_source = _get_config_value_with_aliases(
        config,
        "range_mask_channel",
        ("chi_hard_mask_channel",),
        0,
    )
    range_mask_channel = int(range_mask_channel_value)

    if (
            range_mask_min is not None
            and range_mask_max is not None
            and range_mask_min > range_mask_max
    ):
        raise ValueError(
            f"Invalid channel range mask: min={range_mask_min} > max={range_mask_max}."
        )

    enable_constraint_visualization = config.get("enable_constraint_visualization", True)
    enable_constraint_loss_visualization = config.get("enable_constraint_loss_visualization", False)
    constraint_loss_vis_every = int(config.get("constraint_loss_vis_every", 0))
    constraint_loss_vis_num_boxes = int(config.get("constraint_loss_vis_num_boxes", 10))
    constraint_loss_vis_use_loss_grad = bool(config.get("constraint_loss_vis_use_loss_grad", False))
    constraint_loss_vis_batch_size = int(config.get("constraint_loss_vis_batch_size", 8))

    constraint_compute_device = config.get("constraint_compute_device", None)
    if is_main:
        print(f"[INFO] constraint_compute_device = {constraint_compute_device!r}")
        legacy_range_mask_keys = {
                                     use_channel_range_mask_source,
                                     range_mask_min_source,
                                     range_mask_max_source,
                                     range_mask_channel_source,
                                 } - {None, "use_channel_range_mask", "range_mask_min", "range_mask_max", "range_mask_channel"}
        if legacy_range_mask_keys:
            print(
                "[INFO] legacy range-mask config keys detected: "
                f"{sorted(legacy_range_mask_keys)}. "
                "Please migrate to use_channel_range_mask / range_mask_min / "
                "range_mask_max / range_mask_channel."
            )
        print(
            "[INFO] channel range mask: "
            f"use_channel_range_mask={use_channel_range_mask}, "
            f"range_mask_min={range_mask_min}, "
            f"range_mask_max={range_mask_max}, "
            f"range_mask_channel={range_mask_channel}"
        )
        print(
            "[INFO] HDF5-level mask: "
            f"use_hdf5_percentile_mask={bool(config.get('use_hdf5_percentile_mask', False))}, "
            f"hdf5_percentile_exclude_lowest_frac={config.get('hdf5_percentile_exclude_lowest_frac', 0.05)}, "
            f"hdf5_percentile_channel={config.get('hdf5_percentile_channel', 0)}, "
            f"use_hdf5_range_mask={bool(config.get('use_hdf5_range_mask', False))}, "
            f"range_mask_min={config.get('range_mask_min', None)}, "
            f"range_mask_max={config.get('range_mask_max', None)}, "
            f"range_mask_channel={config.get('range_mask_channel', 0)}, "
            f"hdf5_mask_combine_mode={config.get('hdf5_mask_combine_mode', 'and')}"
        )
        print(
            "[INFO] live plot: "
            f"live_plot_enabled={live_plot_enabled}, "
            f"live_plot_every={live_plot_every}"
        )
        print(
            "[INFO] interpolation visualization: "
            f"enabled={enable_interpolation_visualization}"
        )
        print(
            "[INFO] residual scaling: "
            f"mode={config.get('res_scale_mode', 'schedule')}, "
            f"fixed={config.get('res_scale_fixed', 1.0)}"
        )

    loss_mode = "improvement"
    mu = config.get("mu", 1.0)
    alpha = config.get("alpha", 0.01)
    tail_fraction = config.get("tail_fraction", None)
    tail_weight = config.get("tail_weight", 0.1)
    ham_mom_version = config.get("ham_mom_version", "default")
    data_weight = config.get("data_weight", 0.0)
    constraint_objective = str(config.get("constraint_objective", "legacy")).strip().lower()
    constraint_smoothmax_tau = float(config.get("constraint_smoothmax_tau", 0.20))
    constraint_ratio_eps = float(config.get("constraint_ratio_eps", 1e-30))

    # Legacy composite-loss parameters are still parsed for backward
    # compatibility, but are inactive when constraint_objective is
    # ``balanced_smoothmax``.
    rel_weight = config.get("rel_weight", 1.0)
    abs_weight = config.get("abs_weight", 0.0)
    alpha_improve = config.get("alpha_improve", 1e-2)
    mom_alpha_improve = config.get("mom_alpha_improve", 1e-1)
    mom_improve_weight = config.get("mom_improve_weight", 1.0)

    lr_adam = config.get("lr_adam", 1e-3)
    lr_bfgs = config.get("lr_bfgs", 0.1)
    max_grad_norm = config.get("max_grad_norm", 5.0)

    lr_scheduler_type = config.get("lr_scheduler", "onecycle")
    max_lr = config.get("max_lr", 1e-3)
    warmup_steps = config.get("warmup_steps", 0)
    base_lr = config.get("base_lr", 1e-6)
    T_0 = config.get("T_0", max(1, n_steps // 4))
    T_mult = config.get("T_mult", 1)
    cycle_decay = config.get("cycle_decay", 0.7)
    eta_min = config.get("eta_min", 1e-5)
    decay_ratio = config.get("decay_ratio", 0.1)
    cosine_decay_steps = int(config.get("cosine_decay_steps", n_steps))

    init_method = config.get("init_method", "he")
    output_layer_zero_init = config.get("output_layer_zero_init", True)

    loss_type = config["loss"]

    # Keep experiment output names short and explicit.
    # Set, for example, `run_name: rs1p0` in the YAML.
    # AIXNR_RUN_NAME can be used as a temporary command-line override.
    run_name = str(config.get("run_name", "run")).strip()
    env_run_name = os.getenv("AIXNR_RUN_NAME", "").strip()
    if env_run_name:
        run_name = env_run_name
    if not run_name:
        run_name = "run"
    if os.path.basename(run_name) != run_name or run_name in {".", ".."}:
        raise ValueError(
            f"Invalid run_name={run_name!r}. Use a simple directory name without '/' or '..'."
        )

    folder_name = os.path.join("models", run_name)
    os.makedirs(folder_name, exist_ok=True)

    if is_main:
        print(f"[INFO] run_name: {run_name}")
        print(f"[INFO] output directory: {folder_name}")

    if is_main:
        init_wandb(config, folder_name)
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)
        shutil.copy(args.config, folder_name)

        numrelsr_src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        numrelsr_dst = os.path.join(folder_name, "NumRelSR")
        print(f"[INFO] Copying source from: {numrelsr_src} -> {numrelsr_dst}")
        if os.path.exists(numrelsr_src):
            shutil.copytree(numrelsr_src, numrelsr_dst, dirs_exist_ok=True)
            print(f"[INFO] Saved NumRelSR folder to: {numrelsr_dst}")
        else:
            print(f"[WARNING] NumRelSR source folder not found: {numrelsr_src}")

        writer = init_tensorboard_writer(folder_name)
        param_logger = ParameterDistributionLogger(folder_name, log_frequency=10)
        print(f"[INFO] Parameter distribution logger initialized. Save directory: {param_logger.para_distri_dir}")
    else:
        writer = None
        param_logger = None

    # GPU-memory profiling is useful for debugging, but the CSV logger calls
    # torch.cuda.synchronize() at every measurement point.  Keep both memory
    # loggers opt-in for production training so CUDA kernels can remain
    # asynchronous.
    gpu_mem_logger = None
    enable_gpu_mem_tb_logger = bool(config.get("enable_gpu_mem_tb_logger", False))
    if (
            enable_gpu_mem_tb_logger
            and is_main
            and writer is not None
            and torch.cuda.is_available()
            and device.type == "cuda"
    ):
        mem_interval_s = float(config.get("gpu_mem_log_interval_s", 0.1))
        if mem_interval_s > 0:
            gpu_mem_logger = _GpuMemTBLogger(writer=writer, device=device, interval_s=mem_interval_s)
            gpu_mem_logger.start()
            atexit.register(gpu_mem_logger.stop)

    mem_csv_logger = None
    enable_gpu_mem_csv_logger = bool(config.get("enable_gpu_mem_csv_logger", False))
    if (
            enable_gpu_mem_csv_logger
            and is_main
            and torch.cuda.is_available()
            and device.type == "cuda"
    ):
        mem_csv_logger = _GpuMemCSVLogger(
            csv_path=os.path.join(folder_name, "gpu_mem_breakdown.csv"),
            device=device,
        )
        atexit.register(mem_csv_logger.flush)

    num_varsX = num_channels
    h5_paths = sorted(glob.glob(filenamesX))
    if not h5_paths:
        raise FileNotFoundError(f"No HDF5 files matched {filenamesX!r}")
    if sample_size is not None and sample_size < len(h5_paths):
        h5_paths = h5_paths[:sample_size]

    serialize_ddp_load = bool(config.get("ddp_serialize_data_load", True))
    ddp_shared_fs = bool(config.get("ddp_shared_fs", False))
    ddp_run_id = str(config.get("ddp_run_id", os.environ.get("SLURM_JOB_ID", str(time_stamp))))
    ddp_cache_path = os.path.join(folder_name, f"ddp_data_cache_{ddp_run_id}.pt")
    ddp_positions_cache_path = os.path.join(folder_name, f"ddp_positions_cache_{ddp_run_id}.pt")
    ddp_cache_wait_timeout = float(config.get("ddp_cache_wait_timeout", 1800))

    if use_ddp and serialize_ddp_load and not ddp_shared_fs:
        if is_main:
            print(
                "[WARN] ddp_serialize_data_load is enabled but ddp_shared_fs is false. "
                "On multi-node this can deadlock because cache files are not visible across nodes. "
                "Disabling serialized data load; each rank will load data independently."
            )
        serialize_ddp_load = False

    if use_ddp and serialize_ddp_load:
        if is_main:
            dataX, mask_valid, mask_domain, sample_indices, box_to_h5 = load_training_data_with_masks(
                h5_paths,
                num_varsX,
                sample_size=sample_size,
                return_indices=True,
                return_box_to_h5=True,
                level_name=hdf5_level,
                x_range=data_x_range,
                y_range=data_y_range,
                z_range=data_z_range,
                variable_set=variable_set,
                config=config,
            )
            tmp_cache_path = f"{ddp_cache_path}.tmp"
            torch.save(
                {
                    "dataX": dataX,
                    "mask_valid": mask_valid,
                    "mask_domain": mask_domain,
                    "sample_indices": sample_indices,
                    "h5_paths": h5_paths,
                    "box_to_h5": box_to_h5,
                },
                tmp_cache_path,
            )
            os.replace(tmp_cache_path, ddp_cache_path)
        if not is_main:
            t_wait = time.time()
            last_size = -1
            stable_ticks = 0
            while True:
                if os.path.exists(ddp_cache_path):
                    try:
                        current_size = os.path.getsize(ddp_cache_path)
                    except OSError:
                        current_size = -1
                    if current_size == last_size and current_size > 0:
                        stable_ticks += 1
                    else:
                        stable_ticks = 0
                        last_size = current_size
                    if stable_ticks >= 2:
                        break
                if time.time() - t_wait > ddp_cache_wait_timeout:
                    raise TimeoutError(f"Timeout waiting for DDP data cache: {ddp_cache_path}")
                time.sleep(1.0)
        if not is_main:
            if not os.path.exists(ddp_cache_path):
                raise FileNotFoundError(f"DDP data cache not found: {ddp_cache_path}")
            load_attempts = 0
            while True:
                try:
                    cache = torch.load(ddp_cache_path, map_location="cpu")
                    break
                except OSError:
                    load_attempts += 1
                    if time.time() - t_wait > ddp_cache_wait_timeout:
                        raise
                    time.sleep(min(2 ** load_attempts, 5))
            dataX = cache["dataX"]
            mask_valid = cache["mask_valid"]
            mask_domain = cache["mask_domain"]
            sample_indices = cache["sample_indices"]
            h5_paths = cache["h5_paths"]
            box_to_h5 = cache.get("box_to_h5")
    else:
        dataX, mask_valid, mask_domain, sample_indices, box_to_h5 = load_training_data_with_masks(
            filenamesX,
            num_varsX,
            sample_size=sample_size,
            return_indices=True,
            return_box_to_h5=True,
            level_name=hdf5_level,
            x_range=data_x_range,
            y_range=data_y_range,
            z_range=data_z_range,
            variable_set=variable_set,
        )
        # No barrier is required here: every rank owns an identical CPU copy
        # and can continue independently.  The DDP constructor later performs
        # the first required model synchronisation.  Avoiding an eager NCCL
        # barrier also makes startup robust on systems where the first collective
        # is sensitive to device-binding order.

    if is_main:
        print(f"[INFO] Loaded dataX shape: {dataX.shape}")
        print(f"[INFO] Config expects num_channels = {num_channels}")

    if int(dataX.shape[1]) != int(num_channels):
        raise RuntimeError(
            "[FATAL] Loaded data channel mismatch: "
            f"dataX.shape[1]={int(dataX.shape[1])}, "
            f"but config num_channels={int(num_channels)}, "
            f"variable_set={variable_set}"
        )

    data_all = dataX
    data_all_full = dataX

    if use_ddp and serialize_ddp_load:
        if is_main:
            positions_full = _build_positions_from_hdf5_paths(
                h5_paths,
                level_name=hdf5_level,
                x_range=data_x_range,
                y_range=data_y_range,
                z_range=data_z_range,
                variable_set=variable_set,
            )
            tmp_positions_path = f"{ddp_positions_cache_path}.tmp"
            torch.save({"positions_full": positions_full}, tmp_positions_path)
            os.replace(tmp_positions_path, ddp_positions_cache_path)
        else:
            t_wait = time.time()
            last_size = -1
            stable_ticks = 0
            while True:
                if os.path.exists(ddp_positions_cache_path):
                    try:
                        current_size = os.path.getsize(ddp_positions_cache_path)
                    except OSError:
                        current_size = -1
                    if current_size == last_size and current_size > 0:
                        stable_ticks += 1
                    else:
                        stable_ticks = 0
                        last_size = current_size
                    if stable_ticks >= 2:
                        break
                if time.time() - t_wait > ddp_cache_wait_timeout:
                    raise TimeoutError(f"Timeout waiting for DDP positions cache: {ddp_positions_cache_path}")
                time.sleep(1.0)
            load_attempts = 0
            while True:
                try:
                    cache = torch.load(ddp_positions_cache_path, map_location="cpu")
                    break
                except OSError:
                    load_attempts += 1
                    if time.time() - t_wait > ddp_cache_wait_timeout:
                        raise
                    time.sleep(min(2 ** load_attempts, 5))
            positions_full = cache.get("positions_full")
    else:
        positions_full = _build_positions_from_hdf5_paths(
            h5_paths,
            level_name=hdf5_level,
            x_range=data_x_range,
            y_range=data_y_range,
            z_range=data_z_range,
            variable_set=variable_set,
        )
    positions_all = positions_full
    positions_full_all = positions_full

    oneoverdx_from_h5 = None
    try:
        _, dx_h5, _, _, _ = load_level_volume(
            h5_paths[0],
            level_name=hdf5_level,
            x_range=data_x_range,
            y_range=data_y_range,
            z_range=data_z_range,
            variable_set=variable_set,
        )
        dx0 = float(dx_h5[0])
        if dx0 != 0.0:
            oneoverdx_from_h5 = 1.0 / dx0
    except Exception:
        oneoverdx_from_h5 = None
    if positions_all is not None:
        if sample_indices is not None and len(sample_indices) > 0:
            max_idx = int(np.max(sample_indices))
            if max_idx < positions_all.shape[0]:
                if len(sample_indices) != positions_all.shape[0]:
                    positions_all = positions_all[sample_indices]
            else:
                print(
                    f"[WARN] sample_indices max {max_idx} exceeds positions_all size {positions_all.shape[0]}; "
                    "skip positions_all subsetting."
                )
        if positions_all.shape[0] != dataX.shape[0]:
            print(
                f"[WARN] positions_all rows {positions_all.shape[0]} != dataX boxes {dataX.shape[0]}; "
                f"skip auto positions."
            )
            positions_all = None
    expected_boxes = positions_full.shape[0] if positions_full is not None else dataX.shape[0]
    if positions_full is not None and dataX.shape[0] != positions_full.shape[0]:
        print(
            f"[WARN] dataX boxes {dataX.shape[0]} != HDF5 positions {positions_full.shape[0]}; "
            "using positions count for neighbor map."
        )
    neighbor_map = build_neighbor_map_from_hdf5_paths(
        h5_paths,
        level_name=hdf5_level,
        x_range=data_x_range,
        y_range=data_y_range,
        z_range=data_z_range,
        expected_boxes=expected_boxes,
        variable_set=variable_set,
    )
    neighbor_map_full = neighbor_map
    if neighbor_map is None:
        raise ValueError(
            "Neighbor map could not be built from HDF5 positions. "
            "Halo-based constraint computation requires per-box positions."
        )

    plane_data_tensor = None
    plane_positions = None
    if enable_constraint_loss_visualization and h5_paths:
        first_h5_path = h5_paths[0]
        plane_data_tensor = load_training_data(
            first_h5_path,
            num_varsX,
            sample_size=None,
            level_name=hdf5_level,
            x_range=data_x_range,
            y_range=data_y_range,
            z_range=data_z_range,
            variable_set=variable_set,
        )
        plane_positions = _build_positions_from_hdf5_paths(
            first_h5_path,
            level_name=hdf5_level,
            x_range=data_x_range,
            y_range=data_y_range,
            z_range=data_z_range,
            variable_set=variable_set,
        )
    elif is_main:
        print("[INFO] Skipping plane-data preload (constraint-loss visualization disabled).")

    topk_idx = None
    if use_chi_topk:
        if dataX.ndim != 5:
            raise ValueError(f"[chi_topk] Expected dataX with shape (N, C, D, H, W), got {tuple(dataX.shape)}")

        N_boxes = dataX.shape[0]
        if chi_topk_k is None:
            chi_topk_k_eff = N_boxes
        else:
            try:
                chi_topk_k_eff = int(chi_topk_k)
            except Exception:
                raise ValueError(f"[chi_topk] chi_topk_k must be an int, got {chi_topk_k!r}")
        chi_topk_k_eff = max(1, min(chi_topk_k_eff, N_boxes))

        print(f"[chi_topk] Enabled: selecting Top-{chi_topk_k_eff} boxes by chi MAD (from {N_boxes} total)...")
        chi_mad = compute_chi_mad(dataX, chi_channel=0)
        if chi_mad.shape[0] != N_boxes:
            raise RuntimeError(f"[chi_topk] chi_mad length {chi_mad.shape[0]} does not match number of boxes {N_boxes}")

        topk_idx = select_topk_indices_by_chi_mad(chi_mad, chi_topk_k_eff)
        if topk_idx.numel() == 0:
            raise RuntimeError("[chi_topk] No boxes selected; check chi_topk_k and data.")

        dataX = dataX[topk_idx]
        mask_valid = mask_valid[topk_idx]
        mask_domain = mask_domain[topk_idx]
        data_all = data_all_full
        positions_all = positions_full_all
        neighbor_map = neighbor_map_full
        print(f"[chi_topk] Selected dataX shape: {dataX.shape}")

    if enable_constraint_visualization and is_main:
        print(f"[INFO] Starting constraint-space visualization...")
        constraint_viz_dir = os.path.join(folder_name, "constraint_visualization")

        oneoverdx = oneoverdx_from_h5
        if oneoverdx is None:
            raise ValueError("Failed to read dx from HDF5; check hdf5_level and dataset metadata.")

        box_indices = topk_idx if topk_idx is not None else None
        visualize_constraint_space(
            dataset=h5_paths,
            oneoverdx=oneoverdx,
            output_dir=constraint_viz_dir,
            boxes_per_batch=batch_size,
            box_indices=box_indices,
        )
        print(f"[INFO] Constraint-space visualization complete: {constraint_viz_dir}")
    else:
        print(f"[INFO] Constraint-space visualization skipped (disabled in config)")

    if is_main:
        plt.imshow(dataX[0, 0, 8, :, :], cmap="viridis")
        plt.colorbar()
        plt.title("2D Array Plot chi (z=0 slice)")
        plt.savefig(f"{folder_name}/testarray.png")

    net = SuperResolution3DNet(
        factor,
        scaling_factor=scaling_factor,
        num_layers=num_layers,
        hidden_channels=hidden_channels,
        kernel_size=kernel_size,
        padding=padding,
        padding_mode=padding_mode,
        nonlinearity=nonlinearity,
        masking_percentage=masking_percentage,
        mask_type=mask_type,
        align_corners=align_corners,
        norm_type=norm_type,
        norm_num_groups=norm_num_groups,
        dtype=model_dtype,
        num_channels=num_channels,
        input_channel_indices=config.get("network_input_channel_indices", None),
        output_channel_indices=(
            config.get("trainable_correction_channel_indices", None)
            if bool(config.get("compact_trainable_tail", False))
            else None
        ),
    ).to(device=device, dtype=model_dtype)

    # Precision guard for the NR-sensitive stable baseline.  This verifies the
    # *actual instantiated network*, rather than trusting the YAML string.
    floating_param_dtypes = {p.dtype for p in net.parameters() if p.is_floating_point()}
    if require_fp64_model and floating_param_dtypes != {torch.float64}:
        raise RuntimeError(
            "FP64 precision guard failed: expected every floating model parameter "
            f"to be torch.float64, got {sorted(map(str, floating_param_dtypes))}."
        )
    print(
        "[INFO] Model precision: "
        f"requested={model_dtype}, actual_parameter_dtypes={sorted(map(str, floating_param_dtypes))}, "
        f"bf16_autocast={bool(config.get('cnn_amp_bfloat16', False))}"
    )

    print(f"[INFO] Net full-state channels = {int(net.full_channels)}")
    print(
        f"[INFO] Net visible/input channels = {int(net.network_input_channels)} "
        f"{list(config.get('network_input_variables', []))}"
    )
    print(
        f"[INFO] Net learned correction channels = {int(getattr(net, 'correction_channels', net.channels))} "
        f"{list(config.get('trainable_correction_variables', []))} "
        f"(compact_trainable_tail={bool(config.get('compact_trainable_tail', False))})"
    )
    if int(net.channels) != int(num_channels):
        raise RuntimeError(
            "[FATAL] Model channel mismatch: "
            f"net.channels={int(net.channels)}, config num_channels={int(num_channels)}"
        )

    checkpoint_data = None
    resume_step = 0
    best_val_loss_from_ckpt = None
    epochs_no_improve = 0

    if config.get("restart", False):
        ckpt_path = config.get("file_path", "")
        if not ckpt_path or not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"restart=True but checkpoint file not found: {ckpt_path!r}")
        checkpoint_data = _load_checkpoint_for_resume(ckpt_path, device)
        state_dict = _safe_extract_checkpoint_state_dict(checkpoint_data)
        state_dict = _strip_module_prefix_if_present(state_dict)
        load_result = net.load_state_dict(state_dict, strict=False)
        _report_load_state_dict_result(load_result, prefix="[CKPT:model]")
        print(f"[CKPT] Loaded model weights from {ckpt_path}")
        _check_named_tensors_finite(net.named_parameters(), prefix="[CKPT:param]")
        if isinstance(checkpoint_data, dict):
            ckpt_step = checkpoint_data.get("step", None)
            if ckpt_step is not None:
                try:
                    resume_step = int(ckpt_step) + 1
                except Exception:
                    resume_step = 0
            best_val_loss_from_ckpt = checkpoint_data.get("best_val_loss", None)
            try:
                if best_val_loss_from_ckpt is not None:
                    best_val_loss_from_ckpt = float(best_val_loss_from_ckpt)
            except Exception:
                best_val_loss_from_ckpt = None
            try:
                epochs_no_improve = int(checkpoint_data.get("epochs_no_improve", 0))
            except Exception:
                epochs_no_improve = 0

    if not config.get("restart", False):
        print(
            f"[DDP rank={rank}] BEGIN {init_method} initialization on {device}",
            flush=True,
        )
        initialize_model(
            net,
            method=init_method,
            output_layer_zero_init=output_layer_zero_init,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        print(
            f"[DDP rank={rank}] END {init_method} initialization on {device}",
            flush=True,
        )

    if use_ddp:
        print(
            f"[DDP rank={rank}] BEGIN DDP model wrapping on {device}",
            flush=True,
        )
        net = DDP(
            net,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        print(
            f"[DDP rank={rank}] END DDP model wrapping on {device}",
            flush=True,
        )

    oneoverdx = oneoverdx_from_h5
    if oneoverdx is None:
        raise ValueError("Failed to read dx from HDF5; check hdf5_level and dataset metadata.")
    config["oneoverdx"] = oneoverdx
    print("oneoverdx:", oneoverdx)

    print("[INFO] Precomputing true constraints for all samples (Ham_true, Mom_true)...")
    cache_path = os.path.join(folder_name, "true_constraints_cache.pt")
    source_data = data_all_full if topk_idx is not None else dataX
    source_neighbor_map = neighbor_map_full if topk_idx is not None else neighbor_map
    if use_ddp and bool(config.get("ddp_parallel_constraint_cache", True)):
        ham_true_all, mom_true_all = _precompute_true_constraints_ddp_sharded(
            dataX=source_data,
            oneoverdx=oneoverdx,
            device=device,
            batch_size=batch_size,
            constraint_compute_device=constraint_compute_device,
            neighbor_map=source_neighbor_map,
            hdf5_paths=h5_paths,
            level_name=hdf5_level,
            x_range=data_x_range,
            y_range=data_y_range,
            z_range=data_z_range,
            variable_set=variable_set,
            scalar_mass=scalar_mass,
            G_Newton=G_Newton,
            rank=rank,
            world_size=world_size,
        )
        if is_main:
            torch.save({"ham": ham_true_all, "mom": mom_true_all}, cache_path)
    else:
        ham_true_all, mom_true_all = compute_true_constraints(
            dataX=source_data,
            oneoverdx=oneoverdx,
            device=device,
            batch_size=batch_size,
            constraint_compute_device=constraint_compute_device,
            neighbor_map=source_neighbor_map,
            hdf5_paths=h5_paths,
            level_name=hdf5_level,
            x_range=data_x_range,
            y_range=data_y_range,
            z_range=data_z_range,
            variable_set=variable_set,
            scalar_mass=scalar_mass,
            G_Newton=G_Newton,
        )
    if sample_indices is not None and len(sample_indices) != ham_true_all.shape[0]:
        ham_true_all = ham_true_all[sample_indices]
        mom_true_all = mom_true_all[sample_indices]
    if topk_idx is not None:
        ham_true_all = ham_true_all[topk_idx.cpu()]
        mom_true_all = mom_true_all[topk_idx.cpu()]
    print(f"[INFO] Cached true constraints: ham_true_all {tuple(ham_true_all.shape)}, mom_true_all {tuple(mom_true_all.shape)}")

    # Fixed reference RMS values for validation checkpoint selection.  They
    # come from the cached reference constraints and therefore do not drift
    # with the training objective.
    with torch.no_grad():
        _ham_ref_abs = ham_true_all.abs().double()
        _mom_ref_norm = torch.linalg.norm(mom_true_all, dim=-1).double()
        if mask_valid is not None and tuple(mask_valid.shape) == tuple(_ham_ref_abs.shape):
            _mask_ref = mask_valid.to(device=_ham_ref_abs.device, dtype=torch.bool)
            _ham_ref_vals = _ham_ref_abs[_mask_ref]
            _mom_ref_vals = _mom_ref_norm[_mask_ref]
        else:
            _ham_ref_vals = _ham_ref_abs.reshape(-1)
            _mom_ref_vals = _mom_ref_norm.reshape(-1)
        best_ref_ham_l1 = float(torch.mean(_ham_ref_vals).item())
        best_ref_mom_l1 = float(torch.mean(_mom_ref_vals).item())
        best_ref_ham_rms = float(torch.sqrt(torch.mean(_ham_ref_vals ** 2) + 1e-30).item())
        best_ref_mom_rms = float(torch.sqrt(torch.mean(_mom_ref_vals ** 2) + 1e-30).item())

    if is_main:
        print(
            "[INFO] Best-checkpoint reference diagnostics: "
            f"Ham L1={best_ref_ham_l1:.6e}, Ham L2={best_ref_ham_rms:.6e}, "
            f"Mom L1={best_ref_mom_l1:.6e}, Mom L2={best_ref_mom_rms:.6e}"
        )

    if is_main:
        with torch.no_grad():
            ham_abs = ham_true_all.abs().double()
            mom_norm = torch.linalg.norm(mom_true_all, dim=-1).double()
            ham_phys = ham_abs[:, 1:-1, 1:-1, 1:-1]
            mom_phys = mom_norm[:, 1:-1, 1:-1, 1:-1]
            dx = 1.0 / oneoverdx
            cell_volume = dx ** 3
            ham_total_l2 = torch.sqrt((ham_phys ** 2 * cell_volume).mean() + 1e-30)
            mom_total_l2 = torch.sqrt((mom_phys ** 2 * cell_volume).mean() + 1e-30)
            print("[INFO] True constraints L2 (physical region only):")
            print(f"  Hamiltonian: {ham_total_l2.item():.6e}")
            print(f"  Momentum   : {mom_total_l2.item():.6e}")

    ham_true_log_all = torch.log10(torch.abs(ham_true_all).double() + 1e-30)
    mom_true_log_all = torch.log10(
        torch.linalg.norm(mom_true_all, dim=-1).double() + 1e-30
    )

    if sample_indices is not None:
        global_indices = sample_indices
    else:
        global_indices = np.arange(data_all.shape[0])
    if topk_idx is not None:
        global_indices = np.asarray(global_indices)[topk_idx.cpu().numpy()]

    val_batch_size = config.get("val_batch_size", None)
    dataloader_num_workers = int(config.get("num_workers", 0))
    dataloader_pin_memory = bool(config.get("pin_memory", False))
    dataloader_persistent_workers = config.get("persistent_workers", None)
    train_loader, val_loader = split_dataset_with_constraints_and_masks(
        dataX,
        ham_true_all,
        mom_true_all,
        mask_valid,
        train_ratio,
        batch_size,
        indices=torch.as_tensor(global_indices, dtype=torch.long),
        ham_true_log=ham_true_log_all,
        mom_true_log=mom_true_log_all,
        group_ids=box_to_h5,
        include_data=False,
        val_batch_size=val_batch_size,
        num_workers=dataloader_num_workers,
        pin_memory=dataloader_pin_memory,
        persistent_workers=dataloader_persistent_workers,
        distributed=use_ddp,
        rank=rank,
        world_size=world_size,
        neighbor_map=neighbor_map,
        spatial_batching=bool(config.get("spatial_batching", False)),
        spatial_batch_seed=int(config.get("spatial_batch_seed", base_seed)),
    )

    early_stop_patience = int(config.get("early_stop_patience", 0))
    early_stop_min_delta = float(config.get("early_stop_min_delta", 0.0))
    epochs_no_improve = 0

    val_data_tensor = None
    val_indices = None
    if hasattr(val_loader, "dataset"):
        ds = val_loader.dataset
        if hasattr(ds, "indices"):
            val_indices = ds.indices
        elif hasattr(ds, "tensors") and len(ds.tensors) > 0:
            base_tensor = ds.tensors[0]
            val_data_tensor = base_tensor.cpu()
    if val_indices is not None:
        val_data_tensor = data_all[val_indices].cpu()

    positions_val = None
    if positions_all is not None:
        if val_indices is not None:
            idx_np = np.asarray(list(val_indices), dtype=int)
            if positions_all.shape[0] == dataX.shape[0]:
                positions_val = positions_all[idx_np]
            else:
                print(
                    f"[WARN] positions_all rows {positions_all.shape[0]} do not match dataX boxes {dataX.shape[0]}; "
                    f"skip positions_val."
                )
        else:
            positions_val = positions_all

    neighbor_map_val = None
    if positions_val is not None:
        neighbor_map_val = build_neighbor_index_map(positions_val)

    init_data = []
    if config["loss"] == "Ham_mom" and bool(config.get("build_legacy_loss_init_data", False)):
        print(f"[INFO] Preparing legacy initialization data for loss function...")
        for batch in train_loader:
            idx_batch = batch[0] if isinstance(batch, (list, tuple)) else batch
            y_batch = data_all[idx_batch]
            init_data.append(y_batch.detach().to(dtype=torch.double, device="cpu"))
        print(f"[INFO] Prepared {len(init_data)} legacy initialization batches")
    elif config["loss"] == "Ham_mom":
        print("[INFO] Skipping legacy init_data sweep; cached constraints initialise loss scales lazily.")

    if config["loss"] == "Ham_mom":
        loss_cls = Hamiltonian_and_momentum_loss_test if ham_mom_version == "test" else Hamiltonian_and_momentum_loss
        if ham_mom_version == "test":
            my_loss = loss_cls(
                oneoverdx,
                precision=torch.float64,
                init_data=init_data,
                mode=loss_mode,
                mu=mu,
                alpha=alpha,
                tail_fraction=tail_fraction,
                tail_weight=tail_weight,
                data_weight=data_weight,
                rel_weight=rel_weight,
                abs_weight=abs_weight,
                alpha_improve=alpha_improve,
                mom_alpha_improve=mom_alpha_improve,
                variable_set=variable_set,
                scalar_mass=scalar_mass,
                G_Newton=G_Newton,
            )
        else:
            my_loss = loss_cls(
                oneoverdx,
                precision=torch.float64,
                constraint_compute_device=constraint_compute_device,
                constraint_return_device=device,
                init_data=init_data,
                mode=loss_mode,
                mu=mu,
                alpha=alpha,
                tail_fraction=tail_fraction,
                tail_weight=tail_weight,
                data_weight=data_weight,
                rel_weight=rel_weight,
                abs_weight=abs_weight,
                constraint_objective=constraint_objective,
                constraint_smoothmax_tau=constraint_smoothmax_tau,
                constraint_ratio_eps=constraint_ratio_eps,
                alpha_improve=alpha_improve,
                mom_alpha_improve=mom_alpha_improve,
                mom_improve_weight=mom_improve_weight,
                use_grad_norm=config.get("use_grad_norm", False),
                grad_norm_update_every=int(config.get("grad_norm_update_every", 1)),
                variable_set=variable_set,
                scalar_mass=scalar_mass,
                G_Newton=G_Newton,
                train_channel_indices=config.get("train_variable_channel_indices", None),
                data_charbonnier_eps=config.get("data_charbonnier_eps", 1e-8),
                constraint_charbonnier_eps=config.get("constraint_charbonnier_eps", 1e-8),
                ham_rel_floor_quantile=config.get("ham_rel_floor_quantile", 0.05),
                mom_rel_floor_quantile=config.get("mom_rel_floor_quantile", 0.05),
                ham_rel_ref=config.get("ham_rel_ref", 1e-4),
                mom_rel_ref=config.get("mom_rel_ref", 1e-6),
                ham_rel_power=config.get("ham_rel_power", 2.0),
                mom_rel_power=config.get("mom_rel_power", 2.0),
                abs_scale_quantile=config.get("abs_scale_quantile", 0.75),
                mom_abs_weight=config.get("mom_abs_weight", mom_improve_weight),
                use_consistent_masked_data_loss=config.get("use_consistent_masked_data_loss", True),
                use_masked_abs_scale_init=config.get("use_masked_abs_scale_init", True),
                use_masked_rel_floor_init=config.get("use_masked_rel_floor_init", True),
                use_eager_abs_scale_init=config.get("use_eager_abs_scale_init", False),
                rel_weight_cap_mode=config.get("rel_weight_cap_mode", "none"),
                rel_weight_cap_h=config.get("rel_weight_cap_h", None),
                rel_weight_cap_m=config.get("rel_weight_cap_m", None),
                rel_weight_cap_quantile=config.get("rel_weight_cap_quantile", 0.99),
            )
        if (
                getattr(my_loss, "constraint_objective", "legacy") == "legacy"
                and abs_weight > 0.0
                and config.get("use_eager_abs_scale_init", False)
        ):
            my_loss.initialize_abs_scales_from_cached_constraints(ham_true_all, mom_true_all)
        my_loss.log_grad_bins = bool(config.get("log_grad_bins", False))
        if my_loss.log_grad_bins:
            grad_bins_root = os.path.join(folder_name, "constraint_box_vis", "grad_bins")
            my_loss.grad_bins_plot_dir = grad_bins_root
            my_loss.grad_bins_every = max(1, int(config.get("grad_bins_every", 100)))

    elif config["loss"] == "Ham":
        my_loss = Hamiltonian_loss(oneoverdx)
    elif config["loss"] == "Ham_mom_boundary_simple":
        my_loss = Hamiltonian_and_momentum_loss_boundary_condition(oneoverdx)
    elif config["loss"] == "L1":
        my_loss = torch.nn.L1Loss()
        if downsample != factor:
            raise ValueError("L1 loss not implemented for downsample == factor")

    base_data_weight = getattr(my_loss, "data_weight", 0.0)
    base_rel_weight = getattr(my_loss, "rel_weight", 1.0)
    base_abs_weight = getattr(my_loss, "abs_weight", 0.0)

    adamw_foreach = bool(config.get("adamw_foreach", False))
    adamw_fused = bool(config.get("adamw_fused", False))
    if adamw_fused and torch.device(device).type != "cuda":
        if is_main:
            print("[WARN] adamw_fused=True requires CUDA; falling back to non-fused AdamW.")
        adamw_fused = False
    if adamw_fused:
        adamw_foreach = False
    adamw_weight_decay = float(config.get("adamw_weight_decay", 1e-2))
    adamw_eps = float(config.get("adamw_eps", 1e-8))
    adamw_betas = config.get("adamw_betas", (0.9, 0.999))
    if isinstance(adamw_betas, list):
        adamw_betas = tuple(float(x) for x in adamw_betas)

    optimizerADAM = torch.optim.AdamW(
        net.parameters(),
        lr=lr_adam,
        betas=adamw_betas,
        eps=adamw_eps,
        weight_decay=adamw_weight_decay,
        foreach=adamw_foreach,
        fused=adamw_fused,
    )
    print(
        "[INFO] AdamW settings: "
        f"lr={lr_adam}, betas={adamw_betas}, eps={adamw_eps}, weight_decay={adamw_weight_decay}, "
        f"foreach={adamw_foreach}, fused={adamw_fused}"
    )

    if lr_scheduler_type == "fixed":
        scheduler = None
        print(f"[INFO] Using fixed learning rate: {lr_adam}")
    else:
        scheduler = get_scheduler(
            optimizerADAM,
            scheduler_type=lr_scheduler_type,
            total_steps=n_steps * len(train_loader),
            steps_per_epoch=len(train_loader),
            epochs=n_steps,
            warmup_steps=warmup_steps,
            max_lr=max_lr,
            base_lr=base_lr,
            div_factor=25.0,
            final_div_factor=1e4,
            T_0=T_0,
            T_mult=T_mult,
            cycle_decay=cycle_decay,
            eta_min=eta_min,
            decay_ratio=decay_ratio,
            cosine_decay_steps=cosine_decay_steps,
        )
    scheduler_step_per_batch = (scheduler is not None and lr_scheduler_type == "onecycle")

    if checkpoint_data is not None and isinstance(checkpoint_data, dict):
        optimizer_state = checkpoint_data.get("optimizer", None)
        if optimizer_state is not None:
            try:
                optimizerADAM.load_state_dict(optimizer_state)
                print("[CKPT] Optimizer state restored successfully.")
            except Exception as e:
                print(f"[WARN] Failed to restore optimizer state: {e}")
        else:
            print("[CKPT] No optimizer state found in checkpoint.")

        scheduler_state = checkpoint_data.get("scheduler", None)
        if scheduler is not None and scheduler_state is not None:
            try:
                scheduler.load_state_dict(scheduler_state)
                print("[CKPT] Scheduler state restored successfully.")
            except Exception as e:
                print(f"[WARN] Failed to restore scheduler state: {e}")
        elif scheduler is not None:
            print("[CKPT] No scheduler state found in checkpoint; scheduler starts fresh.")

    net.train()
    net.to(device=device, dtype=model_dtype)

    losses_train = []
    losses_val = []
    losses_val_interp = []
    steps_val = []
    losses_Lgr_train = []
    losses_Lgr_val = []
    stats_train = [] if is_main else None
    stats_val = [] if is_main else None
    best_val_loss = float('inf') if best_val_loss_from_ckpt is None else float(best_val_loss_from_ckpt)
    best_checkpoint_metric = str(config.get("best_checkpoint_metric", "constraint_ema")).strip().lower()
    best_checkpoint_ema_beta = float(config.get("best_checkpoint_ema_beta", 0.98))
    best_checkpoint_min_delta = float(config.get("best_checkpoint_min_delta", 0.0))
    save_dual_best_checkpoints = bool(config.get("save_dual_best_checkpoints", False))
    best_valloss_checkpoint_min_delta = float(config.get("best_valloss_checkpoint_min_delta", 0.0))
    # V2-style selector tracked independently from early-stopping state so the
    # V3 constraint selector and raw validation-loss selector can be compared
    # on the exact same optimization trajectory.
    best_valloss_checkpoint_loss = (
        float(best_val_loss_from_ckpt) if best_val_loss_from_ckpt is not None else float("inf")
    )
    if not (0.0 <= best_checkpoint_ema_beta < 1.0):
        raise ValueError(
            f"best_checkpoint_ema_beta must be in [0,1), got {best_checkpoint_ema_beta}"
        )
    best_checkpoint_score = float("inf")
    constraint_score_ema = None
    if checkpoint_data is not None:
        print(f"[CKPT] Resuming from global step {resume_step} with best_val_loss={best_val_loss}")

    input_tensor = torch.randn(
        1,
        dataX.shape[1],
        dataX.shape[2] // downsample,
        dataX.shape[3] // downsample,
        dataX.shape[4] // downsample,
        ).to(device, dtype=torch.double)
    print(f"[INFO] input_tensor shape: {input_tensor.shape}")

    first_train_batch = next(iter(train_loader))[0]
    if torch.is_tensor(first_train_batch) and first_train_batch.dim() == 1:
        first_train_batch = data_all[first_train_batch]
    print(f"[INFO] First train batch shape: {first_train_batch.shape}")

    if is_main and enable_interpolation_visualization:
        with torch.no_grad():
            net.eval()
            y_batch_preview = first_train_batch.to(device, dtype=torch.double)
            X_batch_preview = y_batch_preview[:, :, ::downsample, ::downsample, ::downsample].clone()
            y_pred_preview, y_interp_preview = net(X_batch_preview)
            print(f"[INFO] Upsampled tensor (interp) shape: {tuple(y_interp_preview.shape)}")
            print(f"[INFO] Model output (pred) shape: {tuple(y_pred_preview.shape)}")

            print(f"[VISUALIZATION] Generating initial interpolation visualization")
            visualize_3d_interpolation(X_batch_preview, y_interp_preview, folder_name, step=-1, channel_idx=0)
            visualize_interpolation_comparison(X_batch_preview, y_interp_preview, folder_name, step=-1)

            plt.imshow(y_interp_preview[0, 0, y_interp_preview.shape[2] // 2, :, :].detach().cpu(), cmap="viridis")
            plt.colorbar()
            plt.title("2D Array Plot chi (z=0 slice) - upsampled")
            plt.savefig(f"{folder_name}/upsampled_preview.png")
            plt.close()

            shape_info = {
                'input_shape': tuple(X_batch_preview.shape),
                'interp_shape': tuple(y_interp_preview.shape),
                'pred_shape': tuple(y_pred_preview.shape),
                'factor': factor,
                'downsample': downsample,
                'num_channels': num_channels,
                'variable_set': variable_set,
            }
            import json
            with open(f"{folder_name}/shape_info.json", 'w') as f:
                json.dump(shape_info, f, indent=2)

            print(f"[INFO] Shape information saved to {folder_name}/shape_info.json")
            print(f"[INFO] Expected: input 16x16x16 -> output {22}x{22}x{22} with factor={factor}")

            net.train()

    if is_main and bool(config.get("enable_initial_prediction_diagnostics", False)) and hasattr(train_loader, 'dataset'):
        with torch.no_grad():
            net.eval()
            min_ham = float('inf')
            min_mom = float('inf')
            for batch in train_loader:
                idx_batch = None
                if isinstance(batch, (list, tuple)):
                    first = batch[0]
                    if torch.is_tensor(first) and first.dim() == 1:
                        idx_batch = first
                    elif len(batch) >= 5:
                        idx_batch = batch[4]
                elif torch.is_tensor(batch) and batch.dim() == 1:
                    idx_batch = batch

                if idx_batch is None:
                    raise ValueError(
                        "Initial constraint stats require index batches so 22^3 halo patches "
                        "can be built from neighbors."
                    )
                if neighbor_map is None:
                    raise ValueError(
                        "Initial constraint stats require neighbor_map when using index batches."
                    )
                idx_list = [int(i) for i in idx_batch]
                ext_indices, idx_to_pos = _expand_indices(idx_list, neighbor_map)
                y_ext = data_all[ext_indices].to(device, dtype=torch.double)
                X_ext = y_ext[:, :, ::downsample, ::downsample, ::downsample]
                y_pred_ext, _ = net(X_ext)
                center_pos = [idx_to_pos[i] for i in idx_list]
                y_pred_center = y_pred_ext[center_pos]

                # Every predicted box in ext_indices may serve as a halo source.
                # This includes boxes that are also members of idx_list.  The old
                # diagnostic path excluded those center boxes from neighbor_faces;
                # with a large batch (e.g. all 128 boxes) this could leave
                # neighbor_faces empty even though valid neighbours existed.
                neighbor_faces: dict[int, dict[str, torch.Tensor]] = {}
                for idx in ext_indices:
                    pos = idx_to_pos[idx]
                    neighbor_faces[int(idx)] = _extract_neighbor_faces(
                        y_pred_ext[pos], inner_size=y_pred_center.shape[2]
                    )
                halo_patches = _build_halo_patches(
                    y_pred_center,
                    idx_list,
                    neighbor_faces,
                    neighbor_map,
                    inner_size=y_pred_center.shape[2],
                )
                ham_pred, mom_pred = compute_constraints_physical_region(
                    halo_patches,
                    oneoverdx=oneoverdx,
                    precision=torch.float64,
                    variable_set=variable_set,
                    scalar_mass=scalar_mass,
                    G_Newton=G_Newton,
                )

                ham_min = torch.abs(ham_pred).min()
                mom_min = torch.linalg.norm(mom_pred, dim=-1).min()
                min_ham = min(min_ham, ham_min.item())
                min_mom = min(min_mom, mom_min.item())
            if writer is not None:
                writer.add_scalar("physics/Ham_min_initial", min_ham, 0)
                writer.add_scalar("physics/Mom_min_initial", min_mom, 0)

    if is_main:
        # Reuse the already computed reference-constraint cache for initial
        # diagnostics instead of running the full GR constraint pipeline again.
        with torch.no_grad():
            ham_abs = ham_true_all.abs().double()
            mom_norm = torch.linalg.norm(mom_true_all, dim=-1).double()
            if mask_valid is not None and mask_valid.shape[0] == ham_abs.shape[0]:
                m = mask_valid.to(dtype=torch.bool)
                ham_vals = ham_abs.reshape(-1)[m.reshape(-1)]
                mom_vals = mom_norm.reshape(-1)[m.reshape(-1)]
            else:
                ham_vals = ham_abs.reshape(-1)
                mom_vals = mom_norm.reshape(-1)
            if writer is not None and ham_vals.numel() > 0:
                ham_l2 = torch.sqrt(torch.mean(ham_vals ** 2) + 1e-30).item()
                mom_l2 = torch.sqrt(torch.mean(mom_vals ** 2) + 1e-30).item()
                writer.add_scalar("Loss/ham_l2_initial", ham_l2, -1)
                writer.add_scalar("Loss/mom_l2_initial", mom_l2, -1)
                max_hist = int(config.get("max_log_points_total", 4096))
                ham_log = torch.log10(ham_vals + 1e-30)
                mom_log = torch.log10(mom_vals + 1e-30)
                if max_hist > 0 and ham_log.numel() > max_hist:
                    ham_log = ham_log[torch.linspace(0, ham_log.numel()-1, max_hist).long()]
                if max_hist > 0 and mom_log.numel() > max_hist:
                    mom_log = mom_log[torch.linspace(0, mom_log.numel()-1, max_hist).long()]
                writer.add_histogram("distribution/Ham_hist_train_full", ham_log, -1)
                writer.add_histogram("distribution/Mom_hist_train_full", mom_log, -1)
                print(f"[INFO] Cached initial Ham RMS: {ham_l2:.2e}, Mom RMS: {mom_l2:.2e}")

    if param_logger is not None and writer is not None:
        print("[INFO] Recording initial parameter distribution...")
        param_logger.log_parameter_distribution(net, resume_step, writer)

    if use_ddp:
        ddp_barrier()

    if resume_step >= n_steps:
        raise RuntimeError(
            f"resume_step={resume_step} is not smaller than n_steps={n_steps}. "
            "Increase n_steps or use an earlier checkpoint."
        )

    # Optional GPU-resident reference tensors.  The DataLoader still carries
    # lightweight indices so sampling/splitting behavior is unchanged, while
    # field/cache fetches avoid repeated host-to-device transfers.
    data_all_runtime = data_all
    ham_true_runtime = None
    mom_true_runtime = None
    mask_valid_runtime = None
    cache_index_lookup_runtime = None
    if bool(config.get("resident_training_tensors_on_gpu", True)) and torch.device(device).type == "cuda":
        if isinstance(data_all, torch.Tensor):
            try:
                data_all_runtime = data_all.to(device=device, dtype=torch.double, non_blocking=True)
                ham_true_runtime = ham_true_all.to(device=device, dtype=torch.double, non_blocking=True)
                mom_true_runtime = mom_true_all.to(device=device, dtype=torch.double, non_blocking=True)
                mask_valid_runtime = mask_valid.to(device=device, dtype=torch.bool, non_blocking=True)

                global_idx_t = torch.as_tensor(global_indices, dtype=torch.long)
                max_global_idx = int(global_idx_t.max().item()) if global_idx_t.numel() else -1
                lookup = torch.full((max_global_idx + 1,), -1, dtype=torch.long, device=device)
                if global_idx_t.numel():
                    lookup[global_idx_t.to(device)] = torch.arange(
                        global_idx_t.numel(), device=device, dtype=torch.long
                    )
                cache_index_lookup_runtime = lookup
                if is_main:
                    gib = (
                                  data_all_runtime.numel() * data_all_runtime.element_size()
                                  + ham_true_runtime.numel() * ham_true_runtime.element_size()
                                  + mom_true_runtime.numel() * mom_true_runtime.element_size()
                                  + mask_valid_runtime.numel() * mask_valid_runtime.element_size()
                          ) / (1024 ** 3)
                    print(f"[INFO] GPU-resident reference data/cache enabled (~{gib:.3f} GiB per rank).")
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                print(f"[WARN][rank {rank}] GPU-resident cache OOM; falling back to CPU-backed tensors.")
                data_all_runtime = data_all
                ham_true_runtime = mom_true_runtime = mask_valid_runtime = None
                cache_index_lookup_runtime = None
                torch.cuda.empty_cache()
        elif is_main:
            print("[INFO] resident_training_tensors_on_gpu requested, but data_all is Dataset-backed; keeping dataset fetch path.")

    # Training-stage profiler writes into the run directory. It uses CUDA events
    # and synchronises only at the end of profiled batches.
    config["__training_timing_csv"] = os.path.join(folder_name, "training_stage_timing.csv")

    pbar = trange(resume_step, n_steps, disable=not is_main, initial=resume_step, total=n_steps)
    num_train_total = len(train_loader.dataset) if hasattr(train_loader, 'dataset') else 0

    # A full validation sweep can be expensive.  validation_every=1 preserves
    # the legacy behaviour; larger values validate only periodically.  We
    # still validate at the first resumed step and at the final step so that
    # a fresh run and a resumed run both produce an immediate/final reference.
    validation_every = max(1, int(config.get("validation_every", 1)))
    print(f"[INFO] Validation cadence: every {validation_every} outer step(s)")

    print(f"[INFO] Training strategy:")
    print(f"  - First 30 steps: use full training data ({num_train_total} samples)")
    if sample_ratio < 1.0:
        sample_size = int(num_train_total * sample_ratio)
        print(f"  - After 30 steps: use sampled data ({sample_ratio*100:.1f}%, {sample_size} samples)")
    else:
        print(f"  - After 30 steps: continue using full training data")

    visualization_steps = [0, 10, 50, 100, 200, 500]
    curriculum_worst_ratio = None
    data_term_disabled = False
    auto_disable_data_term = bool(config.get("auto_disable_data_term", False))
    if is_main:
        print(
            f"[INFO] data fidelity anchor: base_weight={float(base_data_weight):.6g}, "
            f"auto_disable={auto_disable_data_term}"
        )
        print(
            "[INFO] constraint objective: "
            f"{getattr(my_loss, 'constraint_objective', 'legacy')} "
            f"(smoothmax_tau={getattr(my_loss, 'constraint_smoothmax_tau', float('nan')):.6g})"
        )

    for i in pbar:
        _set_loader_epoch(train_loader, i)
        if i < 0:
            train_loader_step = train_loader
            current_strategy = "full dataset"
        else:
            if sample_ratio < 1.0 and num_train_total > 0:
                sample_size = int(num_train_total * sample_ratio)
                gen = torch.Generator()
                gen.manual_seed(base_seed + i)
                indices = torch.randint(0, num_train_total, (sample_size,), generator=gen)
                sampled_subset = torch.utils.data.Subset(train_loader.dataset, indices.tolist())
                sampler_step = None
                if use_ddp and world_size > 1:
                    sampler_step = torch.utils.data.distributed.DistributedSampler(
                        sampled_subset,
                        num_replicas=world_size,
                        rank=rank,
                        shuffle=True,
                    )
                train_loader_step = torch.utils.data.DataLoader(
                    dataset=sampled_subset,
                    batch_size=batch_size,
                    shuffle=(sampler_step is None),
                    sampler=sampler_step,
                    pin_memory=True,
                    num_workers=0,
                )
                current_strategy = f"sampled data ({sample_ratio*100:.1f}%)"
            else:
                train_loader_step = train_loader
                current_strategy = "full dataset"

        _set_loader_epoch(train_loader_step, i)

        pbar.set_description(f"Step {i} ({current_strategy})")

        if mem_csv_logger is not None:
            mem_csv_logger.reset_peak()

        if i == resume_step:
            _check_named_tensors_finite(net.named_parameters(), prefix="[PRE-TRAIN:param]")

        avg_loss_train = train_loop(
            net=net,
            train_loader=train_loader_step,
            optimizer=optimizerADAM,
            my_loss=my_loss,
            device=device,
            writer=writer,
            wandb=wandb if is_main else None,
            counter=i,
            config=config,
            stats_train=stats_train,
            param_logger=param_logger,
            oneoverdx=oneoverdx,
            data_all=data_all_runtime,
            neighbor_map=neighbor_map,
            ham_true_all_runtime=ham_true_runtime,
            mom_true_all_runtime=mom_true_runtime,
            mask_valid_all_runtime=mask_valid_runtime,
            cache_index_lookup=cache_index_lookup_runtime,
            distributed=use_ddp,
            rank=rank,
            world_size=world_size,
            scheduler=scheduler,
            scheduler_step_per_batch=scheduler_step_per_batch,
            max_grad_norm=max_grad_norm,
            mem_logger=mem_csv_logger,
        )

        if mem_csv_logger is not None:
            mem_csv_logger.log(i, "after_train_loop")

        should_validate = (
                i == resume_step
                or (i % validation_every) == 0
                or i == (n_steps - 1)
        )

        avg_loss_val = None
        avg_loss_val_interp = None
        worst_ratio_test = None

        if should_validate:
            if mem_csv_logger is not None:
                mem_csv_logger.reset_peak()

            avg_loss_val, avg_loss_val_interp, worst_ratio_test = val_loop(
                net=net,
                val_loader=val_loader,
                my_loss=my_loss,
                device=device,
                writer=writer,
                wandb=wandb if is_main else None,
                counter=i,
                config=config,
                stats_val=stats_val,
                param_logger=param_logger,
                oneoverdx=oneoverdx,
                data_all=data_all_runtime,
                neighbor_map=neighbor_map,
                ham_true_all_runtime=ham_true_runtime,
                mom_true_all_runtime=mom_true_runtime,
                mask_valid_all_runtime=mask_valid_runtime,
                cache_index_lookup=cache_index_lookup_runtime,
                distributed=use_ddp,
                rank=rank,
                world_size=world_size,
                mem_logger=mem_csv_logger,
            )

            if mem_csv_logger is not None:
                mem_csv_logger.log(i, "after_val_loop")

            # Keep the plotting/history arrays aligned by recording the train
            # loss at the same cadence as validation.
            losses_train.append(float(avg_loss_train))
            losses_val.append(float(avg_loss_val))
            losses_val_interp.append(float(avg_loss_val_interp))
            steps_val.append(int(i))
            curriculum_worst_ratio = worst_ratio_test

            if (
                    config.get("enable_loss_curriculum", False)
                    and loss_mode == "improvement"
                    and getattr(my_loss, "constraint_objective", "legacy") == "legacy"
                    and curriculum_worst_ratio is not None
                    and not getattr(my_loss, "use_uncertainty_weighting", False)
            ):

                high = 2.0
                low = 0.0
                if curriculum_worst_ratio <= low:
                    progress = 1.0
                elif curriculum_worst_ratio >= high:
                    progress = 0.0
                else:
                    progress = (high - curriculum_worst_ratio) / (high - low)

                if not data_term_disabled:
                    min_data_frac = 0.1
                    my_loss.data_weight = float(base_data_weight) * (1.0 - (1.0 - min_data_frac) * progress)
                else:
                    my_loss.data_weight = 0.0

                rel_boost = 2.0
                my_loss.rel_weight = float(base_rel_weight) * (1.0 + rel_boost * progress)
                my_loss.abs_weight = float(base_abs_weight) * (1.0 + 0.1*rel_boost * progress)

        # Legacy behaviour could permanently switch off the data-fidelity
        # anchor when the *constraint-distribution* median shifts happened to
        # be small.  That quantity does not measure field-space proximity, so
        # the behaviour is disabled by default.  It remains opt-in only for
        # reproducing old experiments.
        if auto_disable_data_term and not data_term_disabled:
            ham_shift = getattr(my_loss, "last_ham_median_shift", None)
            mom_shift = getattr(my_loss, "last_mom_median_shift", None)
            if ham_shift is not None and mom_shift is not None:
                shift_tol = float(config.get("data_term_disable_shift_tol", 1e-1))
                if abs(ham_shift) <= shift_tol and abs(mom_shift) <= shift_tol:
                    my_loss.data_weight = 0.0
                    data_term_disabled = True
                    if is_main:
                        print(
                            "[WARN] Legacy auto-disable set data_weight=0 because "
                            f"|Ham shift|,|Mom shift| <= {shift_tol:g}."
                        )
        if enable_interpolation_visualization and i in visualization_steps:
            if mem_csv_logger is not None:
                mem_csv_logger.reset_peak()
            if use_ddp:
                ddp_barrier()
            if is_main:
                print(f"[VISUALIZATION] Generating interpolation visualization at step {i}")
                with torch.no_grad():
                    net.eval()
                    sample_batch = next(iter(val_loader))[0]
                    if torch.is_tensor(sample_batch) and sample_batch.dim() == 1:
                        sample_batch = data_all[sample_batch]
                    sample_batch = sample_batch.to(device, dtype=torch.double)
                    sample_batch_phys = _center_crop_5d(sample_batch, 16)
                    X_sample = sample_batch_phys[:, :, ::downsample, ::downsample, ::downsample].clone()

                    y_pred_sample, y_interp_sample = net(X_sample)
                    visualize_3d_interpolation(X_sample, y_interp_sample, folder_name, i, channel_idx=0)
                    visualize_interpolation_comparison(X_sample, y_interp_sample, folder_name, i)

                    if writer is not None:
                        input_slice = X_sample[0, 0, X_sample.shape[2]//2, :, :].detach().cpu()
                        output_slice = y_interp_sample[0, 0, y_interp_sample.shape[2]//2, :, :].detach().cpu()

                        writer.add_image(f'interpolation/input_slice_step_{i}', input_slice.unsqueeze(0), i)
                        writer.add_image(f'interpolation/output_slice_step_{i}', output_slice.unsqueeze(0), i)
                        writer.add_text(f'interpolation/shapes_step_{i}',
                                        f'Input: {tuple(X_sample.shape)}, Output: {tuple(y_interp_sample.shape)}', i)

                    net.train()
            if use_ddp:
                ddp_barrier()
            if mem_csv_logger is not None:
                mem_csv_logger.log(i, "interp_visualization")

        if enable_constraint_loss_visualization:
            every = max(int(constraint_loss_vis_every), 0)
            should_vis = (every > 0) and ((i % every) == 0)
        else:
            should_vis = False

        if should_vis:
            if mem_csv_logger is not None:
                mem_csv_logger.reset_peak()
            if use_ddp:
                ddp_barrier()
            if not is_main:
                if use_ddp:
                    ddp_barrier()
                continue
            box_vis_root = os.path.join(folder_name, "constraint_box_vis")
            boxes_dir = os.path.join(box_vis_root, "boxes")
            dist_dir = os.path.join(box_vis_root, "distribution")
            slices_dir = os.path.join(box_vis_root, "slices")
            overlap_dir = os.path.join(box_vis_root, "overlap_monitor")

            vis_indices = list(val_indices) if val_indices is not None else None
            vis_data = data_all_full if data_all_full is not None else val_data_tensor
            vis_neighbor_map = neighbor_map_full or neighbor_map
            visualize_constraints_and_gradients_for_boxes(
                net=net,
                data=vis_data,
                oneoverdx=oneoverdx,
                downsample=downsample,
                output_dir=boxes_dir,
                num_boxes=constraint_loss_vis_num_boxes,
                prefix=f"step_{i}",
                loss_fn=my_loss if constraint_loss_vis_use_loss_grad else None,
                box_indices=vis_indices,
                neighbor_map=vis_neighbor_map,
                hdf5_paths=h5_paths,
                level_name=hdf5_level,
                train_channel_indices=config.get("train_variable_channel_indices", None),
                use_traceless_projection=bool(config.get("use_traceless_projection", False)),
            )

            try:
                h5_single = None
                if h5_paths is not None:
                    if isinstance(h5_paths, (list, tuple)) and len(h5_paths) > 0:
                        h5_single = h5_paths[0]
                    elif isinstance(h5_paths, str):
                        h5_single = h5_paths
                if h5_single is not None:
                    if mem_csv_logger is not None:
                        mem_csv_logger.reset_peak()
                    step_dir = os.path.join(overlap_dir, f"step_{i:010d}")
                    os.makedirs(step_dir, exist_ok=True)
                    visualize_overlap_inference_from_hdf5(
                        net=net,
                        h5_path=h5_single,
                        oneoverdx=oneoverdx,
                        output_dir=step_dir,
                        device=device,
                        level_name=hdf5_level,
                        patch=64,
                        stride_baseline=64,
                        inference_mode="auto",
                        prefix=f"step_{i}",
                        x_range=data_x_range,
                        y_range=data_y_range,
                        z_range=data_z_range,
                        batch_size=1,
                        progress_every=200,
                        train_channel_indices=config.get("train_variable_channel_indices", None),
                        use_traceless_projection=bool(config.get("use_traceless_projection", False)),
                    )
                    if mem_csv_logger is not None:
                        mem_csv_logger.log(i, "overlap_monitor")
            except Exception as e:
                print(f"[overlap_monitor] step {i} failed: {e}")

            if plane_data_tensor is not None and plane_positions is not None:
                if mem_csv_logger is not None:
                    mem_csv_logger.reset_peak()
                visualize_constraints_and_gradients_full_volume(
                    net=net,
                    data=plane_data_tensor,
                    oneoverdx=oneoverdx,
                    downsample=downsample,
                    positions=plane_positions,
                    output_dir=slices_dir,
                    device=device,
                    prefix=f"plane_step_{i}",
                    loss_fn=my_loss if constraint_loss_vis_use_loss_grad else None,
                    batch_size=constraint_loss_vis_batch_size,
                    neighbor_map=neighbor_map_val or neighbor_map,
                    hdf5_paths=h5_paths,
                    level_name=hdf5_level,
                    x_range=data_x_range,
                    y_range=data_y_range,
                    z_range=data_z_range,
                    overlap_tile_smooth=True,
                    overlap_tile_smooth_width=2,
                    train_channel_indices=config.get("train_variable_channel_indices", None),
                    use_traceless_projection=bool(config.get("use_traceless_projection", False)),
                )
                if mem_csv_logger is not None:
                    mem_csv_logger.log(i, "full_volume_vis")
            if use_ddp:
                ddp_barrier()

            if mem_csv_logger is not None:
                mem_csv_logger.log(i, "constraint_loss_visualization")

        # No scheduler step is needed after the final optimizer update.  In
        # particular, for T_0 == n_steps this prevents the saved final cosine
        # scheduler state from jumping to the start of a new warm-restart cycle
        # after training has already finished.
        if scheduler is not None and not scheduler_step_per_batch and i < (n_steps - 1):
            if lr_scheduler_type == "plateau":
                # ReduceLROnPlateau must only be updated when a fresh
                # validation metric exists.
                if should_validate and avg_loss_val is not None:
                    scheduler.step(avg_loss_val)
            else:
                # Epoch/outer-step schedulers are independent of validation
                # cadence and retain their original stepping frequency.
                scheduler.step()

        if is_main and i % write_out_freq == 0:
            state_dict = net.module.state_dict() if use_ddp else net.state_dict()
            ckpt = {
                'state_dict': state_dict,
                'optimizer': optimizerADAM.state_dict(),
                'scheduler': (scheduler.state_dict() if scheduler is not None else None),
                'step': i,
                'config': config,
                'time': time_stamp,
                'best_val_loss': best_val_loss,
                'best_checkpoint_score': best_checkpoint_score,
                'constraint_score_ema': constraint_score_ema,
                'epochs_no_improve': epochs_no_improve,
            }
            torch.save(
                ckpt,
                f"{folder_name}/model_epoch_counter_{i:010d}_data_time_{time_stamp}.pth",
            )

        # Best checkpoint selection is intentionally independent of the optimizer
        # state.  The new four-metric score uses the worst validation ratio among
        # Ham-L1, Ham-L2, Mom-L1 and Mom-L2, then smooths that score in time.
        # Historical two-RMS metric names remain supported for old experiments.
        if should_validate and avg_loss_val is not None:
            if is_main:
                # Early stopping still follows validation loss; checkpoint
                # selection below is a separate diagnostic criterion.
                if avg_loss_val < best_val_loss - early_stop_min_delta:
                    best_val_loss = float(avg_loss_val)
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                # Optional second selector: save the V2-style best validation
                # loss checkpoint without changing training or the V3
                # constraint-based model_best.pth selector.
                if (
                        save_dual_best_checkpoints
                        and avg_loss_val < best_valloss_checkpoint_loss - best_valloss_checkpoint_min_delta
                ):
                    best_valloss_checkpoint_loss = float(avg_loss_val)
                    state_dict_valloss = net.module.state_dict() if use_ddp else net.state_dict()
                    ckpt_best_valloss = {
                        'state_dict': state_dict_valloss,
                        'step': i,
                        'config': config,
                        'time': time_stamp,
                        'best_val_loss': best_valloss_checkpoint_loss,
                        'selector': 'raw_validation_loss',
                    }
                    torch.save(
                        ckpt_best_valloss,
                        f"{folder_name}/model_best_valloss.pth",
                    )

                checkpoint_score_raw = float(avg_loss_val)
                checkpoint_score = checkpoint_score_raw

                if (
                        best_checkpoint_metric in {
                    "constraint_ema",
                    "constraint_max_ratio_ema",
                    "ham_mom_ema",
                    "constraint_four_metric_ema",
                    "constraint_4metric_ema",
                }
                        and stats_val is not None
                        and len(stats_val) > 0
                ):
                    latest_val = stats_val[-1]
                    ham_l1_ratio = float(latest_val["ham_abs_mean"]) / max(best_ref_ham_l1, 1e-30)
                    ham_l2_ratio = float(latest_val["ham_l2_rms"]) / max(best_ref_ham_rms, 1e-30)
                    mom_l1_ratio = float(latest_val["mom_abs_mean"]) / max(best_ref_mom_l1, 1e-30)
                    mom_l2_ratio = float(latest_val["mom_l2_rms"]) / max(best_ref_mom_rms, 1e-30)

                    if best_checkpoint_metric in {"constraint_four_metric_ema", "constraint_4metric_ema"}:
                        checkpoint_score_raw = max(
                            ham_l1_ratio, ham_l2_ratio, mom_l1_ratio, mom_l2_ratio
                        )
                    else:
                        # Historical checkpoint metric: only Ham/Mom RMS ratios.
                        checkpoint_score_raw = max(ham_l2_ratio, mom_l2_ratio)

                    if constraint_score_ema is None:
                        constraint_score_ema = checkpoint_score_raw
                    else:
                        beta = best_checkpoint_ema_beta
                        constraint_score_ema = (
                                beta * float(constraint_score_ema)
                                + (1.0 - beta) * checkpoint_score_raw
                        )
                    checkpoint_score = float(constraint_score_ema)
                    # Always record all four ratios.  Keep the historical
                    # ham_ratio_to_ref/mom_ratio_to_ref columns as L2 aliases so
                    # existing plotting scripts continue to work.
                    latest_val["ham_l1_ratio_to_ref"] = ham_l1_ratio
                    latest_val["ham_l2_ratio_to_ref"] = ham_l2_ratio
                    latest_val["mom_l1_ratio_to_ref"] = mom_l1_ratio
                    latest_val["mom_l2_ratio_to_ref"] = mom_l2_ratio
                    latest_val["ham_ratio_to_ref"] = ham_l2_ratio
                    latest_val["mom_ratio_to_ref"] = mom_l2_ratio
                    latest_val["checkpoint_score_raw"] = checkpoint_score_raw
                    latest_val["checkpoint_score_ema"] = checkpoint_score
                else:
                    constraint_score_ema = checkpoint_score_raw
                    if stats_val is not None and len(stats_val) > 0:
                        stats_val[-1]["checkpoint_score_raw"] = checkpoint_score_raw
                        stats_val[-1]["checkpoint_score_ema"] = checkpoint_score

                if writer is not None:
                    writer.add_scalar("checkpoint/score_raw", checkpoint_score_raw, i)
                    writer.add_scalar("checkpoint/score_ema", checkpoint_score, i)

                if checkpoint_score < best_checkpoint_score - best_checkpoint_min_delta:
                    best_checkpoint_score = float(checkpoint_score)
                    state_dict = net.module.state_dict() if use_ddp else net.state_dict()
                    # Deliberately minimal: model_best.pth is an inference/model
                    # selection artifact, not a resume checkpoint.
                    ckpt_best = {
                        'state_dict': state_dict,
                        'step': i,
                        'config': config,
                        'time': time_stamp,
                        'best_val_loss': best_val_loss,
                        'best_checkpoint_score': best_checkpoint_score,
                        'best_checkpoint_metric': best_checkpoint_metric,
                        'constraint_score_ema': constraint_score_ema,
                        'best_ref_ham_l1': best_ref_ham_l1,
                        'best_ref_ham_rms': best_ref_ham_rms,
                        'best_ref_mom_l1': best_ref_mom_l1,
                        'best_ref_mom_rms': best_ref_mom_rms,
                    }
                    torch.save(ckpt_best, f"{folder_name}/model_best.pth")

                if early_stop_patience > 0 and epochs_no_improve >= early_stop_patience:
                    print(
                        f"[INFO] Early stopping at step {i}: no improvement in "
                        f"{early_stop_patience} validation checks."
                    )

            # Broadcast a stop flag so all ranks leave the loop together.
            should_stop = bool(
                is_main
                and early_stop_patience > 0
                and epochs_no_improve >= early_stop_patience
            )
            if use_ddp:
                stop_tensor = torch.tensor(1 if should_stop else 0, device=device, dtype=torch.int32)
                dist.broadcast(stop_tensor, src=0)
                should_stop = bool(stop_tensor.item())
            if should_stop:
                break

        # Append only the newest row. Rewriting the complete history every
        # outer step is O(N^2) file I/O over a long training run.
        if is_main and stats_train is not None and len(stats_train) > 0:
            _append_latest_stats_row(stats_train, f'{folder_name}/ham_mom_stats_train.csv')
        if is_main and should_validate and stats_val is not None and len(stats_val) > 0:
            _append_latest_stats_row(stats_val, f'{folder_name}/ham_mom_stats_val.csv')

        if (
                is_main
                and live_plot_enabled
                and live_plot_every > 0
                and i > 0
                and (i % live_plot_every == 0)
        ):
            try:
                update_live_constraint_plots(folder_name)
            except Exception as e:
                print(f"[WARN] Live plot update failed at step {i}: {e}")

    if plane_data_tensor is not None and plane_positions is not None:
        try:
            box_vis_root = os.path.join(folder_name, "constraint_box_vis")
            slices_dir = os.path.join(box_vis_root, "slices")
            visualize_constraints_and_gradients_full_volume(
                net=net,
                data=plane_data_tensor,
                oneoverdx=oneoverdx,
                downsample=downsample,
                positions=plane_positions,
                output_dir=slices_dir,
                device=device,
                prefix="dat_final",
                loss_fn=my_loss,
                batch_size=constraint_loss_vis_batch_size,
                overlap_tile_smooth=True,
                overlap_tile_smooth_width=2,
                train_channel_indices=config.get("train_variable_channel_indices", None),
                use_traceless_projection=bool(config.get("use_traceless_projection", False)),
            )
        except Exception as e:
            print(f"[WARN] Failed to run full-volume constraint visualization: {e}")

    if is_main and param_logger is not None:
        print("[INFO] Saving parameter distribution summary...")
        param_logger.save_summary()

    if is_main:
        if enable_interpolation_visualization:
            print("[INFO] Creating interpolation summary...")
            create_interpolation_summary(folder_name)
        plot_and_save_loss(steps_val, losses_train, losses_val, losses_val_interp, losses_Lgr_train, losses_Lgr_val, folder_name)
        save_loss_history(steps_val, losses_train, losses_val, losses_val_interp, losses_Lgr_train, losses_Lgr_val, folder_name)
        if live_plot_enabled:
            try:
                update_live_constraint_plots(folder_name)
            except Exception as e:
                print(f"[WARN] Final live plot update failed: {e}")

    if gpu_mem_logger is not None:
        gpu_mem_logger.stop()
    if writer is not None:
        writer.flush()
        writer.close()

    # Run the final HDF5 export only after every training rank has completed.
    # Rank 0 performs the actual inference; other ranks wait so multi-GPU runs
    # cannot tear down while the best-model diagnostic is still active.
    if use_ddp:
        ddp_barrier("before_final_best_inference")
    if is_main:
        _run_final_best_model_inference(
            config=config,
            folder_name=folder_name,
            config_path=args.config,
            h5_paths=h5_paths,
            hdf5_level=hdf5_level,
            device=device,
        )
    if use_ddp:
        ddp_barrier("after_final_best_inference")


if __name__ == "__main__":
    main()
