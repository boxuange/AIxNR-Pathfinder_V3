#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-file AIxNR / NumRelSR inference for one boson-star GRChombo HDF5 file.

Intended layout when running this script from the AIxNR repository root:

    ./best.pth
    ./factor_0.yaml                         # recommended; optional if checkpoint stores config
    ./hdf5/ScalarField_000000.3d.hdf5

Output:

    ./output_sr_diagnostics_single/ScalarField_000000.repaired.3d.hdf5
    ./output_sr_diagnostics_single/

Main features compared with the earlier batch infer script:
  1. Loads a direct checkpoint file: ./best.pth.
  2. Processes only one HDF5 file: ./hdf5/ScalarField_000000.3d.hdf5.
  3. Applies the same channel-selection and algebraic projections used in training:
       - selected-channel clamp
       - det(h)=1 projection
       - h^{ij} A_ij = 0 projection
  4. Applies the HDF5 effective keep mask before writing back.
  5. Writes to a copied output file by default, so the original input is preserved.
  6. Uses box-wise inference by default: each GRChombo physical box is forwarded
     independently, matching the 16^3 training/validation convention.
"""

from __future__ import annotations

import csv
import glob
import os
import shutil
import sys
from typing import Dict, Iterable, Optional, Sequence, Tuple

# ============================================================
# User configuration
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AIXNR_ROOT = SCRIPT_DIR

MODEL_PTH = "./best.pth"
# None means: first search the current working directory, then AIXNR_ROOT.
CONFIG_PATH = None

INPUT_HDF5 = "./hdf5/ScalarField_000000.3d.hdf5"
# None means write the repaired HDF5 into DIAGNOSTICS_DIR with a derived name:
#   output_sr_diagnostics_single/ScalarField_000000.repaired.3d.hdf5
# You may also set an explicit path if needed.
OUTPUT_HDF5 = None

LEVELS = [0]
DEVICE = "cuda:0"                  # falls back to CPU automatically if CUDA is unavailable
NUM_THREADS = None                 # leave the training process thread settings unchanged

# Ghost width used when writing back. None means read from HDF5 metadata.
GHOST_WIDTH = None

# Optional inclusive crop ranges. Use None for the full level.
X_RANGE = None
Y_RANGE = None
Z_RANGE = None

# Write the repaired result into OUTPUT_HDF5. The original INPUT_HDF5 is never modified
# unless OUTPUT_HDF5 is manually set equal to INPUT_HDF5.
WRITE_BACK = True

# IMPORTANT: this must remain False for a physically consistent repaired field.
# The effective HDF5 mask is an EVALUATION mask, not a field-write mask.
# Cells outside the reported constraint mask can still provide fourth-order
# finite-difference stencil support for valid cells. Restoring those support
# cells to the original field creates artificial pred/orig seams and can
# inflate Hamiltonian/Momentum residuals by orders of magnitude.
APPLY_HDF5_EFFECTIVE_MASK_TO_WRITE = False

# If True and OUTPUT_HDF5 already exists, delete it first and recreate it from INPUT_HDF5.
OVERWRITE_OUTPUT = True

# If strict loading fails, non-strict loading is usually dangerous for production repair.
# Keep False unless you deliberately changed model names.
ALLOW_NONSTRICT_LOAD = False

DIAGNOSTICS_DIR = "./output_sr_diagnostics_single"
HIST_NUM_BINS = 100

# Figure/data output style aligned with the uploaded compare script main.py:
# standalone ref/pred/log-ratio panels, distribution panels, and multi-format figures.
FIG_FORMATS = ["png"]
SHOW_PLOTS = False
SAVE_CONSTRAINT_ARRAYS_NPZ = True

# Inference mode for producing the repaired HDF5.
#   "exact_valloop_write" : debugging/production repair path for this stage.
#                         Reuse the native validation-loop batch/input/cache
#                         convention and directly write the captured center-box
#                         predictions to the repaired HDF5.
#   "boxwise"     : previous path. Each physical HDF5 box is inferred
#                   independently and stitched back into the full volume.
#   "full_volume" : legacy behavior. Feed the whole level volume to the network at once.
INFERENCE_MODE = "exact_valloop_write"

# Batch size used only by box-wise inference. Increase if GPU memory allows.
BOXWISE_BATCH_SIZE = 8

# Residual-block scale used during inference. None means reconstruct it
# automatically from the checkpoint step and the training configuration.
# main.py also passes the resolved best-checkpoint value explicitly during
# automatic post-training inference.
INFER_RES_SCALE = None
REQUIRE_RES_SCALE_MODULES = False

# Extra diagnostic:
#   full_volume diagnostic = constraint of stitched repaired volume;
#   boxwise_halo diagnostic = training-style per-box constraint with neighbor
#   face halos, closer to ham_mom_stats_train/val.csv.
ENABLE_TRAINING_STYLE_BOXWISE_DIAGNOSTIC = True
BOXWISE_DIAGNOSTIC_BATCH_SIZE = 32

# Exact native-val-loop-style write.
# This captures the same y_val_pred_center objects that the native validation
# path uses before constructing halo patches. It is intended to diagnose whether
# the low native val_loop CSV numbers can be converted into a global repaired
# HDF5 field.
EXACT_VALLOOP_FORCE_INPUT_HDF5 = True
EXACT_VALLOOP_BUILD_TRUE_CONSTRAINTS = True
EXACT_VALLOOP_REFERENCE_VAL_CSV = "./ham_mom_stats_val.csv"

# Extra diagnostic to quantify the box-interface artifact visible in Mom.
# The finite-difference stencil is radius 2, so width=2 directly marks
# points whose constraint stencil crosses an internal box boundary.  If you
# want a more conservative layer, change this to 3.
ENABLE_INTERFACE_INTERIOR_DIAGNOSTIC = True
INTERFACE_WIDTH = 2


# ============================================================
# Bootstrap repository imports
# ============================================================

def _bootstrap_aixnr(root: str) -> str:
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"AIXNR_ROOT does not exist or is not a directory:\n{root}")
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


AIXNR_ROOT = _bootstrap_aixnr(AIXNR_ROOT)


def _configure_threads(num_threads: Optional[int]) -> None:
    if num_threads is None:
        return
    n = int(num_threads)
    if n <= 0:
        raise ValueError(f"NUM_THREADS must be positive or None, got {num_threads}")
    import torch
    torch.set_num_threads(n)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(max(1, min(n, 4)))


# ============================================================
# Third-party imports
# ============================================================

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml

_configure_threads(NUM_THREADS)


# ============================================================
# AIxNR / gr_core imports
# ============================================================

try:
    from NumRelSR.models.sr3dnet import SuperResolution3DNet
    from NumRelSR.utils.channel_utils import apply_physical_postprocess
    from NumRelSR.utils.channel_config import configure_channel_layers
    from NumRelSR.utils.constraints import compute_constraints_physical_region
    from NumRelSR.utils.constraints import _expand_indices as _native_expand_indices
    from NumRelSR.utils.hdf5_io import build_constraint_masks, load_level_volume
    from NumRelSR.train.data import (
        build_neighbor_map_from_hdf5_paths,
        load_training_data_with_masks,
        split_dataset_with_constraints_and_masks,
    )
    from NumRelSR.train.constraint_cache import compute_true_constraints
    from NumRelSR.train.loop import (
        _prepare_iterative_state_caches as _native_prepare_iterative_state_caches,
        _finalize_iterative_state_caches as _native_finalize_iterative_state_caches,
        _fetch_many_with_state_cache as _native_fetch_many_with_state_cache,
        _update_iterative_state_cache as _native_update_iterative_state_cache,
    )
    from gr_core.GeneralRelativity_IC.Utils import TensorDict, keys, keys_boson
    from gr_core.GeneralRelativity_IC.FourthOrderDerivatives import diff1, diff2
    from gr_core.GeneralRelativity_IC.TensorAlgebra import compute_christoffel
    from gr_core.GeneralRelativity_IC.Constraints import (
        constraint_equations,
        complex_scalar_field_matter_terms_mini_boson,
    )
except ImportError as e:
    raise ImportError(
        "Failed to import AIxNR / gr_core modules. Run this script from the AIxNR "
        "repository root, or set AIXNR_ROOT correctly.\n"
        f"AIXNR_ROOT = {AIXNR_ROOT}\n\nOriginal error:\n{e}"
    )

# Some AIxNR snapshots do not expose this helper from NumRelSR.train.data.
# Keep a local implementation so that this inference script is self-contained.
def _parse_optional_float(v, *, name: str):
    if v is None:
        return None
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if s == "" or s.lower() in {"none", "null", "nil"}:
            return None
        return float(s)
    raise ValueError(f"{name} must be float or None, got {type(v).__name__}: {v!r}")


def _extract_hdf5_mask_config(config: Optional[Dict]) -> Dict[str, object]:
    cfg = {} if config is None else dict(config)

    use_hdf5_percentile_mask = bool(cfg.get("use_hdf5_percentile_mask", False))
    hdf5_percentile_exclude_lowest_frac = float(
        cfg.get("hdf5_percentile_exclude_lowest_frac", 0.05)
    )
    hdf5_percentile_channel = int(cfg.get("hdf5_percentile_channel", 0))
    hdf5_percentile_use_abs = bool(cfg.get("hdf5_percentile_use_abs", False))

    use_hdf5_range_mask = bool(cfg.get("use_hdf5_range_mask", False))
    range_mask_min = _parse_optional_float(cfg.get("range_mask_min", None), name="range_mask_min")
    range_mask_max = _parse_optional_float(cfg.get("range_mask_max", None), name="range_mask_max")
    range_mask_channel = int(cfg.get("range_mask_channel", 0))

    hdf5_mask_combine_mode = str(cfg.get("hdf5_mask_combine_mode", "and")).strip().lower()

    if not (0.0 <= hdf5_percentile_exclude_lowest_frac < 1.0):
        raise ValueError(
            "hdf5_percentile_exclude_lowest_frac must be in [0, 1), got "
            f"{hdf5_percentile_exclude_lowest_frac}."
        )
    if range_mask_min is not None and range_mask_max is not None and range_mask_min > range_mask_max:
        raise ValueError(
            f"Invalid HDF5 range mask: min={range_mask_min} > max={range_mask_max}."
        )
    if hdf5_mask_combine_mode != "and":
        raise ValueError(
            f"Unsupported hdf5_mask_combine_mode={hdf5_mask_combine_mode!r}. "
            "Only 'and' is currently supported."
        )

    return {
        "use_hdf5_percentile_mask": use_hdf5_percentile_mask,
        "hdf5_percentile_exclude_lowest_frac": hdf5_percentile_exclude_lowest_frac,
        "hdf5_percentile_channel": hdf5_percentile_channel,
        "hdf5_percentile_use_abs": hdf5_percentile_use_abs,
        "use_hdf5_range_mask": use_hdf5_range_mask,
        "range_mask_min": range_mask_min,
        "range_mask_max": range_mask_max,
        "range_mask_channel": range_mask_channel,
        "hdf5_mask_combine_mode": hdf5_mask_combine_mode,
    }


def build_hdf5_effective_keep_mask(
        volume: np.ndarray,
        mask_valid_full: np.ndarray,
        config: Optional[Dict],
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Local compatibility implementation of NumRelSR.train.data.build_hdf5_effective_keep_mask.

    It builds the mask used to decide where the model prediction should be kept.
    If the config disables percentile/range masks, this simply returns mask_valid_full.
    """
    if volume.ndim != 4:
        raise ValueError(f"Expected volume (X,Y,Z,C), got {volume.shape}")
    if mask_valid_full.ndim != 3:
        raise ValueError(f"Expected mask_valid_full (X,Y,Z), got {mask_valid_full.shape}")
    if tuple(volume.shape[:3]) != tuple(mask_valid_full.shape):
        raise ValueError(
            f"volume spatial shape {volume.shape[:3]} does not match mask_valid_full {mask_valid_full.shape}"
        )

    settings = _extract_hdf5_mask_config(config)
    mask_valid_full = mask_valid_full.astype(bool, copy=False)
    keep_full = mask_valid_full.copy()

    info: Dict[str, object] = {
        "use_hdf5_percentile_mask": bool(settings["use_hdf5_percentile_mask"]),
        "use_hdf5_range_mask": bool(settings["use_hdf5_range_mask"]),
        "hdf5_percentile_channel": int(settings["hdf5_percentile_channel"]),
        "range_mask_channel": int(settings["range_mask_channel"]),
        "hdf5_percentile_exclude_lowest_frac": float(settings["hdf5_percentile_exclude_lowest_frac"]),
        "hdf5_percentile_threshold": None,
        "range_mask_min": settings["range_mask_min"],
        "range_mask_max": settings["range_mask_max"],
        "valid_count": int(mask_valid_full.sum()),
        "kept_count": int(mask_valid_full.sum()),
        "masked_count": 0,
        "kept_fraction_of_valid": 1.0,
    }

    _, _, _, ncomp = volume.shape

    if bool(settings["use_hdf5_percentile_mask"]):
        ch = int(settings["hdf5_percentile_channel"])
        if not (0 <= ch < ncomp):
            raise ValueError(f"hdf5_percentile_channel={ch} is out of range for {ncomp} channels.")

        frac = float(settings["hdf5_percentile_exclude_lowest_frac"])
        use_abs = bool(settings["hdf5_percentile_use_abs"])
        percentile_keep = mask_valid_full.copy()

        valid_flat_idx = np.flatnonzero(mask_valid_full.reshape(-1))
        n_valid = int(valid_flat_idx.size)
        n_drop = int(np.ceil(frac * n_valid))

        if n_drop > 0 and n_valid > 0:
            selected = volume[..., ch]
            if use_abs:
                selected = np.abs(selected)
            selected_flat = selected.reshape(-1)
            valid_values = selected_flat[valid_flat_idx]
            kth = min(n_drop - 1, n_valid - 1)
            part = np.argpartition(valid_values, kth)[:n_drop]
            drop_flat_idx = valid_flat_idx[part]
            percentile_keep_flat = percentile_keep.reshape(-1)
            percentile_keep_flat[drop_flat_idx] = False
            percentile_keep = percentile_keep_flat.reshape(mask_valid_full.shape)
            info["hdf5_percentile_threshold"] = float(np.max(valid_values[part]))

        keep_full &= percentile_keep

    if bool(settings["use_hdf5_range_mask"]):
        ch = int(settings["range_mask_channel"])
        if not (0 <= ch < ncomp):
            raise ValueError(f"range_mask_channel={ch} is out of range for {ncomp} channels.")

        selected = volume[..., ch]
        range_keep = np.ones(mask_valid_full.shape, dtype=bool)
        if settings["range_mask_min"] is not None:
            range_keep &= selected >= float(settings["range_mask_min"])
        if settings["range_mask_max"] is not None:
            range_keep &= selected <= float(settings["range_mask_max"])
        keep_full &= range_keep

    kept_count = int(keep_full.sum())
    valid_count = int(mask_valid_full.sum())
    if valid_count > 0 and kept_count == 0 and (
            bool(settings["use_hdf5_percentile_mask"]) or bool(settings["use_hdf5_range_mask"])
    ):
        raise ValueError(
            "HDF5-level masks removed all valid points. Please relax the percentile/range mask settings."
        )

    info["kept_count"] = kept_count
    info["masked_count"] = int(valid_count - kept_count)
    info["kept_fraction_of_valid"] = (float(kept_count) / float(valid_count)) if valid_count > 0 else float("nan")

    return keep_full.astype(bool, copy=False), info


Range1D = Optional[Tuple[int, int]]


# ============================================================
# Config and checkpoint loading
# ============================================================

def _torch_load_checkpoint(path: str, device: torch.device):
    """Load checkpoint robustly across PyTorch versions."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _read_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config must be a dictionary, got {type(data).__name__}: {path}")
    return data


def _find_config_path(explicit_path: Optional[str]) -> Optional[str]:
    """
    Find the YAML config robustly when this script is outside the repository.

    Search order when CONFIG_PATH is None:
      1. current working directory, e.g. ./factor_0.yaml
      2. AIXNR_ROOT, e.g. /.../AIxNR-Pathfinder/factor_0.yaml
      3. AIXNR_ROOT/configs/factor_0.yaml
      4. the first *.yaml in the current working directory

    This lets you run the script from:
        <current working directory>
    while importing NumRelSR from:
        <repository root>
    """
    if explicit_path is not None:
        p = os.path.abspath(os.path.expanduser(explicit_path))
        if os.path.isfile(p):
            return p
        raise FileNotFoundError(f"CONFIG_PATH was set but not found:\n{p}")

    cwd = os.getcwd()
    candidates = [
        os.path.join(cwd, "factor_0.yaml"),
        os.path.join(cwd, "config.yaml"),
        os.path.join(cwd, "configs", "factor_0.yaml"),
        os.path.join(cwd, "configs", "NEW_Version.yaml"),
        os.path.join(AIXNR_ROOT, "factor_0.yaml"),
        os.path.join(AIXNR_ROOT, "config.yaml"),
        os.path.join(AIXNR_ROOT, "configs", "factor_0.yaml"),
        os.path.join(AIXNR_ROOT, "configs", "NEW_Version.yaml"),
    ]
    for c in candidates:
        p = os.path.abspath(os.path.expanduser(c))
        if os.path.isfile(p):
            return p

    yaml_files = sorted(glob.glob(os.path.join(cwd, "*.yaml")))
    if yaml_files:
        return os.path.abspath(yaml_files[0])

    return None


def _default_bosonstar_config() -> dict:
    """Fallback matching the current boson-star stable setup in this repository."""
    return {
        "factor": 1,
        "scaling_factor": 1.0e-5,
        "num_layers": 8,
        "hidden_channels": 64,
        "kernel_size": 3,
        "padding": "same",
        "padding_mode": "reflect",
        "nonlinearity": "relu",
        "masking_percentage": 0,
        "mask_type": "checkers",
        "align_corners": False,
        "norm_type": "group",
        "norm_num_groups": 8,
        "downsample": 1,
        "variable_set": "bosonstar",
        "num_channels": 29,
        "scalar_mass": 1.0,
        "G_Newton": 1.0,
        "enable_train_selected_vars": True,
        "network_input_variables": [
            "chi", "h11", "h12", "h13", "h22", "h23", "h33", "K",
            "A11", "A12", "A13", "A22", "A23", "A33",
            "phi_Re", "phi_Im", "Pi_Re", "Pi_Im",
        ],
        "trainable_correction_variables": [
            "chi", "h11", "h22", "h33", "K",
            "A11", "A12", "A13", "A22", "A23", "A33", "Pi_Re", "Pi_Im",
        ],
        "compact_trainable_tail": True,
        "require_trainable_channels_visible": True,
        "use_unit_det_projection": True,
        "use_traceless_projection": True,
        "use_hdf5_percentile_mask": False,
        "use_hdf5_range_mask": False,
        "hdf5_mask_combine_mode": "and",
    }


def _extract_state_dict_and_config(checkpoint) -> tuple[dict, Optional[dict]]:
    """Return (state_dict, config_if_present)."""
    config = None

    if isinstance(checkpoint, dict):
        for cfg_key in ("config", "cfg", "hyper_parameters", "hparams"):
            maybe_cfg = checkpoint.get(cfg_key, None)
            if isinstance(maybe_cfg, dict):
                config = maybe_cfg
                break

        for key_name in (
                "state_dict",
                "model_state_dict",
                "net_state_dict",
                "network_state_dict",
                "model",
                "net",
        ):
            maybe_sd = checkpoint.get(key_name, None)
            if isinstance(maybe_sd, dict) and maybe_sd:
                return maybe_sd, config

        # A plain state_dict is also a dict, typically containing tensor values.
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint, config

    raise ValueError(
        "Could not find a PyTorch state_dict in the checkpoint. Expected either a plain "
        "state_dict or a dict containing one of: state_dict, model_state_dict, net_state_dict."
    )


def _strip_state_dict_prefixes(state_dict: dict) -> dict:
    """Strip common DDP / torch.compile prefixes."""
    prefixes = ("module.", "_orig_mod.")
    out = {}
    for k, v in state_dict.items():
        kk = str(k)
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if kk.startswith(p):
                    kk = kk[len(p):]
                    changed = True
        out[kk] = v
    return out


def _build_model_from_config(config: dict) -> SuperResolution3DNet:
    variable_set = str(config.get("variable_set", "gr")).strip().lower()
    default_num_channels = 29 if variable_set == "bosonstar" else 25
    num_channels = int(config.get("num_channels", default_num_channels))
    config = configure_channel_layers(
        config, variable_set=variable_set, num_channels=num_channels
    )

    net = SuperResolution3DNet(
        int(config.get("factor", 1)),
        scaling_factor=float(config.get("scaling_factor", 1.0e-5)),
        num_layers=int(config.get("num_layers", 8)),
        hidden_channels=int(config.get("hidden_channels", 64)),
        kernel_size=int(config.get("kernel_size", 3)),
        padding=config.get("padding", "same"),
        padding_mode=str(config.get("padding_mode", "zeros")),
        nonlinearity=str(config.get("nonlinearity", "relu")),
        masking_percentage=float(config.get("masking_percentage", 0.0)),
        mask_type=str(config.get("mask_type", "checkers")),
        align_corners=bool(config.get("align_corners", False)),
        norm_type=config.get("norm_type", None),
        norm_num_groups=int(config.get("norm_num_groups", 8)),
        dtype=torch.double,
        num_channels=num_channels,
        input_channel_indices=config.get("network_input_channel_indices", None),
        output_channel_indices=(
            config.get("trainable_correction_channel_indices", None)
            if bool(config.get("compact_trainable_tail", False))
               and bool(config.get("enable_train_selected_vars", True))
            else None
        ),
    ).to(torch.double)
    return net


def _load_model_from_best_pth(model_pth: str, config_path: Optional[str], device: torch.device) -> tuple[torch.nn.Module, dict]:
    model_pth = os.path.abspath(os.path.expanduser(model_pth))
    if not os.path.isfile(model_pth):
        raise FileNotFoundError(f"MODEL_PTH not found:\n{model_pth}")

    checkpoint = _torch_load_checkpoint(model_pth, device=torch.device("cpu"))
    state_dict, checkpoint_config = _extract_state_dict_and_config(checkpoint)
    state_dict = _strip_state_dict_prefixes(state_dict)

    cfg_path = _find_config_path(config_path)
    if cfg_path is not None:
        config = _read_yaml(cfg_path)
        print(f"[INFO] Loaded config from: {cfg_path}")
    elif checkpoint_config is not None:
        config = dict(checkpoint_config)
        print("[INFO] Loaded config from checkpoint.")
    else:
        config = _default_bosonstar_config()
        print("[WARN] No YAML config found and checkpoint has no config; using built-in boson-star defaults.")

    net = _build_model_from_config(config)

    try:
        net.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        if not ALLOW_NONSTRICT_LOAD:
            raise RuntimeError(
                "Strict checkpoint loading failed. This usually means the YAML config does not "
                "match best.pth. Put the training config as ./factor_0.yaml or set CONFIG_PATH.\n\n"
                f"Original loading error:\n{e}"
            )
        missing, unexpected = net.load_state_dict(state_dict, strict=False)
        print("[WARN] Non-strict checkpoint loading was used.")
        print(f"[WARN] Missing keys: {missing}")
        print(f"[WARN] Unexpected keys: {unexpected}")

    net.eval()
    net.to(device)
    print(f"[INFO] Loaded model weights from: {model_pth}")
    return net, config


# ============================================================
# General utilities
# ============================================================

def _safe_device(device: str) -> torch.device:
    s = str(device).strip().lower()
    if s.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(s)
        print("[WARN] CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device("cpu")


def _model_param_dtype(net: torch.nn.Module) -> torch.dtype:
    try:
        return next(net.parameters()).dtype
    except StopIteration:
        return torch.double


def _collect_res_scale_values(net: torch.nn.Module) -> list[float]:
    values: list[float] = []
    for m in net.modules():
        if hasattr(m, "res_scale"):
            try:
                values.append(float(getattr(m, "res_scale")))
            except Exception:
                pass
    return values


def _format_unique_floats(values: Sequence[float], max_items: int = 8) -> str:
    if not values:
        return "[]"
    unique = sorted(set(round(float(v), 12) for v in values))
    if len(unique) > max_items:
        shown = unique[:max_items]
        return f"{shown} ... total_unique={len(unique)}"
    return str(unique)


def _set_model_res_scale(
        net: torch.nn.Module,
        value: Optional[float],
        *,
        require_modules: bool = False,
) -> dict[str, object]:
    """Restore module.res_scale after load_state_dict().

    The training loop updates m.res_scale dynamically, but a normal Python
    attribute is not restored by state_dict loading. Therefore inference must
    explicitly set it to the value used by the checkpoint/training step.
    """
    before = _collect_res_scale_values(net)

    if value is None:
        info = {
            "requested": None,
            "changed": False,
            "module_count": len(before),
            "before_unique": _format_unique_floats(before),
            "after_unique": _format_unique_floats(before),
        }
        print(
            "[INFO] INFER_RES_SCALE=None: keeping model constructor/default "
            f"res_scale values. modules={info['module_count']}, "
            f"values={info['before_unique']}"
        )
        return info

    target = float(value)
    n = 0
    for m in net.modules():
        if hasattr(m, "res_scale"):
            setattr(m, "res_scale", target)
            n += 1

    if n == 0 and require_modules:
        raise RuntimeError(
            "INFER_RES_SCALE was requested, but no module with attribute "
            "'res_scale' was found in the model. Check the architecture."
        )

    after = _collect_res_scale_values(net)
    info = {
        "requested": target,
        "changed": True,
        "module_count": n,
        "before_unique": _format_unique_floats(before),
        "after_unique": _format_unique_floats(after),
    }
    if n == 0:
        print(
            "[WARN] INFER_RES_SCALE was set, but no module with attribute "
            "'res_scale' was found. The model forward was not changed."
        )
    else:
        print(
            f"[INFO] Applied INFER_RES_SCALE={target:.12g} to {n} modules. "
            f"before={info['before_unique']} after={info['after_unique']}"
        )
    return info


def _infer_variable_set_and_channels(config: dict, num_components: int) -> tuple[str, int]:
    variable_set = config.get("variable_set", None)
    num_channels = config.get("num_channels", None)

    if variable_set is not None:
        variable_set = str(variable_set).strip().lower()
        if variable_set == "bosonstar":
            return "bosonstar", 29
        if variable_set == "gr":
            return "gr", 25

    if num_channels is not None:
        n = int(num_channels)
        if n >= 29:
            return "bosonstar", 29
        return "gr", 25

    ncomp = int(num_components)
    if ncomp >= 29:
        return "bosonstar", 29
    return "gr", 25


def _read_ghost_width(lev) -> int:
    ghost_attr = lev["data_attributes"].attrs["ghost"]
    g_arr = np.array(ghost_attr)

    if g_arr.shape == ():
        item = g_arr.item()
        if isinstance(item, (tuple, list, np.ndarray)):
            vals = [int(v) for v in np.array(item).ravel().tolist()]
            if len(vals) == 1:
                return int(vals[0])
            if len(vals) >= 3:
                if not (int(vals[0]) == int(vals[1]) == int(vals[2])):
                    raise ValueError(f"Non-uniform ghost widths {vals[:3]} are not supported.")
                return int(vals[0])
            raise ValueError(f"Unexpected ghost tuple length {len(vals)} from attribute: {item!r}")
        return int(item)

    if g_arr.dtype.names is not None:
        rec = ghost_attr[()] if isinstance(ghost_attr, np.ndarray) else ghost_attr
        vals = []
        for name in ["intvecti", "intvectj", "intvectk"]:
            vals.append(int(np.array(rec[name]).ravel()[0]))
        if len(set(vals)) != 1:
            raise ValueError(f"Non-uniform ghost widths {vals} are not supported.")
        return int(vals[0])

    g_arr = g_arr.ravel()
    if g_arr.size == 1:
        return int(g_arr[0])
    if g_arr.size >= 3:
        if not (int(g_arr[0]) == int(g_arr[1]) == int(g_arr[2])):
            raise ValueError(f"Non-uniform ghost widths {g_arr[:3].tolist()} are not supported.")
        return int(g_arr[0])
    raise ValueError(f"Unexpected ghost attribute format: {ghost_attr!r}")


def _slice_center(arr3: np.ndarray, axis: int) -> np.ndarray:
    if arr3.ndim != 3:
        raise ValueError(f"Expected 3D array, got {arr3.shape}")
    idx = int(arr3.shape[axis] // 2)
    slc = [slice(None)] * 3
    slc[axis] = idx
    return arr3[tuple(slc)]


# ============================================================
# Constraint diagnostics
# ============================================================

def _compute_constraints_full_volume(
        vol_xyzc: np.ndarray,
        oneoverdx: float,
        device: torch.device,
        variable_set: str,
        G_Newton: float = 1.0,
        scalar_mass: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    if vol_xyzc.ndim != 4:
        raise ValueError(f"Expected vol_xyzc (X,Y,Z,C), got {vol_xyzc.shape}")

    variable_set = str(variable_set).strip().lower()
    if variable_set == "gr":
        expected_c = 25
        active_keys = keys
    elif variable_set == "bosonstar":
        expected_c = 29
        active_keys = keys_boson
    else:
        raise ValueError(f"Unknown variable_set={variable_set!r}. Expected 'gr' or 'bosonstar'.")

    if int(vol_xyzc.shape[-1]) < expected_c:
        raise ValueError(
            f"Expected at least {expected_c} channels for variable_set={variable_set!r}, "
            f"got {int(vol_xyzc.shape[-1])}."
        )

    data = torch.from_numpy(vol_xyzc[..., :expected_c]).to(device=device, dtype=torch.double).unsqueeze(0)
    if any(int(data.size(i)) <= 4 for i in (1, 2, 3)):
        raise ValueError(f"Volume too small for 4th-order stencils: {tuple(vol_xyzc.shape[:3])}")

    data_cut = data[:, 2:-2, 2:-2, 2:-2, :]
    vars_td = TensorDict(data_cut, active_keys)
    d1_td = TensorDict(diff1(data, oneoverdx), active_keys)
    d2_td = TensorDict(diff2(data, oneoverdx ** 2), active_keys)

    h = vars_td["h"]
    eps = h.new_tensor(1e-20)
    eye = torch.eye(3, device=h.device, dtype=h.dtype)
    h = h + eps * eye
    try:
        h_UU = torch.inverse(h)
    except RuntimeError:
        h_UU = torch.linalg.pinv(h)

    chris = compute_christoffel(d1_td["h"], h_UU)

    matter_terms = None
    if variable_set == "bosonstar":
        matter_terms = complex_scalar_field_matter_terms_mini_boson(
            vars_td,
            d1_td,
            h_UU,
            scalar_mass=float(scalar_mass),
        )

    constraints = constraint_equations(
        vars_td,
        d1_td,
        d2_td,
        h_UU,
        chris,
        matter_terms=matter_terms,
        G_Newton=float(G_Newton),
    )

    ham = constraints["Ham"][0]
    mom = constraints["Mom"][0]
    ham_abs = torch.abs(ham).double().detach().cpu().numpy()
    mom_norm = torch.linalg.norm(mom, dim=-1).double().detach().cpu().numpy()
    return ham_abs, mom_norm


def _masked_metrics(x: np.ndarray, mask: Optional[np.ndarray]) -> dict[str, float]:
    if mask is not None:
        if mask.shape != x.shape:
            raise ValueError(f"mask shape {mask.shape} does not match x shape {x.shape}")
        sel = x[mask]
    else:
        sel = x.reshape(-1)

    if sel.size == 0:
        return {
            "count": 0.0,
            "abs_mean": float("nan"),
            "l2_rms": float("nan"),
            "abs_max": float("nan"),
            "q50": float("nan"),
            "q90": float("nan"),
            "q99": float("nan"),
            "q999": float("nan"),
        }

    a = np.abs(sel.astype(np.float64))
    return {
        "count": float(a.size),
        "abs_mean": float(a.mean()),
        "l2_rms": float(np.sqrt(np.mean(a * a))),
        "abs_max": float(a.max()),
        "q50": float(np.quantile(a, 0.50)),
        "q90": float(np.quantile(a, 0.90)),
        "q99": float(np.quantile(a, 0.99)),
        "q999": float(np.quantile(a, 0.999)),
    }


def _ratio(num: float, den: float) -> float:
    den_f = float(den)
    if not np.isfinite(den_f) or den_f == 0.0:
        return float("nan")
    return float(num) / den_f


def _field_change_metrics(pred_xyzc: np.ndarray, orig_xyzc: np.ndarray, mask: Optional[np.ndarray]) -> dict[str, float]:
    if pred_xyzc.shape != orig_xyzc.shape:
        raise ValueError(f"pred shape {pred_xyzc.shape} != orig shape {orig_xyzc.shape}")

    d = np.abs((pred_xyzc - orig_xyzc).astype(np.float64))
    if mask is not None:
        if mask.shape != pred_xyzc.shape[:3]:
            raise ValueError(f"mask shape {mask.shape} does not match spatial shape {pred_xyzc.shape[:3]}")
        a = d[mask]
    else:
        a = d.reshape(-1)

    if a.size == 0:
        return {"abs_mean": float("nan"), "l2_rms": float("nan"), "abs_max": float("nan"), "q99": float("nan")}

    return {
        "abs_mean": float(a.mean()),
        "l2_rms": float(np.sqrt(np.mean(a * a))),
        "abs_max": float(a.max()),
        "q99": float(np.quantile(a, 0.99)),
    }


# ============================================================
# HDF5 write-back
# ============================================================

def _write_pred_to_level_hdf5(
        lev,
        pred_xyzc: np.ndarray,
        ghost_width: int,
        x_range: Range1D,
        y_range: Range1D,
        z_range: Range1D,
        num_channels: int,
) -> None:
    num_variables = int(lev["data_attributes"].attrs["comps"])
    ds = lev["data:datatype=0"]
    offsets = lev["data:offsets=0"][...]
    boxes = lev["boxes"][...]

    g = int(ghost_width)
    c = int(num_channels)

    if c <= 0:
        raise ValueError(f"num_channels must be positive, got {c}")
    if num_variables < c:
        raise ValueError(f"Level comps={num_variables} is smaller than requested num_channels={c}")

    for bi in range(int(len(boxes))):
        box = boxes[bi]
        if hasattr(box, "dtype") and box.dtype.names is not None:
            ilo = int(np.array(box["lo_i"]).ravel()[0])
            jlo = int(np.array(box["lo_j"]).ravel()[0])
            klo = int(np.array(box["lo_k"]).ravel()[0])
            ihi = int(np.array(box["hi_i"]).ravel()[0])
            jhi = int(np.array(box["hi_j"]).ravel()[0])
            khi = int(np.array(box["hi_k"]).ravel()[0])
        else:
            vals = np.array(box).ravel().tolist()
            ilo, jlo, klo, ihi, jhi, khi = [int(v) for v in vals]

        if x_range is not None and (ihi < x_range[0] or ilo > x_range[1]):
            continue
        if y_range is not None and (jhi < y_range[0] or jlo > y_range[1]):
            continue
        if z_range is not None and (khi < z_range[0] or klo > z_range[1]):
            continue

        Nx = int(ihi - ilo + 1)
        Ny = int(jhi - jlo + 1)
        Nz = int(khi - klo + 1)

        Nx_tot = Nx + 2 * g
        Ny_tot = Ny + 2 * g
        Nz_tot = Nz + 2 * g

        start = int(offsets[bi])
        end = int(offsets[bi + 1]) if bi + 1 < len(offsets) else int(ds.shape[0])
        flat = ds[start:end]
        arr_czyx = flat.reshape(num_variables, Nz_tot, Ny_tot, Nx_tot)

        nx_full, ny_full, nz_full, _ = pred_xyzc.shape

        x0 = max(0, ilo)
        x1 = min(nx_full - 1, ihi)
        y0 = max(0, jlo)
        y1 = min(ny_full - 1, jhi)
        z0 = max(0, klo)
        z1 = min(nz_full - 1, khi)

        core = pred_xyzc[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1, :c]

        pad_x0 = x0 - ilo
        pad_x1 = ihi - x1
        pad_y0 = y0 - jlo
        pad_y1 = jhi - y1
        pad_z0 = z0 - klo
        pad_z1 = khi - z1

        if any(p < 0 for p in (pad_x0, pad_x1, pad_y0, pad_y1, pad_z0, pad_z1)):
            raise ValueError("Internal padding computation produced negative pads; check indices.")

        core_padded = np.pad(
            core,
            ((pad_x0, pad_x1), (pad_y0, pad_y1), (pad_z0, pad_z1), (0, 0)),
            mode="edge",
        )
        full_xyz = np.pad(
            core_padded,
            ((g, g), (g, g), (g, g), (0, 0)),
            mode="edge",
        )

        if full_xyz.shape[:3] != (Nx_tot, Ny_tot, Nz_tot):
            raise ValueError(
                f"Padded subvolume shape {full_xyz.shape[:3]} does not match expected "
                f"{(Nx_tot, Ny_tot, Nz_tot)} for box {bi}."
            )

        block_czyx = np.transpose(full_xyz, (3, 2, 1, 0))
        arr_czyx[:c, :, :, :] = block_czyx
        ds[start:end] = arr_czyx.reshape(-1).astype(ds.dtype)



# ============================================================
# Publication-style plotting controls aligned with uploaded main.py
# ============================================================

# Colormap controls
ABS_CMAP_NAME = "RdYlBu_r"
ABS_FALLBACK_CMAP = "viridis"
LOG_RATIO_CMAP_NAME = "RdBu_r"
LOG_RATIO_FALLBACK_CMAP = "coolwarm"

# Distribution plot style
DIST_REF_LINE_COLOR = "#1f77b4"
DIST_PRED_LINE_COLOR = "#d62728"
DIST_HAM_AX_FACE_COLOR = (1.0, 0.985, 0.988)
DIST_MOM_AX_FACE_COLOR = (0.965, 0.982, 1.0)
DIST_REF_LINESTYLE = "-"
DIST_PRED_LINESTYLE = "-"
DIST_LINEWIDTH = 2.0
DIST_GRID_COLOR = "#D0D0D0"
DIST_GRID_LINESTYLE = "-"
DIST_GRID_LINEWIDTH = 0.8
DIST_GRID_ALPHA = 0.9
DIST_BINS = 60
DIST_SMOOTH_WINDOW = 11

# Font and geometry
GLOBAL_FONT_SIZE = 13
CELL_TEXT_SIZE = 13
TICK_LABEL_SIZE = 12
AXIS_LABEL_SIZE = 13
CBAR_LABEL_SIZE = 13
LEGEND_FONT_SIZE = 12
SINGLE_PANEL_FIGSIZE = (5.8, 5.2)
SINGLE_FIG_LEFT = 0.08
SINGLE_FIG_RIGHT = 0.925
SINGLE_FIG_BOTTOM = 0.1
SINGLE_FIG_TOP = 1.75
SINGLE_COLORBAR_FRACTION = 0.08
SINGLE_COLORBAR_PAD = 0.04
SINGLE_COLORBAR_ASPECT = 35

# Slice controls: match uploaded main.py defaults.
COMPARISON_SLICE_AXIS = 2
COMPARISON_SLICE_INDEX = 32
LOG_EPS = 1e-30
LOG_RATIO_PERCENTILE = 99.0
ABS_PERCENTILE_MIN = None
ABS_PERCENTILE_MAX = None
SHOW_SLICE_TICKS = False
IMAGE_ORIGIN = "lower"

SLICE_PLANE_NAME = {
    0: "y-z",
    1: "x-z",
    2: "x-y",
}


def apply_plot_style() -> None:
    """Apply global matplotlib style aligned with uploaded main.py."""
    plt.rcParams["text.usetex"] = False
    plt.rcParams["mathtext.fontset"] = "stix"

    font_family = ["Times New Roman", "serif"]
    plt.rcParams["font.family"] = font_family
    plt.rcParams["font.serif"] = font_family
    plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial"]

    plt.rcParams["font.size"] = GLOBAL_FONT_SIZE
    plt.rcParams["axes.labelsize"] = AXIS_LABEL_SIZE
    plt.rcParams["axes.titlesize"] = CELL_TEXT_SIZE
    plt.rcParams["xtick.labelsize"] = TICK_LABEL_SIZE
    plt.rcParams["ytick.labelsize"] = TICK_LABEL_SIZE
    plt.rcParams["legend.fontsize"] = LEGEND_FONT_SIZE

    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"
    plt.rcParams["xtick.major.width"] = 1.0
    plt.rcParams["ytick.major.width"] = 1.0
    plt.rcParams["xtick.major.size"] = 4
    plt.rcParams["ytick.major.size"] = 4
    plt.rcParams["xtick.minor.width"] = 0.8
    plt.rcParams["ytick.minor.width"] = 0.8
    plt.rcParams["xtick.minor.size"] = 2
    plt.rcParams["ytick.minor.size"] = 2

    plt.rcParams["legend.frameon"] = True
    plt.rcParams["legend.framealpha"] = 0.9
    plt.rcParams["legend.edgecolor"] = "black"
    plt.rcParams["legend.fancybox"] = False

    plt.rcParams["figure.dpi"] = 600
    plt.rcParams["savefig.dpi"] = 600
    plt.rcParams["image.interpolation"] = "nearest"


apply_plot_style()


def _get_cmap(cmap_name: str, fallback_name: str):
    """Resolve a matplotlib colormap with a fallback."""
    try:
        return mpl.colormaps[cmap_name]
    except KeyError:
        print(
            f"[WARN] Colormap {cmap_name!r} not found. "
            f"Falling back to {fallback_name!r}."
        )
        try:
            return mpl.colormaps[fallback_name]
        except KeyError as exc:
            raise ValueError(
                f"Neither cmap={cmap_name!r} nor fallback={fallback_name!r} is valid."
            ) from exc


def _finite_values(arr: np.ndarray) -> np.ndarray:
    arr_np = np.asarray(arr, dtype=np.float64)
    return arr_np[np.isfinite(arr_np)]


def _finite_minmax(
        arr_a: np.ndarray,
        arr_b: np.ndarray,
        *,
        pmin: float | None = None,
        pmax: float | None = None,
) -> Tuple[float, float]:
    finite = np.concatenate([_finite_values(arr_a), _finite_values(arr_b)])
    if finite.size == 0:
        return -1.0, 1.0

    if pmin is None:
        vmin = float(np.min(finite))
    else:
        vmin = float(np.percentile(finite, pmin))

    if pmax is None:
        vmax = float(np.max(finite))
    else:
        vmax = float(np.percentile(finite, pmax))

    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        delta = 1.0 if not np.isfinite(vmin) else max(1.0, abs(vmin) * 0.1)
        return float(vmin - delta), float(vmax + delta)
    return vmin, vmax


def _symmetric_vmax(arr: np.ndarray, percentile: float = 99.0) -> float:
    finite = _finite_values(arr)
    if finite.size == 0:
        return 1.0
    vmax = float(np.percentile(np.abs(finite), percentile))
    return max(vmax, 1e-30)


def _log10_abs(arr: np.ndarray, eps: float = LOG_EPS) -> np.ndarray:
    return np.log10(np.abs(np.asarray(arr, dtype=np.float64)) + float(eps))


def _log10_abs_ratio(pred: np.ndarray, ref: np.ndarray, eps: float = LOG_EPS) -> np.ndarray:
    pred_abs = np.abs(np.asarray(pred, dtype=np.float64))
    ref_abs = np.abs(np.asarray(ref, dtype=np.float64))
    return np.log10((pred_abs + float(eps)) / (ref_abs + float(eps)))


def _set_axes_frame(ax) -> None:
    ax.spines["top"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["right"].set_linewidth(1.2)


def _slice_2d(arr3: np.ndarray, axis: int, index: int | None = None) -> np.ndarray:
    if arr3.ndim != 3:
        raise ValueError(f"Expected 3D array, got {arr3.shape}")

    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

    n = arr3.shape[axis]
    if index is None:
        idx = n // 2
    else:
        idx = int(index)
        if idx < 0 or idx >= n:
            raise ValueError(
                f"Slice index {idx} out of bounds for axis {axis} with size {n}"
            )

    slc = [slice(None)] * 3
    slc[axis] = idx
    return arr3[tuple(slc)]


def _save_single_constraint_panel(
        data2d: np.ndarray,
        *,
        title: str,
        cbar_label: str,
        output_stem: str,
        output_dir: str,
        fig_formats: list[str],
        cmap,
        vmin: float | None = None,
        vmax: float | None = None,
        norm=None,
        show_plot: bool = False,
) -> None:
    """Save one constraint panel as a standalone figure with a bottom colorbar."""
    fig, ax = plt.subplots(figsize=SINGLE_PANEL_FIGSIZE)
    fig.subplots_adjust(
        left=SINGLE_FIG_LEFT,
        right=SINGLE_FIG_RIGHT,
        bottom=SINGLE_FIG_BOTTOM,
        top=SINGLE_FIG_TOP,
    )

    im_kwargs = {
        "cmap": cmap,
        "origin": IMAGE_ORIGIN,
    }
    if norm is not None:
        im_kwargs["norm"] = norm
    else:
        im_kwargs["vmin"] = vmin
        im_kwargs["vmax"] = vmax

    im = ax.imshow(data2d, **im_kwargs)
    ax.set_title(title, pad=8)

    if not SHOW_SLICE_TICKS:
        ax.set_xticks([])
        ax.set_yticks([])

    _set_axes_frame(ax)

    cbar = fig.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        fraction=SINGLE_COLORBAR_FRACTION,
        pad=SINGLE_COLORBAR_PAD,
        aspect=SINGLE_COLORBAR_ASPECT,
    )
    cbar.set_label(cbar_label, fontsize=CBAR_LABEL_SIZE, labelpad=6)
    cbar.ax.tick_params(width=1.0, labelsize=TICK_LABEL_SIZE)

    for fmt in fig_formats:
        dpi_val = 600 if fmt in ("png", "jpg") else None
        fig_path = os.path.join(output_dir, f"{output_stem}.{fmt}")
        fig.savefig(
            fig_path,
            dpi=dpi_val,
            bbox_inches="tight",
            format=fmt if fmt != "jpg" else "jpeg",
        )
        print(f"[INFO] Saved figure to {fig_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def _smooth_1d(y: np.ndarray, window: int = 3) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)

    if window <= 1:
        return y.copy()
    if window % 2 == 0:
        raise ValueError("smooth window must be an odd integer")

    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(y, kernel, mode="same")


def _save_single_distribution_panel(
        values_ref: np.ndarray,
        values_pred: np.ndarray,
        *,
        panel_title: str,
        x_label: str,
        output_stem: str,
        output_dir: str,
        fig_formats: list[str],
        face_color,
        show_plot: bool = False,
        bins: int = DIST_BINS,
        smooth_window: int = DIST_SMOOTH_WINDOW,
) -> None:
    """Save one standalone distribution figure with percentage on the y-axis."""
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    fig.subplots_adjust(
        left=0.12,
        right=0.98,
        bottom=0.16,
        top=0.90,
    )
    ax.set_facecolor(face_color)

    values_ref = np.asarray(values_ref, dtype=np.float64)
    values_pred = np.asarray(values_pred, dtype=np.float64)

    values_ref = values_ref[np.isfinite(values_ref)]
    values_pred = values_pred[np.isfinite(values_pred)]

    if values_ref.size == 0 or values_pred.size == 0:
        raise ValueError(f"Empty distribution input for {output_stem}")

    all_vals = np.concatenate([values_ref, values_pred])
    x_min = float(np.min(all_vals))
    x_max = float(np.max(all_vals))

    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_min == x_max:
        delta = 1.0 if not np.isfinite(x_min) else max(1.0, abs(x_min) * 0.1)
        x_min -= delta
        x_max += delta

    bin_edges = np.linspace(x_min, x_max, bins + 1)

    hist_ref, _ = np.histogram(values_ref, bins=bin_edges)
    hist_pred, _ = np.histogram(values_pred, bins=bin_edges)

    pct_ref = hist_ref.astype(np.float64) / float(hist_ref.sum()) * 100.0
    pct_pred = hist_pred.astype(np.float64) / float(hist_pred.sum()) * 100.0

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    pct_ref_plot = _smooth_1d(pct_ref, window=smooth_window)
    pct_pred_plot = _smooth_1d(pct_pred, window=smooth_window)

    ax.plot(
        centers,
        pct_ref_plot,
        color=DIST_REF_LINE_COLOR,
        linestyle=DIST_REF_LINESTYLE,
        linewidth=DIST_LINEWIDTH,
        label="ref",
        zorder=3,
    )
    ax.plot(
        centers,
        pct_pred_plot,
        color=DIST_PRED_LINE_COLOR,
        linestyle=DIST_PRED_LINESTYLE,
        linewidth=DIST_LINEWIDTH,
        label="pred",
        zorder=4,
    )

    ax.set_title(panel_title, pad=6)
    ax.set_xlabel(x_label, fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Percentage (%)", fontsize=AXIS_LABEL_SIZE)

    ax.set_axisbelow(True)
    ax.grid(
        True,
        which="major",
        axis="both",
        color=DIST_GRID_COLOR,
        linestyle=DIST_GRID_LINESTYLE,
        linewidth=DIST_GRID_LINEWIDTH,
        alpha=DIST_GRID_ALPHA,
    )

    ax.legend(
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        loc="upper right",
        handlelength=2.8,
    )

    _set_axes_frame(ax)

    for fmt in fig_formats:
        dpi_val = 600 if fmt in ("png", "jpg") else None
        fig_path = os.path.join(output_dir, f"{output_stem}.{fmt}")
        fig.savefig(
            fig_path,
            dpi=dpi_val,
            bbox_inches="tight",
            format=fmt if fmt != "jpg" else "jpeg",
        )
        print(f"[INFO] Saved distribution figure to {fig_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def _save_main_style_constraint_outputs(
        *,
        output_dir: str,
        level_name: str,
        ham_ref: np.ndarray,
        ham_pred: np.ndarray,
        mom_ref: np.ndarray,
        mom_pred: np.ndarray,
        mask_valid_core: np.ndarray,
        fig_formats: list[str],
        show_plots: bool,
        save_arrays_npz: bool = True,
) -> None:
    """Save constraint figures/data using the same method as uploaded main.py.

    Outputs one standalone ref panel, one pred panel, one log-ratio panel, and
    one distribution figure for each of Ham and Mom.  It also saves the masked
    arrays to NPZ for reproducibility.
    """
    os.makedirs(output_dir, exist_ok=True)

    if save_arrays_npz:
        npz_path = os.path.join(output_dir, f"{level_name}_constraint_fields.npz")
        np.savez_compressed(
            npz_path,
            ham_ref=ham_ref,
            ham_pred=ham_pred,
            mom_ref=mom_ref,
            mom_pred=mom_pred,
            mask_valid_core=mask_valid_core.astype(bool),
            log10_abs_ham_ref=_log10_abs(ham_ref, eps=LOG_EPS),
            log10_abs_ham_pred=_log10_abs(ham_pred, eps=LOG_EPS),
            log10_abs_mom_ref=_log10_abs(mom_ref, eps=LOG_EPS),
            log10_abs_mom_pred=_log10_abs(mom_pred, eps=LOG_EPS),
            log10_abs_ham_ratio=_log10_abs_ratio(ham_pred, ham_ref, eps=LOG_EPS),
            log10_abs_mom_ratio=_log10_abs_ratio(mom_pred, mom_ref, eps=LOG_EPS),
        )
        print(f"[INFO] Saved constraint arrays to {npz_path}")

    ham_ref_masked = np.where(mask_valid_core, ham_ref, np.nan)
    ham_pred_masked = np.where(mask_valid_core, ham_pred, np.nan)
    mom_ref_masked = np.where(mask_valid_core, mom_ref, np.nan)
    mom_pred_masked = np.where(mask_valid_core, mom_pred, np.nan)

    abs_cmap = _get_cmap(ABS_CMAP_NAME, ABS_FALLBACK_CMAP)
    ratio_cmap = _get_cmap(LOG_RATIO_CMAP_NAME, LOG_RATIO_FALLBACK_CMAP)

    row_cfg = [
        {
            "field_title": r"$|\mathcal{H}|$",
            "ratio_title": r"$|\mathcal{H}|$ ratio",
            "unit": r"$\log_{10}|\mathcal{H}|$",
            "ratio_unit": r"$\log_{10}\left(|\mathcal{H}_{\mathrm{pred}}|/|\mathcal{H}_{\mathrm{ref}}|\right)$",
            "stem_prefix": "ham",
        },
        {
            "field_title": r"$|\mathcal{M}|$",
            "ratio_title": r"$|\mathcal{M}|$ ratio",
            "unit": r"$\log_{10}|\mathcal{M}|$",
            "ratio_unit": r"$\log_{10}\left(|\mathcal{M}_{\mathrm{pred}}|/|\mathcal{M}_{\mathrm{ref}}|\right)$",
            "stem_prefix": "mom",
        },
    ]

    for data_ref, data_pred, cfg in [
        (ham_ref_masked, ham_pred_masked, row_cfg[0]),
        (mom_ref_masked, mom_pred_masked, row_cfg[1]),
    ]:
        slice_ref = _slice_2d(
            data_ref,
            axis=COMPARISON_SLICE_AXIS,
            index=COMPARISON_SLICE_INDEX,
        ).T

        slice_pred = _slice_2d(
            data_pred,
            axis=COMPARISON_SLICE_AXIS,
            index=COMPARISON_SLICE_INDEX,
        ).T

        slice_log_ratio = _slice_2d(
            _log10_abs_ratio(data_pred, data_ref, eps=LOG_EPS),
            axis=COMPARISON_SLICE_AXIS,
            index=COMPARISON_SLICE_INDEX,
        ).T

        log_ref = _log10_abs(slice_ref, eps=LOG_EPS)
        log_pred = _log10_abs(slice_pred, eps=LOG_EPS)

        vmin_abs, vmax_abs = _finite_minmax(
            log_ref,
            log_pred,
            pmin=ABS_PERCENTILE_MIN,
            pmax=ABS_PERCENTILE_MAX,
        )

        vmax_ratio = _symmetric_vmax(slice_log_ratio, percentile=LOG_RATIO_PERCENTILE)
        divnorm = mcolors.TwoSlopeNorm(vmin=-vmax_ratio, vcenter=0.0, vmax=vmax_ratio)

        # Names mirror uploaded main.py.  The level prefix avoids collisions
        # if multiple AMR levels are processed.
        level_prefix = f"{level_name}_"

        _save_single_constraint_panel(
            log_ref,
            title=f"{cfg['field_title']} [ref]",
            cbar_label=cfg["unit"],
            output_stem=f"{level_prefix}constraint_{cfg['stem_prefix']}_ref",
            output_dir=output_dir,
            fig_formats=fig_formats,
            cmap=abs_cmap,
            vmin=vmin_abs,
            vmax=vmax_abs,
            show_plot=show_plots,
        )

        _save_single_constraint_panel(
            log_pred,
            title=f"{cfg['field_title']} [pred]",
            cbar_label=cfg["unit"],
            output_stem=f"{level_prefix}constraint_{cfg['stem_prefix']}_pred",
            output_dir=output_dir,
            fig_formats=fig_formats,
            cmap=abs_cmap,
            vmin=vmin_abs,
            vmax=vmax_abs,
            show_plot=show_plots,
        )

        _save_single_constraint_panel(
            slice_log_ratio,
            title=cfg["ratio_title"],
            cbar_label=cfg["ratio_unit"],
            output_stem=f"{level_prefix}constraint_{cfg['stem_prefix']}_log_ratio",
            output_dir=output_dir,
            fig_formats=fig_formats,
            cmap=ratio_cmap,
            norm=divnorm,
            show_plot=show_plots,
        )

    flat_ham_ref = _log10_abs(ham_ref_masked[mask_valid_core], eps=LOG_EPS)
    flat_ham_pred = _log10_abs(ham_pred_masked[mask_valid_core], eps=LOG_EPS)
    flat_mom_ref = _log10_abs(mom_ref_masked[mask_valid_core], eps=LOG_EPS)
    flat_mom_pred = _log10_abs(mom_pred_masked[mask_valid_core], eps=LOG_EPS)

    _save_single_distribution_panel(
        flat_ham_ref,
        flat_ham_pred,
        panel_title=r"$|\mathcal{H}|$",
        x_label=r"$\log_{10}|\mathcal{H}|$",
        output_stem=f"{level_name}_constraint_distribution_ham",
        output_dir=output_dir,
        fig_formats=fig_formats,
        face_color=DIST_HAM_AX_FACE_COLOR,
        show_plot=show_plots,
        bins=DIST_BINS,
        smooth_window=DIST_SMOOTH_WINDOW,
    )

    _save_single_distribution_panel(
        flat_mom_ref,
        flat_mom_pred,
        panel_title=r"$|\mathcal{M}|$",
        x_label=r"$\log_{10}|\mathcal{M}|$",
        output_stem=f"{level_name}_constraint_distribution_mom",
        output_dir=output_dir,
        fig_formats=fig_formats,
        face_color=DIST_MOM_AX_FACE_COLOR,
        show_plot=show_plots,
        bins=DIST_BINS,
        smooth_window=DIST_SMOOTH_WINDOW,
    )


# ============================================================
# Plot / CSV diagnostics
# ============================================================

def _save_constraint_slice_triptych(
        save_path: str,
        title: str,
        left: np.ndarray,
        mid: np.ndarray,
        right: np.ndarray,
        cmap_left: str,
        cmap_mid: str,
        cmap_right: str,
        eps: float = 1e-30,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title)

    left_m = np.ma.masked_invalid(left)
    mid_m = np.ma.masked_invalid(mid)
    right_m = np.ma.masked_invalid(right)

    im0 = axes[0].imshow(np.ma.log10(np.ma.abs(left_m) + eps), cmap=cmap_left)
    axes[0].set_title("orig")
    plt.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(np.ma.log10(np.ma.abs(mid_m) + eps), cmap=cmap_mid)
    axes[1].set_title("pred")
    plt.colorbar(im1, ax=axes[1], shrink=0.8)

    r = np.asarray(right_m.filled(np.nan))
    rabs = np.abs(r)
    rabs = rabs[np.isfinite(rabs)]
    vmax = float(np.percentile(rabs, 99.0)) if rabs.size else 1.0
    vmax = max(vmax, 1e-30)

    im2 = axes[2].imshow(right_m, cmap=cmap_right, vmin=-vmax, vmax=vmax)
    axes[2].set_title("pred - orig")
    plt.colorbar(im2, ax=axes[2], shrink=0.8)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _save_histograms(save_path: str, ham_o_flat: np.ndarray, ham_p_flat: np.ndarray,
                     mom_o_flat: np.ndarray, mom_p_flat: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    nbins = int(HIST_NUM_BINS)

    for ax, orig, pred, title, xlabel in [
        (axes[0], ham_o_flat, ham_p_flat, "Ham: log10(|Ham|)", "log10(|Ham|)"),
        (axes[1], mom_o_flat, mom_p_flat, "Mom: log10(||Mom||)", "log10(||Mom||)"),
    ]:
        all_values = np.concatenate([orig, pred])
        all_values = all_values[np.isfinite(all_values)]
        if all_values.size == 0:
            bins = np.linspace(-1.0, 1.0, nbins + 1)
        else:
            vmin = float(np.min(all_values))
            vmax = float(np.max(all_values))
            if vmax <= vmin:
                delta = 0.5 if vmin == 0.0 else max(1e-6, abs(vmin) * 1e-3)
                vmin -= delta
                vmax += delta
            bins = np.linspace(vmin, vmax, nbins + 1)

        weights_o = np.ones_like(orig, dtype=np.float64) * (100.0 / max(1, len(orig)))
        weights_p = np.ones_like(pred, dtype=np.float64) * (100.0 / max(1, len(pred)))
        ax.hist(orig, bins=bins, weights=weights_o, alpha=0.35, label="orig")
        ax.hist(pred, bins=bins, weights=weights_p, alpha=0.35, label="pred")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("percentage (%)")
        ax.legend()

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_metrics_csv(path: str, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_float(value: object) -> str:
    """Format diagnostic numbers in a compact scientific notation."""
    try:
        x = float(value)
    except Exception:
        return str(value)
    return f"{x:.16e}"


def _write_constraint_summary_dat(path: str, rows: list[dict[str, object]]) -> None:
    """
    Write a human-readable constraint summary.

    This is easier to inspect than CSV and uses the convention:
      L1 = abs_mean
      L2 = l2_rms
    """
    if not rows:
        return

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            if i > 0:
                f.write("\n" + "=" * 72 + "\n\n")

            f.write(f"Level: {row.get('level', 'unknown')}\n")
            f.write("Constraint summary on masked core region\n")
            f.write("Convention:\n")
            f.write("  L1 = abs_mean\n")
            f.write("  L2 = l2_rms\n\n")

            f.write("[Original]\n")
            f.write(f"  Ham_L1 = {_fmt_float(row.get('ham_orig_abs_mean'))}\n")
            f.write(f"  Ham_L2 = {_fmt_float(row.get('ham_orig_l2_rms'))}\n")
            f.write(f"  Mom_L1 = {_fmt_float(row.get('mom_orig_abs_mean'))}\n")
            f.write(f"  Mom_L2 = {_fmt_float(row.get('mom_orig_l2_rms'))}\n\n")

            f.write("[Predicted]\n")
            f.write(f"  Ham_L1 = {_fmt_float(row.get('ham_pred_abs_mean'))}\n")
            f.write(f"  Ham_L2 = {_fmt_float(row.get('ham_pred_l2_rms'))}\n")
            f.write(f"  Mom_L1 = {_fmt_float(row.get('mom_pred_abs_mean'))}\n")
            f.write(f"  Mom_L2 = {_fmt_float(row.get('mom_pred_l2_rms'))}\n\n")

            f.write("[Ratios: pred / orig]\n")
            f.write(f"  Ham_L1_ratio = {_fmt_float(row.get('ham_ratio_abs_mean'))}\n")
            f.write(f"  Ham_L2_ratio = {_fmt_float(row.get('ham_ratio_l2_rms'))}\n")
            f.write(f"  Mom_L1_ratio = {_fmt_float(row.get('mom_ratio_abs_mean'))}\n")
            f.write(f"  Mom_L2_ratio = {_fmt_float(row.get('mom_ratio_l2_rms'))}\n\n")

            f.write("[Field change]\n")
            f.write(f"  Field_change_L2 = {_fmt_float(row.get('field_change_l2_rms'))}\n")
            f.write(f"  Field_change_abs_max = {_fmt_float(row.get('field_change_abs_max'))}\n\n")

            f.write("[Mask and metadata]\n")
            f.write(f"  variable_set = {row.get('variable_set')}\n")
            f.write(f"  num_channels = {row.get('num_channels')}\n")
            f.write(f"  ghost_width = {row.get('ghost_width')}\n")
            f.write(f"  repaired_hdf5 = {row.get('repaired_hdf5')}\n")
            f.write(f"  diagnostics_dir = {row.get('diagnostics_dir')}\n")
            f.write(f"  inference_mode = {row.get('inference_mode')}\n")
            f.write(f"  boxwise_batch_size = {row.get('boxwise_batch_size')}\n")
            f.write(f"  infer_res_scale = {row.get('infer_res_scale')}\n")
            f.write(f"  res_scale_module_count = {row.get('res_scale_module_count')}\n")
            f.write(f"  res_scale_before_unique = {row.get('res_scale_before_unique')}\n")
            f.write(f"  res_scale_after_unique = {row.get('res_scale_after_unique')}\n")
            f.write(f"  kept_count = {row.get('kept_count')}\n")
            f.write(f"  valid_count = {row.get('valid_count')}\n")
            f.write(f"  kept_fraction_of_valid = {_fmt_float(row.get('kept_fraction_of_valid'))}\n")

            if row.get("exact_valloop_written_boxes") is not None:
                f.write("\n[Exact native-val-loop write metadata]\n")
                f.write("This section records the native validation-loop-style center-box predictions captured and stitched into the repaired HDF5.\n")
                f.write(f"  Exact_counter = {row.get('exact_valloop_counter')}\n")
                f.write(f"  Exact_written_boxes = {row.get('exact_valloop_written_boxes')}\n")
                f.write(f"  Exact_total_boxes = {row.get('exact_valloop_total_boxes')}\n")
                f.write(f"  Exact_batch_size = {row.get('exact_valloop_batch_size')}\n")
                f.write(f"  Exact_val_batch_size = {row.get('exact_valloop_val_batch_size')}\n")
                f.write(f"  Exact_neighbor_forward_batch_size = {row.get('exact_valloop_neighbor_forward_batch_size')}\n")
                f.write(f"  Exact_iterative_enabled = {row.get('exact_valloop_iterative_enabled')}\n")
                f.write(f"  Exact_iterative_mode = {row.get('exact_valloop_iterative_mode')}\n")
                f.write(f"  Exact_iterative_blend = {row.get('exact_valloop_iterative_blend')}\n")
                f.write(f"  Exact_input_max_abs_diff = {_fmt_float(row.get('exact_valloop_input_max_abs_diff'))}\n")
                f.write(f"  Exact_input_max_diff_box = {row.get('exact_valloop_input_max_diff_box')}\n")
                f.write(f"  Reference_CSV_step = {row.get('exact_valloop_reference_csv_step')}\n")
                f.write(f"  Reference_CSV_Ham_L1 = {_fmt_float(row.get('exact_valloop_reference_csv_ham_l1'))}\n")
                f.write(f"  Reference_CSV_Ham_L2 = {_fmt_float(row.get('exact_valloop_reference_csv_ham_l2'))}\n")
                f.write(f"  Reference_CSV_Mom_L1 = {_fmt_float(row.get('exact_valloop_reference_csv_mom_l1'))}\n")
                f.write(f"  Reference_CSV_Mom_L2 = {_fmt_float(row.get('exact_valloop_reference_csv_mom_l2'))}\n")

            if row.get("box_ham_pred_l2_rms") is not None:
                f.write("\n[Training-style box-wise halo diagnostic]\n")
                f.write("This is closer to ham_mom_stats_train/val.csv than the full-volume diagnostic above.\n")
                f.write(f"  Box_Ham_L1_original = {_fmt_float(row.get('box_ham_orig_abs_mean'))}\n")
                f.write(f"  Box_Ham_L2_original = {_fmt_float(row.get('box_ham_orig_l2_rms'))}\n")
                f.write(f"  Box_Mom_L1_original = {_fmt_float(row.get('box_mom_orig_abs_mean'))}\n")
                f.write(f"  Box_Mom_L2_original = {_fmt_float(row.get('box_mom_orig_l2_rms'))}\n")
                f.write(f"  Box_Ham_L1_predicted = {_fmt_float(row.get('box_ham_pred_abs_mean'))}\n")
                f.write(f"  Box_Ham_L2_predicted = {_fmt_float(row.get('box_ham_pred_l2_rms'))}\n")
                f.write(f"  Box_Mom_L1_predicted = {_fmt_float(row.get('box_mom_pred_abs_mean'))}\n")
                f.write(f"  Box_Mom_L2_predicted = {_fmt_float(row.get('box_mom_pred_l2_rms'))}\n")
                f.write(f"  Box_Ham_L1_ratio = {_fmt_float(row.get('box_ham_ratio_abs_mean'))}\n")
                f.write(f"  Box_Ham_L2_ratio = {_fmt_float(row.get('box_ham_ratio_l2_rms'))}\n")
                f.write(f"  Box_Mom_L1_ratio = {_fmt_float(row.get('box_mom_ratio_abs_mean'))}\n")
                f.write(f"  Box_Mom_L2_ratio = {_fmt_float(row.get('box_mom_ratio_l2_rms'))}\n")
                f.write(f"  Boxwise_diagnostic_batch_size = {row.get('boxwise_diagnostic_batch_size')}\n")

            if row.get("interface_ham_pred_l2_rms") is not None:
                f.write("\n[Interface / interior diagnostic]\n")
                f.write("Interface means cells within INTERFACE_WIDTH cells of an internal box face.\n")
                f.write(f"  Interface_width = {row.get('interface_width')}\n")
                f.write(f"  Interface_count = {_fmt_float(row.get('interface_count'))}\n")
                f.write(f"  Interior_count = {_fmt_float(row.get('interior_count'))}\n")
                f.write("\n  [Interface only]\n")
                f.write(f"    Ham_L1_original = {_fmt_float(row.get('interface_ham_orig_abs_mean'))}\n")
                f.write(f"    Ham_L2_original = {_fmt_float(row.get('interface_ham_orig_l2_rms'))}\n")
                f.write(f"    Mom_L1_original = {_fmt_float(row.get('interface_mom_orig_abs_mean'))}\n")
                f.write(f"    Mom_L2_original = {_fmt_float(row.get('interface_mom_orig_l2_rms'))}\n")
                f.write(f"    Ham_L1_predicted = {_fmt_float(row.get('interface_ham_pred_abs_mean'))}\n")
                f.write(f"    Ham_L2_predicted = {_fmt_float(row.get('interface_ham_pred_l2_rms'))}\n")
                f.write(f"    Mom_L1_predicted = {_fmt_float(row.get('interface_mom_pred_abs_mean'))}\n")
                f.write(f"    Mom_L2_predicted = {_fmt_float(row.get('interface_mom_pred_l2_rms'))}\n")
                f.write(f"    Ham_L2_ratio = {_fmt_float(row.get('interface_ham_ratio_l2_rms'))}\n")
                f.write(f"    Mom_L2_ratio = {_fmt_float(row.get('interface_mom_ratio_l2_rms'))}\n")
                f.write("\n  [Interior only]\n")
                f.write(f"    Ham_L1_original = {_fmt_float(row.get('interior_ham_orig_abs_mean'))}\n")
                f.write(f"    Ham_L2_original = {_fmt_float(row.get('interior_ham_orig_l2_rms'))}\n")
                f.write(f"    Mom_L1_original = {_fmt_float(row.get('interior_mom_orig_abs_mean'))}\n")
                f.write(f"    Mom_L2_original = {_fmt_float(row.get('interior_mom_orig_l2_rms'))}\n")
                f.write(f"    Ham_L1_predicted = {_fmt_float(row.get('interior_ham_pred_abs_mean'))}\n")
                f.write(f"    Ham_L2_predicted = {_fmt_float(row.get('interior_ham_pred_l2_rms'))}\n")
                f.write(f"    Mom_L1_predicted = {_fmt_float(row.get('interior_mom_pred_abs_mean'))}\n")
                f.write(f"    Mom_L2_predicted = {_fmt_float(row.get('interior_mom_pred_l2_rms'))}\n")
                f.write(f"    Ham_L2_ratio = {_fmt_float(row.get('interior_ham_ratio_l2_rms'))}\n")
                f.write(f"    Mom_L2_ratio = {_fmt_float(row.get('interior_mom_ratio_l2_rms'))}\n")


# ============================================================
# Inference and post-processing
# ============================================================


def _normalize_inference_mode(mode: str) -> str:
    raw = str(mode).strip().lower().replace("-", "_")
    aliases = {
        "exact": "exact_valloop_write",
        "exact_val": "exact_valloop_write",
        "exact_valloop": "exact_valloop_write",
        "exact_val_loop": "exact_valloop_write",
        "native_exact": "exact_valloop_write",
        "native_val_loop_write": "exact_valloop_write",
        "box": "boxwise",
        "boxes": "boxwise",
        "box_wise": "boxwise",
        "tile": "boxwise",
        "tiled": "boxwise",
        "full": "full_volume",
        "volume": "full_volume",
        "fullvolume": "full_volume",
        "global": "full_volume",
    }
    out = aliases.get(raw, raw)
    if out not in {"exact_valloop_write", "boxwise", "full_volume"}:
        raise ValueError(
            f"Unsupported INFERENCE_MODE={mode!r}. Use 'exact_valloop_write', 'boxwise', or 'full_volume'."
        )
    return out


def _center_crop_5d(x: torch.Tensor, target_shape: Sequence[int]) -> torch.Tensor:
    """Center-crop a tensor with shape (B,C,X,Y,Z) to target spatial shape."""
    if x.dim() != 5:
        raise ValueError(f"Expected 5D tensor (B,C,X,Y,Z), got shape {tuple(x.shape)}")
    if len(target_shape) != 3:
        raise ValueError(f"target_shape must have length 3, got {target_shape!r}")

    tx, ty, tz = [int(v) for v in target_shape]
    nx, ny, nz = [int(v) for v in x.shape[2:5]]
    if tx > nx or ty > ny or tz > nz:
        raise ValueError(
            f"Cannot crop tensor spatial shape {(nx, ny, nz)} to larger target {(tx, ty, tz)}."
        )

    sx = (nx - tx) // 2
    sy = (ny - ty) // 2
    sz = (nz - tz) // 2
    return x[:, :, sx:sx + tx, sy:sy + ty, sz:sz + tz].contiguous()


def _parse_box_row(box) -> Tuple[int, int, int, int, int, int]:
    """Return (ilo,jlo,klo,ihi,jhi,khi) from a GRChombo box row."""
    if hasattr(box, "dtype") and box.dtype.names is not None:
        names = box.dtype.names
        # Common GRChombo naming used by h5py structured arrays.
        if all(name in names for name in ("lo_i", "lo_j", "lo_k", "hi_i", "hi_j", "hi_k")):
            return (
                int(np.array(box["lo_i"]).ravel()[0]),
                int(np.array(box["lo_j"]).ravel()[0]),
                int(np.array(box["lo_k"]).ravel()[0]),
                int(np.array(box["hi_i"]).ravel()[0]),
                int(np.array(box["hi_j"]).ravel()[0]),
                int(np.array(box["hi_k"]).ravel()[0]),
            )
        # Fallback for intvect-style names, if present.
        if all(name in names for name in ("lo", "hi")):
            lo = np.array(box["lo"]).ravel().astype(int).tolist()
            hi = np.array(box["hi"]).ravel().astype(int).tolist()
            if len(lo) >= 3 and len(hi) >= 3:
                return int(lo[0]), int(lo[1]), int(lo[2]), int(hi[0]), int(hi[1]), int(hi[2])

    vals = np.array(box).ravel().tolist()
    if len(vals) < 6:
        raise ValueError(f"Cannot parse box row with fewer than 6 entries: {box!r}")
    return tuple(int(v) for v in vals[:6])  # type: ignore[return-value]


def _box_to_volume_slices(
        box,
        volume_shape: Sequence[int],
        lo_np: np.ndarray,
) -> Tuple[slice, slice, slice]:
    """Convert an absolute GRChombo box to slices in the loaded ghost-free volume."""
    ilo, jlo, klo, ihi, jhi, khi = _parse_box_row(box)
    nx, ny, nz = [int(v) for v in volume_shape]
    lo = np.asarray(lo_np).ravel().astype(int)
    if lo.size < 3:
        raise ValueError(f"lo_np must contain at least 3 entries, got {lo_np!r}")
    xlo, ylo, zlo = int(lo[0]), int(lo[1]), int(lo[2])
    xhi, yhi, zhi = xlo + nx - 1, ylo + ny - 1, zlo + nz - 1

    ax0 = max(ilo, xlo)
    ax1 = min(ihi, xhi)
    ay0 = max(jlo, ylo)
    ay1 = min(jhi, yhi)
    az0 = max(klo, zlo)
    az1 = min(khi, zhi)

    if ax0 > ax1 or ay0 > ay1 or az0 > az1:
        raise ValueError(
            f"Box {(ilo, jlo, klo, ihi, jhi, khi)} does not overlap loaded volume "
            f"absolute range {(xlo, ylo, zlo, xhi, yhi, zhi)}."
        )

    return (
        slice(ax0 - xlo, ax1 - xlo + 1),
        slice(ay0 - ylo, ay1 - ylo + 1),
        slice(az0 - zlo, az1 - zlo + 1),
    )


def _build_interface_interior_core_masks(
        box_positions: np.ndarray,
        lo_np: np.ndarray,
        volume_shape: Sequence[int],
        *,
        interface_width: int = 2,
        constraint_trim: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build core-aligned masks for internal box interfaces and interiors.

    The full-volume constraint arrays returned by _compute_constraints_full_volume
    are smaller than the raw volume by 2 cells on each side, because the
    fourth-order finite-difference operators use a radius-2 stencil.  Therefore
    these masks are returned already cropped by constraint_trim, so their shape
    matches Ham/Mom arrays and mask_valid_core.

    interface_core marks cells within interface_width cells of an INTERNAL
    GRChombo box face, i.e. a face with a neighboring box on the other side.
    It deliberately does not mark the outer global boundary unless there is an
    actual neighboring box there.

    interior_core marks covered cells that are not in interface_core.
    """
    volume_shape = tuple(int(v) for v in volume_shape)
    if len(volume_shape) != 3:
        raise ValueError(f"volume_shape must have length 3, got {volume_shape}")

    width = int(interface_width)
    if width <= 0:
        raise ValueError(f"interface_width must be positive, got {interface_width}")

    trim = int(constraint_trim)
    if trim < 0:
        raise ValueError(f"constraint_trim must be non-negative, got {constraint_trim}")

    interface_full = np.zeros(volume_shape, dtype=bool)
    covered_full = np.zeros(volume_shape, dtype=bool)
    neighbor_map = _build_neighbor_index_map_from_box_positions(box_positions)

    for idx, b in enumerate(box_positions):
        sx, sy, sz = _box_to_volume_slices(b, volume_shape, lo_np)
        nx = int(sx.stop - sx.start)
        ny = int(sy.stop - sy.start)
        nz = int(sz.stop - sz.start)
        local = np.zeros((nx, ny, nz), dtype=bool)
        neigh = neighbor_map.get(int(idx), {})

        wx = min(width, nx)
        wy = min(width, ny)
        wz = min(width, nz)

        # Mark only internal box joins.
        if neigh.get("xm") is not None:
            local[:wx, :, :] = True
        if neigh.get("xp") is not None:
            local[-wx:, :, :] = True
        if neigh.get("ym") is not None:
            local[:, :wy, :] = True
        if neigh.get("yp") is not None:
            local[:, -wy:, :] = True
        if neigh.get("zm") is not None:
            local[:, :, :wz] = True
        if neigh.get("zp") is not None:
            local[:, :, -wz:] = True

        interface_full[sx, sy, sz] |= local
        covered_full[sx, sy, sz] = True

    if trim == 0:
        interface_core = interface_full
        covered_core = covered_full
    else:
        if any(v <= 2 * trim for v in volume_shape):
            raise ValueError(
                f"Volume shape {volume_shape} is too small for constraint_trim={trim}."
            )
        sl = (slice(trim, -trim), slice(trim, -trim), slice(trim, -trim))
        interface_core = interface_full[sl]
        covered_core = covered_full[sl]

    interior_core = covered_core & (~interface_core)
    return interface_core.astype(bool, copy=False), interior_core.astype(bool, copy=False), covered_core.astype(bool, copy=False)


def _add_prefixed_metrics(
        row: dict[str, object],
        prefix: str,
        ham_o_m: dict[str, float],
        mom_o_m: dict[str, float],
        ham_p_m: dict[str, float],
        mom_p_m: dict[str, float],
) -> None:
    """Store Ham/Mom L1/L2/count metrics under a compact prefix."""
    row[f"{prefix}_count"] = ham_p_m.get("count")
    row[f"{prefix}_ham_orig_abs_mean"] = ham_o_m.get("abs_mean")
    row[f"{prefix}_ham_pred_abs_mean"] = ham_p_m.get("abs_mean")
    row[f"{prefix}_ham_ratio_abs_mean"] = _ratio(ham_p_m.get("abs_mean"), ham_o_m.get("abs_mean"))
    row[f"{prefix}_ham_orig_l2_rms"] = ham_o_m.get("l2_rms")
    row[f"{prefix}_ham_pred_l2_rms"] = ham_p_m.get("l2_rms")
    row[f"{prefix}_ham_ratio_l2_rms"] = _ratio(ham_p_m.get("l2_rms"), ham_o_m.get("l2_rms"))
    row[f"{prefix}_mom_orig_abs_mean"] = mom_o_m.get("abs_mean")
    row[f"{prefix}_mom_pred_abs_mean"] = mom_p_m.get("abs_mean")
    row[f"{prefix}_mom_ratio_abs_mean"] = _ratio(mom_p_m.get("abs_mean"), mom_o_m.get("abs_mean"))
    row[f"{prefix}_mom_orig_l2_rms"] = mom_o_m.get("l2_rms")
    row[f"{prefix}_mom_pred_l2_rms"] = mom_p_m.get("l2_rms")
    row[f"{prefix}_mom_ratio_l2_rms"] = _ratio(mom_p_m.get("l2_rms"), mom_o_m.get("l2_rms"))


def _print_prefixed_metrics(prefix: str, ham_o_m, mom_o_m, ham_p_m, mom_p_m) -> None:
    print(f"[{prefix}]")
    print(f"orig: Ham={ham_o_m}  Mom={mom_o_m}")
    print(f"pred: Ham={ham_p_m}  Mom={mom_p_m}")
    print(
        "ratios: "
        f"Ham_abs_mean={_ratio(ham_p_m['abs_mean'], ham_o_m['abs_mean']):.6g}, "
        f"Ham_l2={_ratio(ham_p_m['l2_rms'], ham_o_m['l2_rms']):.6g}, "
        f"Mom_abs_mean={_ratio(mom_p_m['abs_mean'], mom_o_m['abs_mean']):.6g}, "
        f"Mom_l2={_ratio(mom_p_m['l2_rms'], mom_o_m['l2_rms']):.6g}"
    )
    print()


def _apply_training_consistent_postprocess_batch(
        pred_b: torch.Tensor,
        ref_b: torch.Tensor,
        config: dict,
        device: torch.device,
        dtype: torch.dtype,
) -> torch.Tensor:
    """Batch version of the training-consistent postprocess."""
    train_channel_indices = _get_train_channel_indices(config)

    with torch.no_grad():
        out_b = apply_physical_postprocess(
            pred=pred_b.to(device=device, dtype=dtype),
            ref=ref_b.to(device=device, dtype=dtype),
            train_channel_indices=train_channel_indices,
            use_unit_det_projection=bool(config.get("use_unit_det_projection", False)),
            use_traceless_projection=bool(config.get("use_traceless_projection", False)),
            unit_det_h_channels=tuple(config.get("unit_det_h_channels", (1, 2, 3, 4, 5, 6))),
            traceless_A_channels=tuple(config.get("traceless_A_channels", (8, 9, 10, 11, 12, 13))),
            traceless_h_channels=tuple(config.get("traceless_h_channels", (1, 2, 3, 4, 5, 6))),
            det_eps=float(config.get("det_eps", 1e-12)),
            inv_eps=float(config.get("inv_eps", 1e-20)),
        )

    return out_b.detach()


def _predict_volume_boxwise(
        net: torch.nn.Module,
        orig_xyzc: np.ndarray,
        box_positions: np.ndarray,
        lo_np: np.ndarray,
        config: dict,
        device: torch.device,
        batch_size: int,
) -> np.ndarray:
    """Predict a full repaired volume by independent box-wise inference.

    This matches the training/validation convention: the network sees one
    physical HDF5 box at a time, not the entire level volume.
    """
    if orig_xyzc.ndim != 4:
        raise ValueError(f"Expected orig_xyzc (X,Y,Z,C), got {orig_xyzc.shape}")
    if box_positions is None or len(box_positions) == 0:
        raise ValueError("box_positions is empty; box-wise inference cannot proceed.")

    infer_dtype = _model_param_dtype(net)
    downsample = int(config.get("downsample", 1))
    batch_size = max(1, int(batch_size))
    num_channels = int(orig_xyzc.shape[-1])
    volume_shape = tuple(int(v) for v in orig_xyzc.shape[:3])

    pred_xyzc = orig_xyzc.copy()
    was_training = net.training
    net.eval()

    def _process_same_shape_batch(batch_boxes: Sequence[object]) -> None:
        ref_boxes = []
        slices = []
        shapes = []
        for b in batch_boxes:
            sx, sy, sz = _box_to_volume_slices(b, volume_shape, lo_np)
            block = orig_xyzc[sx, sy, sz, :num_channels]
            cxyz = np.transpose(block, (3, 0, 1, 2)).copy()
            ref_boxes.append(cxyz)
            slices.append((sx, sy, sz))
            shapes.append(tuple(int(v) for v in cxyz.shape[1:4]))

        if len(set(shapes)) != 1:
            # Cropped volumes can produce partial boxes at boundaries. Process them one by one.
            for b in batch_boxes:
                _process_same_shape_batch([b])
            return

        target_shape = shapes[0]
        ref_np = np.stack(ref_boxes, axis=0)
        ref_b = torch.from_numpy(ref_np).to(device=device, dtype=infer_dtype)

        if downsample > 1:
            x_b = ref_b[:, :, ::downsample, ::downsample, ::downsample].contiguous()
        else:
            x_b = ref_b

        with torch.no_grad():
            pred_raw_b, _ = net(x_b)
            pred_raw_b = _center_crop_5d(pred_raw_b, target_shape)

            if tuple(pred_raw_b.shape) != tuple(ref_b.shape):
                raise ValueError(
                    f"Predicted box batch shape {tuple(pred_raw_b.shape)} does not match "
                    f"reference shape {tuple(ref_b.shape)}. Check factor/downsample/config."
                )

            pred_post_b = _apply_training_consistent_postprocess_batch(
                pred_b=pred_raw_b,
                ref_b=ref_b,
                config=config,
                device=device,
                dtype=infer_dtype,
            )

        pred_np = pred_post_b.detach().cpu().numpy()
        for n, (sx, sy, sz) in enumerate(slices):
            pred_box = np.transpose(pred_np[n], (1, 2, 3, 0))
            pred_xyzc[sx, sy, sz, :num_channels] = pred_box

        del ref_b, x_b, pred_raw_b, pred_post_b
        if device.type == "cuda":
            torch.cuda.empty_cache()

    boxes = list(box_positions)
    for start in range(0, len(boxes), batch_size):
        _process_same_shape_batch(boxes[start:start + batch_size])

    if was_training:
        net.train()
    return pred_xyzc



def _build_neighbor_index_map_from_box_positions(
        box_positions: np.ndarray,
) -> dict[int, dict[str, Optional[int]]]:
    """Build the same 6-neighbor map used by training from box lower corners."""
    if box_positions is None or len(box_positions) == 0:
        return {}

    parsed = [_parse_box_row(b) for b in box_positions]
    pos_map: dict[tuple[int, int, int], int] = {}
    for idx, (ilo, jlo, klo, ihi, jhi, khi) in enumerate(parsed):
        pos_map[(int(ilo), int(jlo), int(klo))] = int(idx)

    neighbor_map: dict[int, dict[str, Optional[int]]] = {}
    for idx, (ilo, jlo, klo, ihi, jhi, khi) in enumerate(parsed):
        nx = int(ihi - ilo + 1)
        ny = int(jhi - jlo + 1)
        nz = int(khi - klo + 1)
        neighbor_map[int(idx)] = {
            "xp": pos_map.get((int(ilo + nx), int(jlo), int(klo))),
            "xm": pos_map.get((int(ilo - nx), int(jlo), int(klo))),
            "yp": pos_map.get((int(ilo), int(jlo + ny), int(klo))),
            "ym": pos_map.get((int(ilo), int(jlo - ny), int(klo))),
            "zp": pos_map.get((int(ilo), int(jlo), int(klo + nz))),
            "zm": pos_map.get((int(ilo), int(jlo), int(klo - nz))),
        }
    return neighbor_map


def _volume_to_box_tensor_and_masks(
        vol_xyzc: np.ndarray,
        keep_mask_full: np.ndarray,
        box_positions: np.ndarray,
        lo_np: np.ndarray,
        num_channels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut an XYZC full volume back into channel-first physical boxes."""
    if vol_xyzc.ndim != 4:
        raise ValueError(f"Expected vol_xyzc (X,Y,Z,C), got {vol_xyzc.shape}")
    if keep_mask_full.shape != vol_xyzc.shape[:3]:
        raise ValueError(
            f"keep_mask_full shape {keep_mask_full.shape} does not match volume shape {vol_xyzc.shape[:3]}"
        )

    volume_shape = tuple(int(v) for v in vol_xyzc.shape[:3])
    boxes: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    shapes: list[tuple[int, int, int]] = []

    for b in box_positions:
        sx, sy, sz = _box_to_volume_slices(b, volume_shape, lo_np)
        block = vol_xyzc[sx, sy, sz, :num_channels]
        mask = keep_mask_full[sx, sy, sz].astype(bool, copy=False)

        cxyz = np.transpose(block, (3, 0, 1, 2)).copy()
        boxes.append(cxyz)
        masks.append(mask.copy())
        shapes.append(tuple(int(v) for v in cxyz.shape[1:4]))

    if len(boxes) == 0:
        raise ValueError("No boxes were extracted for box-wise diagnostic.")

    unique_shapes = sorted(set(shapes))
    if len(unique_shapes) != 1:
        raise ValueError(
            "Training-style boxwise diagnostic currently expects all boxes to have "
            f"the same physical shape, but got {unique_shapes}. Disable crop ranges "
            "or handle partial crop boxes separately."
        )

    boxes_np = np.stack(boxes, axis=0)
    masks_np = np.stack(masks, axis=0)
    return torch.from_numpy(boxes_np), torch.from_numpy(masks_np).to(torch.bool)


def _extract_faces_from_box_cxyz(
        box_cxyz: torch.Tensor,
        ghost: int = 3,
) -> dict[str, torch.Tensor]:
    """Extract neighbor faces from one physical box in (C,X,Y,Z)."""
    if box_cxyz.dim() != 4:
        raise ValueError(f"Expected box_cxyz (C,X,Y,Z), got {tuple(box_cxyz.shape)}")
    g = int(ghost)
    return {
        "xm": box_cxyz[:, :g, :, :],
        "xp": box_cxyz[:, -g:, :, :],
        "ym": box_cxyz[:, :, :g, :],
        "yp": box_cxyz[:, :, -g:, :],
        "zm": box_cxyz[:, :, :, :g],
        "zp": box_cxyz[:, :, :, -g:],
    }


def _expand_indices_with_neighbors(
        idx_batch: Sequence[int],
        neighbor_map: dict[int, dict[str, Optional[int]]],
) -> list[int]:
    ext = set(int(i) for i in idx_batch)
    for i in idx_batch:
        for n in neighbor_map.get(int(i), {}).values():
            if n is not None:
                ext.add(int(n))
    return sorted(ext)


def _build_training_style_halo_patches(
        boxes_cxyz: torch.Tensor,
        center_indices: Sequence[int],
        neighbor_map: dict[int, dict[str, Optional[int]]],
        ghost: int,
        device: torch.device,
        dtype: torch.dtype,
) -> torch.Tensor:
    """Build 22^3 patches from 16^3 physical boxes using predicted neighbor faces."""
    g = int(ghost)
    center_indices = [int(i) for i in center_indices]
    ext_indices = _expand_indices_with_neighbors(center_indices, neighbor_map)

    ext_boxes = boxes_cxyz[ext_indices].to(device=device, dtype=dtype)
    idx_to_pos = {idx: pos for pos, idx in enumerate(ext_indices)}

    neighbor_faces: dict[int, dict[str, torch.Tensor]] = {}
    for idx in ext_indices:
        neighbor_faces[int(idx)] = _extract_faces_from_box_cxyz(ext_boxes[idx_to_pos[int(idx)]], ghost=g)

    patches: list[torch.Tensor] = []
    for idx in center_indices:
        center = ext_boxes[idx_to_pos[int(idx)]]
        if center.dim() != 4:
            raise ValueError(f"Expected center box (C,X,Y,Z), got {tuple(center.shape)}")
        _, nx, ny, nz = center.shape
        if not (nx == ny == nz):
            raise ValueError(f"Expected cubic physical box, got {(nx, ny, nz)}")

        patch = F.pad(
            center.unsqueeze(0),
            (g, g, g, g, g, g),
            mode="replicate",
        )[0]
        patch_size = int(nx + 2 * g)
        center_slice = slice(g, g + int(nx))

        neigh = neighbor_map.get(int(idx), {})
        xp = neigh.get("xp")
        xm = neigh.get("xm")
        yp = neigh.get("yp")
        ym = neigh.get("ym")
        zp = neigh.get("zp")
        zm = neigh.get("zm")

        if xp is not None and int(xp) in neighbor_faces:
            patch[:, g + nx:patch_size, center_slice, center_slice] = neighbor_faces[int(xp)]["xm"]
        if xm is not None and int(xm) in neighbor_faces:
            patch[:, 0:g, center_slice, center_slice] = neighbor_faces[int(xm)]["xp"]

        if yp is not None and int(yp) in neighbor_faces:
            patch[:, center_slice, g + ny:patch_size, center_slice] = neighbor_faces[int(yp)]["ym"]
        if ym is not None and int(ym) in neighbor_faces:
            patch[:, center_slice, 0:g, center_slice] = neighbor_faces[int(ym)]["yp"]

        if zp is not None and int(zp) in neighbor_faces:
            patch[:, center_slice, center_slice, g + nz:patch_size] = neighbor_faces[int(zp)]["zm"]
        if zm is not None and int(zm) in neighbor_faces:
            patch[:, center_slice, center_slice, 0:g] = neighbor_faces[int(zm)]["zp"]

        patches.append(patch)

    return torch.stack(patches, dim=0)


def _init_stat_accumulator() -> dict[str, float]:
    return {
        "cnt": 0.0,
        "sum_abs": 0.0,
        "sum_sq": 0.0,
        "abs_max": float("-inf"),
    }


def _update_stat_accumulator(acc: dict[str, float], values: torch.Tensor) -> None:
    if values.numel() == 0:
        return
    a = torch.abs(values.detach().double()).reshape(-1)
    acc["cnt"] += float(a.numel())
    acc["sum_abs"] += float(torch.sum(a).item())
    acc["sum_sq"] += float(torch.sum(a * a).item())
    acc["abs_max"] = max(acc["abs_max"], float(torch.max(a).item()))


def _finalize_stat_accumulator(acc: dict[str, float]) -> dict[str, float]:
    cnt = float(acc["cnt"])
    if cnt <= 0:
        return {
            "count": 0.0,
            "abs_mean": float("nan"),
            "l2_rms": float("nan"),
            "abs_max": float("nan"),
        }
    return {
        "count": cnt,
        "abs_mean": float(acc["sum_abs"] / cnt),
        "l2_rms": float(np.sqrt(acc["sum_sq"] / cnt)),
        "abs_max": float(acc["abs_max"]),
    }


def _compute_constraints_training_style_boxwise(
        vol_xyzc: np.ndarray,
        keep_mask_full: np.ndarray,
        box_positions: np.ndarray,
        lo_np: np.ndarray,
        oneoverdx: float,
        device: torch.device,
        variable_set: str,
        num_channels: int,
        scalar_mass: float,
        G_Newton: float,
        ghost: int = 3,
        batch_size: int = 32,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute training-style box-wise halo constraint diagnostics.

    This mirrors the training/validation CSV diagnostic more closely than the
    stitched full-volume diagnostic:
      1. cut repaired volume into physical HDF5 boxes;
      2. build 3-cell halos using neighboring predicted box faces;
      3. run the same 22^3 -> 16^3 constraint pipeline;
      4. aggregate only points selected by keep_mask_full.
    """
    boxes_cxyz, masks = _volume_to_box_tensor_and_masks(
        vol_xyzc=vol_xyzc,
        keep_mask_full=keep_mask_full,
        box_positions=box_positions,
        lo_np=lo_np,
        num_channels=int(num_channels),
    )
    neighbor_map = _build_neighbor_index_map_from_box_positions(box_positions)

    ham_acc = _init_stat_accumulator()
    mom_acc = _init_stat_accumulator()

    n_boxes = int(boxes_cxyz.shape[0])
    bs = max(1, int(batch_size))
    dtype = torch.double

    for start in range(0, n_boxes, bs):
        idx_batch = list(range(start, min(start + bs, n_boxes)))
        patches = _build_training_style_halo_patches(
            boxes_cxyz=boxes_cxyz,
            center_indices=idx_batch,
            neighbor_map=neighbor_map,
            ghost=int(ghost),
            device=device,
            dtype=dtype,
        )

        ham_b, mom_b = compute_constraints_physical_region(
            patches,
            oneoverdx=float(oneoverdx),
            precision=torch.float64,
            compute_device=device,
            return_device=device,
            variable_set=variable_set,
            G_Newton=float(G_Newton),
            scalar_mass=float(scalar_mass),
        )

        mask_b = masks[idx_batch].to(device=device, dtype=torch.bool)
        ham_vals = ham_b[mask_b]
        if mom_b.dim() == ham_b.dim() + 1:
            mom_mag = torch.linalg.norm(mom_b, dim=-1)
        else:
            mom_mag = mom_b
        mom_vals = mom_mag[mask_b]

        _update_stat_accumulator(ham_acc, ham_vals)
        _update_stat_accumulator(mom_acc, mom_vals)

        del patches, ham_b, mom_b, mask_b, ham_vals, mom_vals
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return _finalize_stat_accumulator(ham_acc), _finalize_stat_accumulator(mom_acc)



def _predict_volume_whole(net: torch.nn.Module, vol_cxyz: torch.Tensor, device: torch.device) -> torch.Tensor:
    if vol_cxyz.dim() != 4:
        raise ValueError(f"Expected vol_cxyz (C,X,Y,Z), got {tuple(vol_cxyz.shape)}")

    infer_dtype = _model_param_dtype(net)
    was_training = net.training
    net.eval()

    with torch.no_grad():
        x = vol_cxyz.unsqueeze(0).to(device=device, dtype=infer_dtype)
        y_pred, _ = net(x)
        y = y_pred[0].detach().cpu()

    if was_training:
        net.train()
    return y


def _get_train_channel_indices(config: dict) -> Optional[list[int]]:
    if not bool(config.get("enable_train_selected_vars", False)):
        return None
    raw = config.get("train_variable_channel_indices", None)
    if raw is None:
        return None
    return [int(v) for v in raw]


def _apply_training_consistent_postprocess(
        pred_cxyz: torch.Tensor,
        ref_cxyz: torch.Tensor,
        config: dict,
        device: torch.device,
        dtype: torch.dtype,
) -> torch.Tensor:
    """Apply selected-channel clamp and algebraic projections in training-consistent order."""
    train_channel_indices = _get_train_channel_indices(config)

    pred_b = pred_cxyz.unsqueeze(0).to(device=device, dtype=dtype)
    ref_b = ref_cxyz.unsqueeze(0).to(device=device, dtype=dtype)

    with torch.no_grad():
        out_b = apply_physical_postprocess(
            pred=pred_b,
            ref=ref_b,
            train_channel_indices=train_channel_indices,
            use_unit_det_projection=bool(config.get("use_unit_det_projection", False)),
            use_traceless_projection=bool(config.get("use_traceless_projection", False)),
            unit_det_h_channels=tuple(config.get("unit_det_h_channels", (1, 2, 3, 4, 5, 6))),
            traceless_A_channels=tuple(config.get("traceless_A_channels", (8, 9, 10, 11, 12, 13))),
            traceless_h_channels=tuple(config.get("traceless_h_channels", (1, 2, 3, 4, 5, 6))),
            det_eps=float(config.get("det_eps", 1e-12)),
            inv_eps=float(config.get("inv_eps", 1e-20)),
        )

    return out_b[0].detach().cpu()


def _as_int_or_none(value, *, name: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"", "none", "null", "nil"}:
            return None
    try:
        return int(value)
    except Exception as exc:
        raise ValueError(f"{name} must be int or None, got {value!r}") from exc


def _resolve_constraint_compute_device_for_native(config: dict, model_device: torch.device) -> Optional[str]:
    """Resolve and write back constraint device so native helpers cannot use unavailable CUDA."""
    cdev = config.get("constraint_compute_device", None)
    if isinstance(cdev, str) and cdev.lower().startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] constraint_compute_device requests CUDA but CUDA is unavailable; using CPU.")
        cdev = "cpu"
    if cdev is None and model_device.type != "cuda":
        cdev = "cpu"
    config["constraint_compute_device"] = cdev
    config["constraint_return_device"] = str(model_device)
    return cdev


def _infer_native_valloop_counter(config: dict, fallback: int = 0) -> int:
    """Choose the step counter used by native val_loop to set dynamic res_scale."""
    for k in ("__checkpoint_step", "checkpoint_step", "step", "global_step"):
        if k in config:
            try:
                return int(config[k])
            except Exception:
                pass
    return int(fallback)


def _read_reference_csv_row(path: str, step: int) -> Optional[dict[str, object]]:
    if not path:
        return None
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(p):
        return None
    try:
        import pandas as pd
        df = pd.read_csv(p)
        if "step" in df.columns and len(df) > 0:
            idx = (df["step"].astype(float) - float(step)).abs().idxmin()
            return dict(df.loc[idx])
    except Exception as exc:
        print(f"[WARN] Failed to read reference CSV {p}: {exc}")
    return None


def _predict_volume_exact_valloop_write(
        net: torch.nn.Module,
        *,
        hdf5_path: str,
        level_name: str,
        orig_xyzc: np.ndarray,
        box_positions: np.ndarray,
        lo_np: np.ndarray,
        dx_np: np.ndarray,
        config: dict,
        device: torch.device,
        variable_set: str,
        num_channels: int,
        x_range: Range1D,
        y_range: Range1D,
        z_range: Range1D,
) -> tuple[np.ndarray, dict[str, object]]:
    """Capture native-val-loop center-box predictions and stitch them to a repaired volume.

    This deliberately follows the same high-level input/batch/cache convention as
    NumRelSR.train.loop.val_loop.  It stores the exact center-box prediction
    y_val_pred_center used by that path, then writes those boxes into an XYZC
    full-volume array.  This is stronger than simply reimplementing an external
    box-wise loop, because it uses the native loader, native split convention,
    native iterative-state cache helpers, and native postprocess call pattern.

    Important: the native val_loop low Ham/Mom values are computed on halo
    patches in memory.  A globally stitched HDF5 may still have larger
    full-volume constraints.  This function lets us test that question directly.
    """
    if orig_xyzc.ndim != 4:
        raise ValueError(f"Expected orig_xyzc (X,Y,Z,C), got {orig_xyzc.shape}")
    if box_positions is None or len(box_positions) == 0:
        raise ValueError("box_positions is empty; exact_valloop_write cannot proceed.")

    hdf5_path = os.path.abspath(os.path.expanduser(hdf5_path))
    if not os.path.isfile(hdf5_path):
        raise FileNotFoundError(f"Exact-val-loop input HDF5 not found:\n{hdf5_path}")

    num_channels = int(num_channels)
    downsample = int(config.get("downsample", 1))
    batch_size = int(config.get("batch_size", BOXWISE_DIAGNOSTIC_BATCH_SIZE))
    val_batch_size = int(config.get("val_batch_size", batch_size))
    neighbor_forward_batch_size = int(config.get("neighbor_forward_batch_size", val_batch_size))
    config["neighbor_forward_batch_size"] = neighbor_forward_batch_size

    oneoverdx = float(1.0 / float(np.asarray(dx_np).ravel()[0]))
    config["oneoverdx"] = oneoverdx
    scalar_mass = float(config.get("scalar_mass", 1.0))
    G_Newton = float(config.get("G_Newton", 1.0))
    constraint_compute_device = _resolve_constraint_compute_device_for_native(config, device)

    filenamesX = [hdf5_path] if bool(EXACT_VALLOOP_FORCE_INPUT_HDF5) else [hdf5_path]

    print("[INFO] exact_valloop_write: loading native physical boxes...")
    data_loaded = load_training_data_with_masks(
        filenamesX,
        num_channels,
        sample_size=None,
        return_indices=True,
        return_box_to_h5=True,
        level_name=level_name,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
        variable_set=variable_set,
        config=config,
    )
    dataX, mask_valid, _mask_domain, sample_indices, box_to_h5 = data_loaded
    if int(dataX.dim()) != 5:
        raise ValueError(f"Expected native dataX shape (N,C,X,Y,Z), got {tuple(dataX.shape)}")
    if int(dataX.shape[1]) != num_channels:
        raise ValueError(
            f"Native dataX channel mismatch: dataX.shape[1]={int(dataX.shape[1])}, num_channels={num_channels}"
        )
    if int(dataX.shape[0]) != int(len(box_positions)):
        raise ValueError(
            f"Native dataX box count {int(dataX.shape[0])} != box_positions count {int(len(box_positions))}."
        )

    # Verify native loader order against the already loaded full volume.
    volume_shape = tuple(int(v) for v in orig_xyzc.shape[:3])
    max_abs_diff = 0.0
    max_diff_box = -1
    for bi, b in enumerate(box_positions):
        sx, sy, sz = _box_to_volume_slices(b, volume_shape, lo_np)
        block = orig_xyzc[sx, sy, sz, :num_channels]
        cxyz = np.transpose(block, (3, 0, 1, 2))
        native_box = dataX[bi].detach().cpu().numpy()
        d = float(np.max(np.abs(native_box.astype(np.float64) - cxyz.astype(np.float64))))
        if d > max_abs_diff:
            max_abs_diff = d
            max_diff_box = int(bi)
    print(
        f"[INFO] exact_valloop_write input check: max|native_box - sliced_volume_box| = "
        f"{max_abs_diff:.16e} at box {max_diff_box}"
    )

    neighbor_map = build_neighbor_map_from_hdf5_paths(
        filenamesX,
        level_name=level_name,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
        expected_boxes=int(dataX.shape[0]),
        variable_set=variable_set,
    )
    if neighbor_map is None:
        raise RuntimeError("Failed to build native neighbor_map from HDF5 positions.")
    print(f"[INFO] exact_valloop_write: neighbor_map entries = {len(neighbor_map)}")

    # Build a native validation loader.  True constraints are only needed to
    # reproduce exactly the same batch tuple structure used by val_loop.
    if bool(EXACT_VALLOOP_BUILD_TRUE_CONSTRAINTS):
        print("[INFO] exact_valloop_write: computing true constraints for native loader...")
        ham_true_all, mom_true_all = compute_true_constraints(
            dataX=dataX,
            oneoverdx=oneoverdx,
            device=device,
            batch_size=batch_size,
            constraint_compute_device=constraint_compute_device,
            neighbor_map=neighbor_map,
            hdf5_paths=filenamesX,
            level_name=level_name,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            variable_set=variable_set,
            scalar_mass=scalar_mass,
            G_Newton=G_Newton,
        )
    else:
        # Fallback for fast debugging; this is enough for index/batch order but
        # less close to the native val_loop tuple structure.
        n = int(dataX.shape[0])
        box_n = int(dataX.shape[2])
        ham_true_all = torch.zeros((n, box_n, box_n, box_n), dtype=torch.double)
        mom_true_all = torch.zeros((n, box_n, box_n, box_n, 3), dtype=torch.double)

    ham_true_log_all = torch.log10(torch.abs(ham_true_all).double() + 1e-30)
    mom_true_log_all = torch.log10(torch.linalg.norm(mom_true_all, dim=-1).double() + 1e-30)
    global_indices = torch.as_tensor(sample_indices, dtype=torch.long)

    train_ratio = float(config.get("train_ratio", 1.0))
    train_loader, val_loader = split_dataset_with_constraints_and_masks(
        dataX,
        ham_true_all,
        mom_true_all,
        mask_valid,
        train_ratio,
        batch_size,
        seed=int(config.get("seed", 3)),
        indices=global_indices,
        ham_true_log=ham_true_log_all,
        mom_true_log=mom_true_log_all,
        group_ids=box_to_h5,
        include_data=False,
        val_batch_size=val_batch_size,
        num_workers=int(config.get("num_workers", 0)),
        pin_memory=bool(config.get("pin_memory", False)),
        persistent_workers=config.get("persistent_workers", None),
        distributed=False,
        rank=0,
        world_size=1,
    )
    print(f"[INFO] exact_valloop_write: train batches = {len(train_loader)}, val batches = {len(val_loader)}")

    repro_counter = _infer_native_valloop_counter(config, fallback=0)
    # The training loop updates res_scale at the beginning of val_loop.  We have
    # already set INFER_RES_SCALE globally, but calling the same setter here
    # keeps the exact-val write explicit and auditable.
    _set_model_res_scale(net, INFER_RES_SCALE, require_modules=False)

    iterative_state_cache, iterative_state_read_cache, iterative_state_write_cache, iterative_state_mode = (
        _native_prepare_iterative_state_caches(config, "val")
    )
    iterative_state_blend = float(config.get("iterative_neighbor_update_blend", 1.0))
    cache_on_cpu = bool(config.get("iterative_neighbor_cache_on_cpu", True))
    print(
        f"[INFO] exact_valloop_write: iterative cache enabled={iterative_state_cache is not None}, "
        f"mode={iterative_state_mode}, blend={iterative_state_blend}, cache_on_cpu={cache_on_cpu}"
    )

    pred_boxes = torch.empty_like(dataX, dtype=torch.double, device="cpu")
    written = torch.zeros((int(dataX.shape[0]),), dtype=torch.bool)
    infer_dtype = _model_param_dtype(net)
    was_training = net.training
    net.eval()

    with torch.no_grad():
        for batch_i, batch in enumerate(val_loader):
            if not isinstance(batch, (tuple, list)) or len(batch) < 1:
                raise ValueError(f"Unexpected val_loader batch at batch_i={batch_i}: {type(batch).__name__}")
            idx_batch = batch[0]
            idx_list = [int(i) for i in idx_batch.detach().cpu().view(-1).tolist()]
            idx_set = set(idx_list)
            ext_indices, _idx_to_pos = _native_expand_indices(idx_list, neighbor_map)
            neighbor_indices = [i for i in ext_indices if i not in idx_set]

            y_center = _native_fetch_many_with_state_cache(
                dataX,
                idx_list,
                device=device,
                dtype=torch.double,
                state_cache=iterative_state_read_cache,
                blend=iterative_state_blend,
            )
            if downsample > 1:
                X_center = y_center[:, :, ::downsample, ::downsample, ::downsample].contiguous()
            else:
                X_center = y_center

            y_pred_center, _ = net(X_center.to(device=device, dtype=infer_dtype))
            target_shape = tuple(int(v) for v in y_center.shape[2:5])
            y_pred_center = _center_crop_5d(y_pred_center, target_shape)
            y_pred_center = apply_physical_postprocess(
                pred=y_pred_center,
                ref=y_center.to(device=device, dtype=infer_dtype),
                train_channel_indices=_get_train_channel_indices(config),
                use_unit_det_projection=bool(config.get("use_unit_det_projection", False)),
                use_traceless_projection=bool(config.get("use_traceless_projection", False)),
            )

            # This is the field used as val_loop's y_val_pred_center. Capture it.
            y_cpu = y_pred_center.detach().to(device="cpu", dtype=torch.double)
            for local, idx in enumerate(idx_list):
                pred_boxes[int(idx)] = y_cpu[local]
                written[int(idx)] = True

            _native_update_iterative_state_cache(
                iterative_state_write_cache,
                idx_list,
                y_pred_center,
                cache_on_cpu=cache_on_cpu,
            )

            # Reproduce native val_loop side effect for neighbor predictions/cache.
            if len(neighbor_indices) > 0:
                neigh_bs = max(1, int(config.get("neighbor_forward_batch_size", len(idx_list))))
                for s in range(0, len(neighbor_indices), neigh_bs):
                    chunk = neighbor_indices[s:s + neigh_bs]
                    y_neigh = _native_fetch_many_with_state_cache(
                        dataX,
                        chunk,
                        device=device,
                        dtype=torch.double,
                        state_cache=iterative_state_read_cache,
                        blend=iterative_state_blend,
                    )
                    if downsample > 1:
                        X_neigh = y_neigh[:, :, ::downsample, ::downsample, ::downsample].contiguous()
                    else:
                        X_neigh = y_neigh
                    y_pred_neigh, _ = net(X_neigh.to(device=device, dtype=infer_dtype))
                    neigh_target_shape = tuple(int(v) for v in y_neigh.shape[2:5])
                    y_pred_neigh = _center_crop_5d(y_pred_neigh, neigh_target_shape)
                    y_pred_neigh = apply_physical_postprocess(
                        pred=y_pred_neigh,
                        ref=y_neigh.to(device=device, dtype=infer_dtype),
                        train_channel_indices=_get_train_channel_indices(config),
                        use_unit_det_projection=bool(config.get("use_unit_det_projection", False)),
                        use_traceless_projection=bool(config.get("use_traceless_projection", False)),
                    )
                    _native_update_iterative_state_cache(
                        iterative_state_write_cache,
                        chunk,
                        y_pred_neigh,
                        cache_on_cpu=cache_on_cpu,
                    )
                    del y_neigh, X_neigh, y_pred_neigh

            del y_center, X_center, y_pred_center, y_cpu
            if device.type == "cuda":
                torch.cuda.empty_cache()

    _native_finalize_iterative_state_caches(
        iterative_state_cache,
        iterative_state_write_cache,
        mode=iterative_state_mode,
    )

    if was_training:
        net.train()

    missing = torch.nonzero(~written, as_tuple=False).view(-1).tolist()
    if missing:
        raise RuntimeError(f"exact_valloop_write did not write {len(missing)} boxes. First missing: {missing[:20]}")

    pred_xyzc = orig_xyzc.copy()
    for idx in range(int(dataX.shape[0])):
        sx, sy, sz = _box_to_volume_slices(box_positions[idx], volume_shape, lo_np)
        pred_box_xyzc = np.transpose(pred_boxes[idx].numpy(), (1, 2, 3, 0))
        pred_xyzc[sx, sy, sz, :num_channels] = pred_box_xyzc

    ref_row = _read_reference_csv_row(EXACT_VALLOOP_REFERENCE_VAL_CSV, repro_counter)
    meta: dict[str, object] = {
        "exact_valloop_counter": repro_counter,
        "exact_valloop_written_boxes": int(written.sum().item()),
        "exact_valloop_total_boxes": int(dataX.shape[0]),
        "exact_valloop_batch_size": batch_size,
        "exact_valloop_val_batch_size": val_batch_size,
        "exact_valloop_neighbor_forward_batch_size": neighbor_forward_batch_size,
        "exact_valloop_iterative_enabled": iterative_state_cache is not None,
        "exact_valloop_iterative_mode": iterative_state_mode,
        "exact_valloop_iterative_blend": iterative_state_blend,
        "exact_valloop_input_max_abs_diff": max_abs_diff,
        "exact_valloop_input_max_diff_box": max_diff_box,
        "exact_valloop_reference_csv_step": None if ref_row is None else ref_row.get("step"),
        "exact_valloop_reference_csv_ham_l2": None if ref_row is None else ref_row.get("ham_l2_rms"),
        "exact_valloop_reference_csv_mom_l2": None if ref_row is None else ref_row.get("mom_l2_rms"),
        "exact_valloop_reference_csv_ham_l1": None if ref_row is None else ref_row.get("ham_abs_mean"),
        "exact_valloop_reference_csv_mom_l1": None if ref_row is None else ref_row.get("mom_abs_mean"),
    }
    print(
        f"[INFO] exact_valloop_write captured and stitched {meta['exact_valloop_written_boxes']}/"
        f"{meta['exact_valloop_total_boxes']} boxes."
    )
    if ref_row is not None:
        print(
            "[INFO] exact_valloop_write reference CSV closest row: "
            f"step={ref_row.get('step')}, Ham_L2={ref_row.get('ham_l2_rms')}, Mom_L2={ref_row.get('mom_l2_rms')}"
        )

    return pred_xyzc, meta


def repair_one_hdf5(
        input_hdf5: str,
        output_hdf5: Optional[str],
        model_pth: str,
        config_path: Optional[str],
        levels: Iterable[int],
        device: str,
        ghost_width: Optional[int],
        x_range: Range1D,
        y_range: Range1D,
        z_range: Range1D,
        write_back: bool,
        diagnostics_dir: str,
) -> None:
    input_hdf5 = os.path.abspath(os.path.expanduser(input_hdf5))
    diagnostics_dir = os.path.abspath(os.path.expanduser(diagnostics_dir))
    os.makedirs(diagnostics_dir, exist_ok=True)

    if output_hdf5 is None:
        in_base = os.path.basename(input_hdf5)
        if in_base.endswith(".3d.hdf5"):
            out_base = in_base[:-len(".3d.hdf5")] + ".repaired.3d.hdf5"
        elif in_base.endswith(".hdf5"):
            out_base = in_base[:-len(".hdf5")] + ".repaired.hdf5"
        else:
            out_base = in_base + ".repaired.hdf5"
        output_hdf5 = os.path.join(diagnostics_dir, out_base)
    else:
        output_hdf5 = os.path.abspath(os.path.expanduser(output_hdf5))

    if not os.path.isfile(input_hdf5):
        raise FileNotFoundError(f"INPUT_HDF5 not found:\n{input_hdf5}")

    if os.path.abspath(input_hdf5) == os.path.abspath(output_hdf5):
        print("[WARN] OUTPUT_HDF5 equals INPUT_HDF5. The original file will be modified in place.")
    else:
        os.makedirs(os.path.dirname(output_hdf5), exist_ok=True)
        if os.path.exists(output_hdf5) and OVERWRITE_OUTPUT:
            os.remove(output_hdf5)
        if not os.path.exists(output_hdf5):
            shutil.copy2(input_hdf5, output_hdf5)

    dev = _safe_device(device)
    net, config = _load_model_from_best_pth(model_pth, config_path, dev)

    # Restore dynamic training-time residual-block scale before inference.
    res_scale_info = _set_model_res_scale(
        net,
        INFER_RES_SCALE,
        require_modules=bool(REQUIRE_RES_SCALE_MODULES),
    )

    infer_dtype = _model_param_dtype(net)

    downsample = int(config.get("downsample", 1))
    scalar_mass = float(config.get("scalar_mass", 1.0))
    G_Newton = float(config.get("G_Newton", 1.0))

    print("=" * 100)
    print("Single HDF5 repair configuration")
    print("=" * 100)
    print(f"AIXNR_ROOT   : {AIXNR_ROOT}")
    print(f"MODEL_PTH    : {os.path.abspath(os.path.expanduser(model_pth))}")
    print(f"INPUT_HDF5   : {input_hdf5}")
    print(f"OUTPUT_HDF5  : {output_hdf5}")
    print(f"LEVELS       : {list(levels)}")
    print(f"DEVICE       : {dev}")
    print(f"MODEL_DTYPE  : {infer_dtype}")
    print(f"DOWNSAMPLE   : {downsample}")
    print(f"DIAGNOSTICS  : {diagnostics_dir}")
    print(f"FIG_FORMATS  : {FIG_FORMATS}")
    print(f"WRITE_BACK   : {write_back}")
    print(f"INFER_MODE   : {_normalize_inference_mode(INFERENCE_MODE)}")
    print(f"BOX_BATCH    : {BOXWISE_BATCH_SIZE}")
    print(f"INFER_RES_SCALE : {INFER_RES_SCALE}")
    print(f"RES_SCALE_MODULES : {res_scale_info.get('module_count')}")
    print(f"RES_SCALE_BEFORE  : {res_scale_info.get('before_unique')}")
    print(f"RES_SCALE_AFTER   : {res_scale_info.get('after_unique')}")
    print(f"BOXWISE_DIAGNOSTIC: {ENABLE_TRAINING_STYLE_BOXWISE_DIAGNOSTIC}")
    print("=" * 100)

    metrics_rows: list[dict[str, object]] = []

    with h5py.File(output_hdf5, "r+") as f:
        for level in levels:
            level_name = f"level_{int(level)}"
            if level_name not in f:
                raise KeyError(f"Level {level_name} not found in {output_hdf5}")

            lev = f[level_name]
            num_variables = int(lev["data_attributes"].attrs["comps"])
            variable_set, num_channels = _infer_variable_set_and_channels(config, num_variables)

            if num_variables < num_channels:
                raise ValueError(
                    f"{level_name} has only {num_variables} components, but {variable_set} requires {num_channels}."
                )

            g_file = _read_ghost_width(lev)
            g = int(g_file if ghost_width is None else ghost_width)

            volume_np, dx_np, lo_np, hi_np, box_positions = load_level_volume(
                output_hdf5,
                level_name=level_name,
                x_range=x_range,
                y_range=y_range,
                z_range=z_range,
                variable_set=variable_set,
            )

            oneoverdx = float(1.0 / float(np.asarray(dx_np).ravel()[0]))
            orig_xyzc = volume_np[..., :num_channels].copy()

            inference_mode = _normalize_inference_mode(INFERENCE_MODE)
            exact_valloop_meta: dict[str, object] = {}
            if inference_mode == "exact_valloop_write":
                pred_post_xyzc, exact_valloop_meta = _predict_volume_exact_valloop_write(
                    net=net,
                    hdf5_path=output_hdf5,
                    level_name=level_name,
                    orig_xyzc=orig_xyzc,
                    box_positions=box_positions,
                    lo_np=lo_np,
                    dx_np=dx_np,
                    config=config,
                    device=dev,
                    variable_set=variable_set,
                    num_channels=num_channels,
                    x_range=x_range,
                    y_range=y_range,
                    z_range=z_range,
                )
            elif inference_mode == "boxwise":
                pred_post_xyzc = _predict_volume_boxwise(
                    net=net,
                    orig_xyzc=orig_xyzc,
                    box_positions=box_positions,
                    lo_np=lo_np,
                    config=config,
                    device=dev,
                    batch_size=BOXWISE_BATCH_SIZE,
                )
            elif inference_mode == "full_volume":
                vol_cxyz = torch.from_numpy(orig_xyzc).permute(3, 0, 1, 2).contiguous()

                if downsample > 1:
                    vol_in = vol_cxyz[:, ::downsample, ::downsample, ::downsample].contiguous()
                else:
                    vol_in = vol_cxyz

                pred_raw_cxyz = _predict_volume_whole(net, vol_in, device=dev)
                pred_raw_cxyz = _center_crop_5d(pred_raw_cxyz.unsqueeze(0), tuple(vol_cxyz.shape[1:4]))[0]

                if tuple(pred_raw_cxyz.shape) != tuple(vol_cxyz.shape):
                    raise ValueError(
                        f"Predicted volume shape {tuple(pred_raw_cxyz.shape)} does not match target "
                        f"{tuple(vol_cxyz.shape)}. Check factor/downsample/config."
                    )

                pred_post_cxyz = _apply_training_consistent_postprocess(
                    pred_cxyz=pred_raw_cxyz,
                    ref_cxyz=vol_cxyz,
                    config=config,
                    device=dev,
                    dtype=infer_dtype,
                )

                pred_post_xyzc = pred_post_cxyz.permute(1, 2, 3, 0).contiguous().cpu().numpy()
            else:
                raise AssertionError(f"Unhandled inference_mode={inference_mode!r}")

            _, _, mask_valid_full = build_constraint_masks(
                box_positions,
                lo_np,
                hi_np,
                stencil_radius=2,
                x_range=x_range,
                y_range=y_range,
                z_range=z_range,
            )

            effective_keep_full, mask_info = build_hdf5_effective_keep_mask(
                orig_xyzc,
                mask_valid_full,
                config,
            )

            pred_final_xyzc = pred_post_xyzc.copy()
            if APPLY_HDF5_EFFECTIVE_MASK_TO_WRITE:
                pred_final_xyzc[~effective_keep_full, :num_channels] = orig_xyzc[~effective_keep_full, :num_channels]

            print(
                f"[INFO] {level_name}: variable_set={variable_set}, num_channels={num_channels}, "
                f"ghost_width={g}, volume={orig_xyzc.shape[:3]}, "
                f"inference_mode={_normalize_inference_mode(INFERENCE_MODE)}"
            )
            print(
                f"[INFO] {level_name}: effective_keep={mask_info['kept_count']}/{mask_info['valid_count']} "
                f"({mask_info['kept_fraction_of_valid']:.6f}), "
                f"use_percentile={mask_info['use_hdf5_percentile_mask']}, "
                f"use_range={mask_info['use_hdf5_range_mask']}"
            )
            print(f"[INFO] {level_name}: train_channel_indices={_get_train_channel_indices(config)}")
            print(
                f"[INFO] {level_name}: projections "
                f"unit_det={bool(config.get('use_unit_det_projection', False))}, "
                f"traceless={bool(config.get('use_traceless_projection', False))}"
            )

            # ---- Constraint diagnostics ----
            dev_c = dev if dev.type == "cuda" else torch.device("cpu")
            ham_o, mom_o = _compute_constraints_full_volume(
                orig_xyzc,
                oneoverdx,
                device=dev_c,
                variable_set=variable_set,
                scalar_mass=scalar_mass,
                G_Newton=G_Newton,
            )
            ham_p, mom_p = _compute_constraints_full_volume(
                pred_final_xyzc,
                oneoverdx,
                device=dev_c,
                variable_set=variable_set,
                scalar_mass=scalar_mass,
                G_Newton=G_Newton,
            )

            mask_valid_core = effective_keep_full[2:-2, 2:-2, 2:-2].astype(bool)

            ham_o_m = _masked_metrics(ham_o, mask_valid_core)
            mom_o_m = _masked_metrics(mom_o, mask_valid_core)
            ham_p_m = _masked_metrics(ham_p, mask_valid_core)
            mom_p_m = _masked_metrics(mom_p, mask_valid_core)
            field_m = _field_change_metrics(pred_final_xyzc, orig_xyzc, effective_keep_full)

            interface_metrics = None
            interior_metrics = None
            interface_count = None
            interior_count = None
            if ENABLE_INTERFACE_INTERIOR_DIAGNOSTIC:
                interface_core, interior_core, _covered_core = _build_interface_interior_core_masks(
                    box_positions=box_positions,
                    lo_np=lo_np,
                    volume_shape=orig_xyzc.shape[:3],
                    interface_width=int(INTERFACE_WIDTH),
                    constraint_trim=2,
                )
                if tuple(interface_core.shape) != tuple(mask_valid_core.shape):
                    raise ValueError(
                        f"interface_core shape {interface_core.shape} does not match mask_valid_core {mask_valid_core.shape}"
                    )
                interface_mask = mask_valid_core & interface_core
                interior_mask = mask_valid_core & interior_core
                interface_count = int(interface_mask.sum())
                interior_count = int(interior_mask.sum())

                interface_metrics = (
                    _masked_metrics(ham_o, interface_mask),
                    _masked_metrics(mom_o, interface_mask),
                    _masked_metrics(ham_p, interface_mask),
                    _masked_metrics(mom_p, interface_mask),
                )
                interior_metrics = (
                    _masked_metrics(ham_o, interior_mask),
                    _masked_metrics(mom_o, interior_mask),
                    _masked_metrics(ham_p, interior_mask),
                    _masked_metrics(mom_p, interior_mask),
                )

            box_ham_o_m = None
            box_mom_o_m = None
            box_ham_p_m = None
            box_mom_p_m = None
            if ENABLE_TRAINING_STYLE_BOXWISE_DIAGNOSTIC:
                print(f"[INFO] {level_name}: computing training-style box-wise halo diagnostic...")
                box_ham_o_m, box_mom_o_m = _compute_constraints_training_style_boxwise(
                    vol_xyzc=orig_xyzc,
                    keep_mask_full=effective_keep_full,
                    box_positions=box_positions,
                    lo_np=lo_np,
                    oneoverdx=oneoverdx,
                    device=dev_c,
                    variable_set=variable_set,
                    num_channels=num_channels,
                    scalar_mass=scalar_mass,
                    G_Newton=G_Newton,
                    ghost=3,
                    batch_size=BOXWISE_DIAGNOSTIC_BATCH_SIZE,
                )
                box_ham_p_m, box_mom_p_m = _compute_constraints_training_style_boxwise(
                    vol_xyzc=pred_final_xyzc,
                    keep_mask_full=effective_keep_full,
                    box_positions=box_positions,
                    lo_np=lo_np,
                    oneoverdx=oneoverdx,
                    device=dev_c,
                    variable_set=variable_set,
                    num_channels=num_channels,
                    scalar_mass=scalar_mass,
                    G_Newton=G_Newton,
                    ghost=3,
                    batch_size=BOXWISE_DIAGNOSTIC_BATCH_SIZE,
                )

            print(f"\n[CONSTRAINT_METRICS] {level_name} (effective masked core)")
            print(f"orig: Ham={ham_o_m}  Mom={mom_o_m}")
            print(f"pred: Ham={ham_p_m}  Mom={mom_p_m}")
            print(
                "ratios: "
                f"Ham_abs_mean={_ratio(ham_p_m['abs_mean'], ham_o_m['abs_mean']):.6g}, "
                f"Ham_l2={_ratio(ham_p_m['l2_rms'], ham_o_m['l2_rms']):.6g}, "
                f"Mom_abs_mean={_ratio(mom_p_m['abs_mean'], mom_o_m['abs_mean']):.6g}, "
                f"Mom_l2={_ratio(mom_p_m['l2_rms'], mom_o_m['l2_rms']):.6g}"
            )
            print(f"field_change: {field_m}\n")

            if interface_metrics is not None and interior_metrics is not None:
                print(
                    f"[INTERFACE_INTERIOR] {level_name}: "
                    f"width={INTERFACE_WIDTH}, interface_count={interface_count}, interior_count={interior_count}"
                )
                _print_prefixed_metrics(
                    f"INTERFACE_ONLY_METRICS {level_name}",
                    interface_metrics[0], interface_metrics[1], interface_metrics[2], interface_metrics[3],
                )
                _print_prefixed_metrics(
                    f"INTERIOR_ONLY_METRICS {level_name}",
                    interior_metrics[0], interior_metrics[1], interior_metrics[2], interior_metrics[3],
                )

            if box_ham_p_m is not None:
                print(f"[BOXWISE_HALO_METRICS] {level_name} (training-style diagnostic)")
                print(f"box-orig: Ham={box_ham_o_m}  Mom={box_mom_o_m}")
                print(f"box-pred: Ham={box_ham_p_m}  Mom={box_mom_p_m}")
                print(
                    "box-ratios: "
                    f"Ham_abs_mean={_ratio(box_ham_p_m['abs_mean'], box_ham_o_m['abs_mean']):.6g}, "
                    f"Ham_l2={_ratio(box_ham_p_m['l2_rms'], box_ham_o_m['l2_rms']):.6g}, "
                    f"Mom_abs_mean={_ratio(box_mom_p_m['abs_mean'], box_mom_o_m['abs_mean']):.6g}, "
                    f"Mom_l2={_ratio(box_mom_p_m['l2_rms'], box_mom_o_m['l2_rms']):.6g}"
                )
                print()

            metrics_rows.append({
                "level": level_name,
                "variable_set": variable_set,
                "num_channels": num_channels,
                "ghost_width": g,
                "repaired_hdf5": output_hdf5,
                "diagnostics_dir": diagnostics_dir,
                "inference_mode": _normalize_inference_mode(INFERENCE_MODE),
                "boxwise_batch_size": BOXWISE_BATCH_SIZE,
                **exact_valloop_meta,
                "infer_res_scale": res_scale_info.get("requested"),
                "res_scale_module_count": res_scale_info.get("module_count"),
                "res_scale_before_unique": res_scale_info.get("before_unique"),
                "res_scale_after_unique": res_scale_info.get("after_unique"),
                "boxwise_diagnostic_batch_size": BOXWISE_DIAGNOSTIC_BATCH_SIZE,
                "kept_count": mask_info["kept_count"],
                "valid_count": mask_info["valid_count"],
                "kept_fraction_of_valid": mask_info["kept_fraction_of_valid"],
                "ham_orig_abs_mean": ham_o_m["abs_mean"],
                "ham_pred_abs_mean": ham_p_m["abs_mean"],
                "ham_ratio_abs_mean": _ratio(ham_p_m["abs_mean"], ham_o_m["abs_mean"]),
                "ham_orig_l2_rms": ham_o_m["l2_rms"],
                "ham_pred_l2_rms": ham_p_m["l2_rms"],
                "ham_ratio_l2_rms": _ratio(ham_p_m["l2_rms"], ham_o_m["l2_rms"]),
                "mom_orig_abs_mean": mom_o_m["abs_mean"],
                "mom_pred_abs_mean": mom_p_m["abs_mean"],
                "mom_ratio_abs_mean": _ratio(mom_p_m["abs_mean"], mom_o_m["abs_mean"]),
                "mom_orig_l2_rms": mom_o_m["l2_rms"],
                "mom_pred_l2_rms": mom_p_m["l2_rms"],
                "mom_ratio_l2_rms": _ratio(mom_p_m["l2_rms"], mom_o_m["l2_rms"]),

                "interface_width": INTERFACE_WIDTH if interface_metrics is not None else None,
                "interface_count": interface_count,
                "interior_count": interior_count,
                "interface_ham_orig_abs_mean": None if interface_metrics is None else interface_metrics[0]["abs_mean"],
                "interface_ham_pred_abs_mean": None if interface_metrics is None else interface_metrics[2]["abs_mean"],
                "interface_ham_ratio_abs_mean": None if interface_metrics is None else _ratio(interface_metrics[2]["abs_mean"], interface_metrics[0]["abs_mean"]),
                "interface_ham_orig_l2_rms": None if interface_metrics is None else interface_metrics[0]["l2_rms"],
                "interface_ham_pred_l2_rms": None if interface_metrics is None else interface_metrics[2]["l2_rms"],
                "interface_ham_ratio_l2_rms": None if interface_metrics is None else _ratio(interface_metrics[2]["l2_rms"], interface_metrics[0]["l2_rms"]),
                "interface_mom_orig_abs_mean": None if interface_metrics is None else interface_metrics[1]["abs_mean"],
                "interface_mom_pred_abs_mean": None if interface_metrics is None else interface_metrics[3]["abs_mean"],
                "interface_mom_ratio_abs_mean": None if interface_metrics is None else _ratio(interface_metrics[3]["abs_mean"], interface_metrics[1]["abs_mean"]),
                "interface_mom_orig_l2_rms": None if interface_metrics is None else interface_metrics[1]["l2_rms"],
                "interface_mom_pred_l2_rms": None if interface_metrics is None else interface_metrics[3]["l2_rms"],
                "interface_mom_ratio_l2_rms": None if interface_metrics is None else _ratio(interface_metrics[3]["l2_rms"], interface_metrics[1]["l2_rms"]),
                "interior_ham_orig_abs_mean": None if interior_metrics is None else interior_metrics[0]["abs_mean"],
                "interior_ham_pred_abs_mean": None if interior_metrics is None else interior_metrics[2]["abs_mean"],
                "interior_ham_ratio_abs_mean": None if interior_metrics is None else _ratio(interior_metrics[2]["abs_mean"], interior_metrics[0]["abs_mean"]),
                "interior_ham_orig_l2_rms": None if interior_metrics is None else interior_metrics[0]["l2_rms"],
                "interior_ham_pred_l2_rms": None if interior_metrics is None else interior_metrics[2]["l2_rms"],
                "interior_ham_ratio_l2_rms": None if interior_metrics is None else _ratio(interior_metrics[2]["l2_rms"], interior_metrics[0]["l2_rms"]),
                "interior_mom_orig_abs_mean": None if interior_metrics is None else interior_metrics[1]["abs_mean"],
                "interior_mom_pred_abs_mean": None if interior_metrics is None else interior_metrics[3]["abs_mean"],
                "interior_mom_ratio_abs_mean": None if interior_metrics is None else _ratio(interior_metrics[3]["abs_mean"], interior_metrics[1]["abs_mean"]),
                "interior_mom_orig_l2_rms": None if interior_metrics is None else interior_metrics[1]["l2_rms"],
                "interior_mom_pred_l2_rms": None if interior_metrics is None else interior_metrics[3]["l2_rms"],
                "interior_mom_ratio_l2_rms": None if interior_metrics is None else _ratio(interior_metrics[3]["l2_rms"], interior_metrics[1]["l2_rms"]),

                "box_ham_orig_abs_mean": None if box_ham_o_m is None else box_ham_o_m["abs_mean"],
                "box_ham_pred_abs_mean": None if box_ham_p_m is None else box_ham_p_m["abs_mean"],
                "box_ham_ratio_abs_mean": None if box_ham_p_m is None else _ratio(box_ham_p_m["abs_mean"], box_ham_o_m["abs_mean"]),
                "box_ham_orig_l2_rms": None if box_ham_o_m is None else box_ham_o_m["l2_rms"],
                "box_ham_pred_l2_rms": None if box_ham_p_m is None else box_ham_p_m["l2_rms"],
                "box_ham_ratio_l2_rms": None if box_ham_p_m is None else _ratio(box_ham_p_m["l2_rms"], box_ham_o_m["l2_rms"]),
                "box_mom_orig_abs_mean": None if box_mom_o_m is None else box_mom_o_m["abs_mean"],
                "box_mom_pred_abs_mean": None if box_mom_p_m is None else box_mom_p_m["abs_mean"],
                "box_mom_ratio_abs_mean": None if box_mom_p_m is None else _ratio(box_mom_p_m["abs_mean"], box_mom_o_m["abs_mean"]),
                "box_mom_orig_l2_rms": None if box_mom_o_m is None else box_mom_o_m["l2_rms"],
                "box_mom_pred_l2_rms": None if box_mom_p_m is None else box_mom_p_m["l2_rms"],
                "box_mom_ratio_l2_rms": None if box_mom_p_m is None else _ratio(box_mom_p_m["l2_rms"], box_mom_o_m["l2_rms"]),

                "field_change_l2_rms": field_m["l2_rms"],
                "field_change_abs_max": field_m["abs_max"],
            })

            level_plot_dir = os.path.join(diagnostics_dir, level_name)
            _save_main_style_constraint_outputs(
                output_dir=level_plot_dir,
                level_name=level_name,
                ham_ref=ham_o,
                ham_pred=ham_p,
                mom_ref=mom_o,
                mom_pred=mom_p,
                mask_valid_core=mask_valid_core,
                fig_formats=list(FIG_FORMATS),
                show_plots=bool(SHOW_PLOTS),
                save_arrays_npz=bool(SAVE_CONSTRAINT_ARRAYS_NPZ),
            )

            if bool(write_back):
                _write_pred_to_level_hdf5(
                    lev,
                    pred_final_xyzc,
                    ghost_width=g,
                    x_range=x_range,
                    y_range=y_range,
                    z_range=z_range,
                    num_channels=num_channels,
                )
                print(f"[INFO] Wrote repaired prediction to: {output_hdf5} -> {level_name}")

    metrics_dat = os.path.join(diagnostics_dir, "constraint_summary.dat")
    _write_constraint_summary_dat(metrics_dat, metrics_rows)

    # Keep the CSV output as an optional machine-readable backup.
    metrics_csv = os.path.join(diagnostics_dir, "constraint_metrics.csv")
    _write_metrics_csv(metrics_csv, metrics_rows)

    print(f"[INFO] Saved diagnostics to: {diagnostics_dir}")
    print(f"[INFO] Saved readable constraint summary to: {metrics_dat}")
    print(f"[INFO] Saved machine-readable metrics CSV to: {metrics_csv}")


def main() -> None:
    repair_one_hdf5(
        input_hdf5=INPUT_HDF5,
        output_hdf5=OUTPUT_HDF5,
        model_pth=MODEL_PTH,
        config_path=CONFIG_PATH,
        levels=LEVELS,
        device=DEVICE,
        ghost_width=GHOST_WIDTH,
        x_range=X_RANGE,
        y_range=Y_RANGE,
        z_range=Z_RANGE,
        write_back=WRITE_BACK,
        diagnostics_dir=DIAGNOSTICS_DIR,
    )


if __name__ == "__main__":
    main()
