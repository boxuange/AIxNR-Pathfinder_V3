"""Backwards-compatible re-export of config helpers."""

import glob

from .config import load_config, copy_config_file


def _resolve_hdf5_paths(filenamesX):
    if isinstance(filenamesX, str):
        paths = sorted(glob.glob(filenamesX))
    else:
        paths = sorted(str(p) for p in filenamesX)
    return paths

__all__ = ["load_config", "copy_config_file", "_resolve_hdf5_paths"]