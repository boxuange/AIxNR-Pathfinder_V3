"""Dataset-based HDF5 loader for NumRelSR (A0 + A1).

A0: Use torch.utils.data.Dataset + (Distributed)Sampler so we never load all boxes into RAM.
A1: Cache per-HDF5-file full-volume arrays + constraint masks inside each DataLoader worker
    (i.e. per-process cache, safe for DDP).

This dataset also provides a `get_many(indices)` method so training loops can fetch
arbitrary global box indices for halo/neighbor expansion without materializing the whole dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Optional, Any

import numpy as np
import torch
from torch.utils.data import Dataset

from NumRelSR.utils.utils import _resolve_hdf5_paths
from NumRelSR.utils.hdf5_io import load_level_volume, build_constraint_masks


@dataclass(frozen=True)
class BoxRef:
    h5_i: int
    ilo: int
    jlo: int
    klo: int
    ihi: int
    jhi: int
    khi: int


class H5BoxDatasetWithMasks(Dataset):
    """Map-style dataset returning (y, mask_valid, mask_domain, idx, box_to_h5).

    y has shape (C, D, H, W), where C is inferred from the selected variable set:
      - C = 25 for GR / vacuum
      - C = 29 for boson star
    """

    def __init__(
            self,
            filenamesX: str | Sequence[str],
            *,
            level_name: str = "level_0",
            x_range=None,
            y_range=None,
            z_range=None,
            dtype: torch.dtype = torch.float64,
            stencil_radius: int = 2,
            variable_set: str | None = None,
    ) -> None:
        super().__init__()
        self.paths = _resolve_hdf5_paths(filenamesX)
        if not self.paths:
            raise FileNotFoundError(f"No HDF5 files matched {filenamesX!r}")

        self.level_name = level_name
        self.x_range = x_range
        self.y_range = y_range
        self.z_range = z_range
        self.dtype = dtype
        self.stencil_radius = int(stencil_radius)
        self.variable_set = variable_set

        # Build global index -> (file, box bounds) without storing full volumes.
        # NOTE: we do need per-file box_positions; load_level_volume returns volume too.
        # We immediately delete volume to keep init memory bounded.
        self.box_refs: list[BoxRef] = []
        self.positions: np.ndarray | None = None  # (N,6) for neighbor map
        self.box_size: int | None = None
        self.num_channels: int | None = None

        positions_list: list[np.ndarray] = []
        for h5_i, h5_path in enumerate(self.paths):
            volume, dx, lo, hi, box_positions = load_level_volume(
                h5_path,
                level_name=self.level_name,
                x_range=self.x_range,
                y_range=self.y_range,
                z_range=self.z_range,
                variable_set=self.variable_set,
            )

            if self.num_channels is None:
                self.num_channels = int(volume.shape[-1])

            del volume  # do not keep full volume in RAM during init

            if box_positions is None or box_positions.size == 0:
                continue

            # infer and validate box size
            ilo0, jlo0, klo0, ihi0, jhi0, khi0 = map(int, box_positions[0])
            nx_box = int(ihi0 - ilo0 + 1)
            ny_box = int(jhi0 - jlo0 + 1)
            nz_box = int(khi0 - klo0 + 1)
            if nx_box != ny_box or ny_box != nz_box:
                raise ValueError(
                    f"Non-cubic box sizes detected in {h5_path}: ({nx_box},{ny_box},{nz_box})."
                )
            if self.box_size is None:
                self.box_size = nx_box
            elif self.box_size != nx_box:
                raise ValueError(
                    f"Inconsistent box sizes across files: previous={self.box_size} current={nx_box} in {h5_path}."
                )

            positions_list.append(box_positions.astype(np.int64, copy=False))

            for b in box_positions:
                ilo, jlo, klo, ihi, jhi, khi = map(int, b)
                self.box_refs.append(BoxRef(h5_i, ilo, jlo, klo, ihi, jhi, khi))

        if not self.box_refs or self.box_size is None or self.num_channels is None:
            raise RuntimeError("No boxes were discovered from the provided HDF5 files.")

        self.positions = np.concatenate(positions_list, axis=0) if positions_list else None

        # ---- per-worker cache (created lazily in __getitem__) ----
        self._cache_h5_i: int | None = None
        self._cache_volume: np.ndarray | None = None            # (nx,ny,nz,C)
        self._cache_lo: Any = None
        self._cache_hi: Any = None
        self._cache_box_positions: np.ndarray | None = None
        self._cache_mask_valid_full: np.ndarray | None = None   # (nx,ny,nz) bool
        self._cache_mask_domain_full: np.ndarray | None = None  # (nx,ny,nz) bool

    @property
    def ndim(self) -> int:
        # Pretend to be a 5D tensor dataset: (N,C,D,H,W)
        return 5

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        bs = int(self.box_size)
        c = int(self.num_channels)
        return (len(self), c, bs, bs, bs)

    def __len__(self) -> int:
        return len(self.box_refs)

    def _ensure_file_cached(self, h5_i: int) -> None:
        if self._cache_h5_i == h5_i and self._cache_volume is not None:
            return

        h5_path = self.paths[h5_i]
        volume, dx, lo, hi, box_positions = load_level_volume(
            h5_path,
            level_name=self.level_name,
            x_range=self.x_range,
            y_range=self.y_range,
            z_range=self.z_range,
            variable_set=self.variable_set,
        )

        # Build masks once per file (A1)
        _, mask_domain_full, mask_valid_full = build_constraint_masks(
            box_positions,
            lo,
            hi,
            stencil_radius=self.stencil_radius,
            x_range=self.x_range,
            y_range=self.y_range,
            z_range=self.z_range,
        )

        self._cache_h5_i = h5_i
        self._cache_volume = volume
        self._cache_lo = lo
        self._cache_hi = hi
        self._cache_box_positions = box_positions
        self._cache_mask_valid_full = mask_valid_full
        self._cache_mask_domain_full = mask_domain_full

    def __getitem__(self, idx: int):
        ref = self.box_refs[int(idx)]
        self._ensure_file_cached(ref.h5_i)

        assert self._cache_volume is not None
        assert self._cache_mask_valid_full is not None
        assert self._cache_mask_domain_full is not None

        v = self._cache_volume
        ilo, jlo, klo, ihi, jhi, khi = ref.ilo, ref.jlo, ref.klo, ref.ihi, ref.jhi, ref.khi

        patch = v[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1, :]  # (D,H,W,C)
        y = np.transpose(patch, (3, 0, 1, 2))                       # (C,D,H,W)

        valid_box = self._cache_mask_valid_full[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1]
        domain_box = self._cache_mask_domain_full[ilo : ihi + 1, jlo : jhi + 1, klo : khi + 1]

        y_t = torch.from_numpy(np.ascontiguousarray(y)).to(dtype=self.dtype)
        valid_t = torch.from_numpy(np.ascontiguousarray(valid_box)).to(dtype=torch.bool)
        domain_t = torch.from_numpy(np.ascontiguousarray(domain_box)).to(dtype=torch.bool)

        return (
            y_t,
            valid_t,
            domain_t,
            torch.tensor(int(idx), dtype=torch.long),
            torch.tensor(int(ref.h5_i), dtype=torch.long),
        )

    def get_many(self, indices: Sequence[int]) -> torch.Tensor:
        """Fetch a batch of boxes by global indices as a single tensor (N,C,D,H,W)."""
        # Group by file for efficiency
        inds = [int(i) for i in indices]
        by_file: dict[int, list[int]] = {}
        for gi in inds:
            by_file.setdefault(self.box_refs[gi].h5_i, []).append(gi)

        out: list[torch.Tensor] = []
        for h5_i, gidxs in by_file.items():
            self._ensure_file_cached(h5_i)
            assert self._cache_volume is not None
            v = self._cache_volume
            for gi in gidxs:
                ref = self.box_refs[gi]
                patch = v[ref.ilo : ref.ihi + 1, ref.jlo : ref.jhi + 1, ref.klo : ref.khi + 1, :]
                y = np.transpose(patch, (3, 0, 1, 2))
                y_t = torch.from_numpy(np.ascontiguousarray(y)).to(dtype=self.dtype)
                out.append(y_t.unsqueeze(0))

        # Preserve the original order of `indices`
        # (out is in grouped order; rebuild order)
        tmp = {}
        k = 0
        for h5_i, gidxs in by_file.items():
            for gi in gidxs:
                tmp[gi] = out[k]
                k += 1
        ordered = [tmp[int(i)] for i in inds]
        return torch.cat(ordered, dim=0)