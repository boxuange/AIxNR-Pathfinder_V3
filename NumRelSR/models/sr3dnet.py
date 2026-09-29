"""3D residual-correction network for numerical-relativity data.

The important precision convention is:

* the convolutional correction network may run in ``model_dtype`` (typically
  float32 for performance);
* the reference NR state keeps the dtype supplied by the caller (typically
  float64);
* the learned correction is cast back to the reference dtype *before* the
  small residual is added.

For the current factor=1 boson-star correction problem this avoids rounding
an entire FP64 NR slice to FP32 merely to run the CNN, while still allowing
all expensive Conv3D/attention layers to use FP32.
"""

from __future__ import annotations

import torch
from torch import nn

from .rcab3d import RCAB3D
from .conv_same import Conv3dSame
from .mask import create_mask


class SuperResolution3DNet(nn.Module):
    def __init__(
            self,
            factor,
            scaling_factor,
            num_layers=2,
            hidden_channels=64,
            kernel_size=3,
            padding=None,  # kept for API compatibility
            padding_mode: str = "zeros",
            nonlinearity="relu",
            masking_percentage=0.1,
            mask_type="random",
            align_corners=True,
            norm_type=None,
            norm_num_groups=8,
            dtype=torch.float32,
            num_channels=25,
            input_channel_indices=None,
            output_channel_indices=None,
    ):
        super().__init__()

        self.points = 6
        self.power = 3

        # Three-layer channel model:
        #   full state       : all channels carried by the NR state / HDF5;
        #   network input    : the subset visible to the CNN;
        #   correction output: the subset that receives learned residuals.
        #
        # ``self.channels`` is kept as a backward-compatible alias for the
        # full-state channel count because older training/inference code uses it.
        self.full_channels = int(num_channels)
        self.channels = self.full_channels
        if self.full_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {self.full_channels}")

        def _validate_channel_subset(raw, *, name: str):
            if raw is None:
                return None
            idx = tuple(int(i) for i in raw)
            if len(idx) == 0:
                raise ValueError(f"{name} must be non-empty when provided")
            if len(set(idx)) != len(idx):
                raise ValueError(f"Duplicate {name} entries are not allowed: {idx}")
            bad = [i for i in idx if i < 0 or i >= self.full_channels]
            if bad:
                raise IndexError(
                    f"{name} contains out-of-range entries {bad} "
                    f"for num_channels={self.full_channels}"
                )
            return idx

        input_idx = _validate_channel_subset(
            input_channel_indices, name="input_channel_indices"
        )
        output_idx = _validate_channel_subset(
            output_channel_indices, name="output_channel_indices"
        )

        self.input_channel_indices = input_idx
        self.network_input_channels = (
            self.full_channels if input_idx is None else len(input_idx)
        )
        self.output_channel_indices = output_idx
        self.correction_channels = (
            self.full_channels if output_idx is None else len(output_idx)
        )

        # Keep channel selections as immutable Python tuples rather than registered
        # Tensor buffers.  DDP broadcasts registered buffers in-place before
        # forwards; when the same model is evaluated multiple times before a
        # GradNorm/autograd.grad pass, that can change the version counter of an
        # index tensor already saved by index_select/index_copy and make backward
        # fail.  These index lists are tiny, so materialising a fresh LongTensor
        # on the active device in each forward is both safe and negligible in cost.

        self.kernel_size = int(kernel_size)
        self.mask_type = str(mask_type)
        self.factor = int(factor)
        self.dtype = dtype

        if self.factor > 1:
            # pyinterpx is optional for factor=1 correction runs.
            try:
                from pyinterpx.Interpolation import interp
            except ImportError as exc:
                raise ImportError(
                    "pyinterpx is required only when factor > 1. "
                    f"Current factor={self.factor}."
                ) from exc

            self.interpolation = interp(
                num_points=self.points,
                max_degree=self.power,
                num_channels=self.full_channels,
                learnable=False,
                align_corners=align_corners,
                factor=self.factor,
                dtype=self.dtype,
            )

        self.align_corners = bool(align_corners)
        self.scaling_factor = float(scaling_factor)
        self.num_layers = int(num_layers)
        self.hidden_channels = int(hidden_channels)
        self.masking_percentage = float(masking_percentage)

        if self.hidden_channels <= 0:
            raise ValueError(
                f"hidden_channels must be positive, got {self.hidden_channels}"
            )

        if norm_type == "group" and self.hidden_channels % int(norm_num_groups) != 0:
            raise ValueError(
                "hidden_channels must be divisible by norm_num_groups when "
                f"norm_type='group'. Got hidden_channels={self.hidden_channels}, "
                f"norm_num_groups={norm_num_groups}."
            )

        if nonlinearity == "relu":
            self.nonlinearity = nn.ReLU()
        elif nonlinearity == "gelu":
            self.nonlinearity = nn.GELU()
        else:
            raise ValueError(
                f"Unsupported nonlinearity {nonlinearity!r}. Use 'relu' or 'gelu'."
            )

        self.head = nn.Sequential(
            Conv3dSame(
                self.network_input_channels,
                self.hidden_channels,
                kernel_size=self.kernel_size,
                padding_mode=padding_mode,
                dtype=self.dtype,
            ),
            self.nonlinearity,
        )

        self.body = nn.Sequential(
            *[
                RCAB3D(
                    self.hidden_channels,
                    reduction=16,
                    res_scale=1.0,
                    kernel_size=self.kernel_size,
                    dtype=self.dtype,
                    padding_mode=padding_mode,
                    norm_type=norm_type,
                    norm_num_groups=norm_num_groups,
                )
                for _ in range(self.num_layers)
            ]
        )

        self.tail = Conv3dSame(
            self.hidden_channels,
            self.correction_channels,
            kernel_size=self.kernel_size,
            padding_mode=padding_mode,
            dtype=self.dtype,
        )

        nn.init.zeros_(self.tail.conv.weight)
        if self.tail.conv.bias is not None:
            nn.init.zeros_(self.tail.conv.bias)

    def _baseline_and_work_tensor(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(full_state_baseline, visible_CNN_input)``.

        The externally visible baseline always keeps all full-state channels.
        Only after optional interpolation do we gather the configured
        network-visible subset for the convolutional trunk.  This is the key
        distinction between *state carried by the solver* and *state visible to
        the neural correction map*.
        """
        if x.dim() != 5:
            raise ValueError(f"Expected x with shape (B,C,D,H,W), got {tuple(x.shape)}")
        if int(x.shape[1]) != self.full_channels:
            raise ValueError(
                f"Expected full-state input with {self.full_channels} channels, "
                f"got {int(x.shape[1])}. The CNN itself sees only "
                f"{self.network_input_channels} configured channels."
            )

        if self.factor > 1:
            work_full = self.interpolation(x.to(dtype=self.dtype))
            # Keep the externally visible baseline in the input/reference dtype.
            baseline = work_full.to(dtype=x.dtype)
        else:
            baseline = x
            work_full = x

        if self.input_channel_indices is None:
            work = work_full
        else:
            input_channel_index = torch.tensor(
                self.input_channel_indices,
                dtype=torch.long,
                device=work_full.device,
            )
            work = work_full.index_select(1, input_channel_index)

        work = work.to(dtype=self.dtype)
        return baseline, work

    def predict_correction(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the unscaled CNN correction and high-resolution baseline.

        ``correction`` is in the model dtype. ``baseline`` keeps the reference
        dtype. This helper is useful for profiling and inference diagnostics.
        """
        baseline, work = self._baseline_and_work_tensor(x)
        feats = self.head(work)
        feats = self.body(feats)
        correction = self.tail(feats)
        return correction, baseline

    def _make_mask(self, correction: torch.Tensor) -> torch.Tensor | None:
        if not (self.training and self.masking_percentage > 0.0):
            return None

        if self.mask_type == "random":
            return create_mask(correction, self.masking_percentage).to(
                device=correction.device, dtype=correction.dtype
            )

        if self.mask_type == "checkers":
            ratio = max(1, int(round(1.0 / self.masking_percentage)))
            shift = int(torch.randint(0, ratio, (1,), device=correction.device).item())
            mask = torch.ones_like(correction)
            # Spatial checker mask only; never mask the channel dimension.
            mask[:, :, shift::ratio, shift::ratio, shift::ratio] = 0
            return mask

        raise ValueError("Invalid mask type. Please use 'random' or 'checkers'.")

    def forward(self, x: torch.Tensor):
        correction, baseline = self.predict_correction(x)

        if correction.dim() != 5 or baseline.dim() != 5:
            raise ValueError(
                f"Expected 5D tensors, got correction={tuple(correction.shape)}, "
                f"baseline={tuple(baseline.shape)}"
            )
        if correction.shape[0] != baseline.shape[0] or correction.shape[2:] != baseline.shape[2:]:
            raise ValueError(
                f"Model correction batch/spatial shape {tuple(correction.shape)} does not match "
                f"baseline {tuple(baseline.shape)}."
            )

        mask = self._make_mask(correction)
        if mask is not None:
            correction = correction * mask

        # Critical mixed-precision rule: do the *small residual addition* in
        # the reference dtype, not in the CNN dtype.
        correction_ref_dtype = correction.to(dtype=baseline.dtype)

        if self.output_channel_indices is None:
            if correction.shape != baseline.shape:
                raise ValueError(
                    f"Model correction shape {tuple(correction.shape)} does not match "
                    f"baseline shape {tuple(baseline.shape)}."
                )
            final = baseline + correction_ref_dtype * self.scaling_factor
            return final, baseline

        # Compact-tail mode: the CNN predicts residuals only for the prescribed
        # trainable subset. The visible conditioning channels are independently
        # controlled by ``input_channel_indices``. The externally visible state remains a full-C
        # tensor so the loss, algebraic projections, halo assembly and HDF5
        # export paths need no special handling.
        if int(correction.shape[1]) != self.correction_channels:
            raise ValueError(
                f"Compact correction has {int(correction.shape[1])} channels, expected "
                f"{self.correction_channels}."
            )

        if self.output_channel_indices is None:
            raise RuntimeError("Internal error: compact output indices are missing")
        channel_index = torch.tensor(
            self.output_channel_indices,
            dtype=torch.long,
            device=baseline.device,
        )
        selected_baseline = baseline.index_select(1, channel_index)
        selected_final = selected_baseline + correction_ref_dtype * self.scaling_factor

        # clone() allocates the full output state, which is required by the
        # downstream GR constraint code anyway.  index_copy_ avoids allocating
        # an additional full 29-channel correction tensor.
        final = baseline.clone()
        final.index_copy_(1, channel_index, selected_final)
        return final, baseline

