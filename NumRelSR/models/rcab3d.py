"""Residual Channel Attention Block (RCAB) for 3D with CBAM."""

import torch
from torch import nn
from .cbam3d import CBAM3D
from .conv_same import Conv3dSame

class RCAB3D(nn.Module):
    def __init__(
        self,
        n_feats,
        reduction=16,
        res_scale=1.0,
        kernel_size=3,
        dtype=torch.double,
        padding_mode: str = "zeros",
        norm_type: str | None = None,
        norm_num_groups: int = 8,
    ):
        super().__init__()
        self.dtype = dtype
        norm_type = None if norm_type in (None, "none") else str(norm_type).lower()
        if norm_type == "group":
            num_groups = max(1, int(norm_num_groups))
            if n_feats % num_groups != 0:
                num_groups = 1
            norm_layer = lambda: nn.GroupNorm(num_groups=num_groups, num_channels=n_feats)
        else:
            norm_layer = lambda: nn.Identity()
        # Use padding='same' to guarantee shape consistency regardless of kernel_size
        self.conv1 = Conv3dSame(
            n_feats,
            n_feats,
            kernel_size=kernel_size,
            padding_mode=padding_mode,
            dtype=self.dtype,
        )
        self.norm1 = norm_layer()
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Conv3dSame(
            n_feats,
            n_feats,
            kernel_size=kernel_size,
            padding_mode=padding_mode,
            dtype=self.dtype,
        )
        self.norm2 = norm_layer()
        self.ca = CBAM3D(
            n_feats,
            reduction=reduction,
            spatial_kernel_size=7,
            padding_mode=padding_mode,
            dtype=self.dtype,
        )
        self.res_scale = res_scale

    def forward(self, x):
        # Input x is expected to be (batch, 25, 16, 16, 16) or (batch, n_feats, D, H, W)
        input_size = x.size()
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.ca(out)
        out = out * self.res_scale
        assert out.size() == input_size, f"Output size {out.size()} doesn't match input size {input_size}"
        return x + out 