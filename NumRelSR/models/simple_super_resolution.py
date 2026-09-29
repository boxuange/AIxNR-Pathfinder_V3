"""Legacy compact SR model with 3D attention blocks."""

import torch
import torch.nn as nn
from .mask import create_mask
from .rcab3d import RCAB3D
from .conv_same import Conv3dSame

# Simple backbone network
class SuperResolution3DNet(torch.nn.Module):
    def __init__(
        self,
        num_blocks=16,
        kernel_size=3,
        nonlinearity="relu",
        scaling_factor=1.0,
        padding_mode: str = "zeros",
        dtype=torch.double,
    ):
        super(SuperResolution3DNet, self).__init__()
        in_channels = 25
        hidden_channels = 64
        out_channels = 25
        self.scaling_factor = scaling_factor
        self.dtype = dtype
        # Use padding='same' for all Conv3d layers to guarantee shape consistency
        pad = kernel_size // 2  # (kept for reference, not used)
        self.head = nn.Sequential(
            Conv3dSame(
                in_channels,
                hidden_channels,
                kernel_size=kernel_size,
                padding_mode=padding_mode,
                dtype=self.dtype,
            ),
            nn.ReLU(inplace=True)
        )
        self.body = nn.Sequential(
            *[
                RCAB3D(
                    hidden_channels,
                    reduction=16,
                    res_scale=1.0,
                    kernel_size=kernel_size,
                    dtype=self.dtype,
                    padding_mode=padding_mode,
                )
                for _ in range(num_blocks)
            ]
        )
        self.tail = Conv3dSame(
            hidden_channels,
            out_channels,
            kernel_size=kernel_size,
            padding_mode=padding_mode,
            dtype=self.dtype,
        )
        # Initialize tail layer weights to zero for residual learning
        nn.init.zeros_(self.tail.conv.weight)
        if self.tail.conv.bias is not None:
            nn.init.zeros_(self.tail.conv.bias)

    def forward(self, x):
        # Convert input to configured precision
        x = x.to(self.dtype)
        tmp = x
        x = self.head(x)
        x = self.body(x)
        out = self.tail(x)
        # Optional masking mechanism, consistent with the main models.
        if self.training:
            if hasattr(self, 'masking_percentage') and self.masking_percentage > 0:
                mask = create_mask(tmp, self.masking_percentage)
            else:
                mask = torch.ones_like(tmp)
        else:
            mask = torch.ones_like(tmp)
        final = tmp + mask * out * self.scaling_factor
        return final

# TODO: No update needed for new robust Hamiltonian_and_momentum_loss unless used here 