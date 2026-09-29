"""3D CBAM components (Channel and Spatial attention) and RCAB variant."""

import torch
from torch import nn
import torch.nn.functional as F
from .conv_same import Conv3dSame


class ChannelAttention3D(nn.Module):
    """Channel Attention Module for 3D data"""
    def __init__(self, channels, reduction=16, dtype=torch.double):
        super(ChannelAttention3D, self).__init__()
        self.dtype = dtype
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        
        # Shared MLP for both avg and max pooled features
        self.mlp = nn.Sequential(
            nn.Conv3d(channels, channels // reduction, 1, bias=False, dtype=self.dtype),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // reduction, channels, 1, bias=False, dtype=self.dtype)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, D, H, W]
        avg_out = self.mlp(self.avg_pool(x))  # [B, C, 1, 1, 1]
        max_out = self.mlp(self.max_pool(x))  # [B, C, 1, 1, 1]
        
        # Element-wise summation of both attention maps
        channel_attention = self.sigmoid(avg_out + max_out)
        
        return x * channel_attention


class SpatialAttention3D(nn.Module):
    """Spatial Attention Module for 3D data"""
    def __init__(self, kernel_size=7, padding_mode: str = "zeros", dtype=torch.double):
        super(SpatialAttention3D, self).__init__()
        self.conv = nn.Conv3d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode=padding_mode,
            bias=False,
            dtype=dtype,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, D, H, W]
        # Average pooling and max pooling along channel dimension
        avg_out = torch.mean(x, dim=1, keepdim=True)  # [B, 1, D, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, D, H, W]
        
        # Concatenate along channel dimension
        spatial_features = torch.cat([avg_out, max_out], dim=1)  # [B, 2, D, H, W]
        
        # Apply convolution to generate spatial attention map
        spatial_attention = self.sigmoid(self.conv(spatial_features))  # [B, 1, D, H, W]
        
        return x * spatial_attention


class CBAM3D(nn.Module):
    """Convolutional Block Attention Module for 3D data"""
    def __init__(self, channels, reduction=16, spatial_kernel_size=7, padding_mode: str = "zeros", dtype=torch.double):
        super(CBAM3D, self).__init__()
        self.channel_attention = ChannelAttention3D(channels, reduction, dtype=dtype)
        self.spatial_attention = SpatialAttention3D(spatial_kernel_size, padding_mode=padding_mode, dtype=dtype)

    def forward(self, x):
        # Apply channel attention first, then spatial attention
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class RCAB3D_CBAM(nn.Module):
    """Residual Channel Attention Block with CBAM"""
    def __init__(
        self,
        n_feats,
        reduction=16,
        res_scale=1.0,
        kernel_size=3,
        spatial_kernel_size=7,
        padding_mode: str = "zeros",
        dtype=torch.double,
    ):
        super().__init__()
        self.dtype = dtype
        # Use padding='same' to guarantee shape consistency regardless of kernel_size
        self.conv1 = Conv3dSame(
            n_feats,
            n_feats,
            kernel_size=kernel_size,
            padding_mode=padding_mode,
            dtype=self.dtype,
        )
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Conv3dSame(
            n_feats,
            n_feats,
            kernel_size=kernel_size,
            padding_mode=padding_mode,
            dtype=self.dtype,
        )
        self.cbam = CBAM3D(
            n_feats,
            reduction,
            spatial_kernel_size,
            padding_mode=padding_mode,
            dtype=self.dtype,
        )
        self.res_scale = res_scale

    def forward(self, x):
        # Input x is expected to be (batch, 25, 16, 16, 16) or (batch, n_feats, D, H, W)
        input_size = x.size()
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.cbam(out)
        out = out * self.res_scale
        assert out.size() == input_size, f"Output size {out.size()} doesn't match input size {input_size}"
        return x + out 