"""Efficient Channel Attention (ECA) for 3D tensors."""

import torch
from torch import nn

class ECA3D(nn.Module):
    def __init__(self, channel, k_size=3, dtype=torch.double):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size-1)//2, bias=False, dtype=dtype)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, D, H, W]
        y = self.avg_pool(x)  # [B, C, 1, 1, 1]
        y = y.squeeze(-1).squeeze(-1).squeeze(-1)  # [B, C]
        y = y.unsqueeze(1)  # [B, 1, C]
        y = self.conv(y)    # [B, 1, C]
        y = self.sigmoid(y)
        y = y.squeeze(1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1, 1]
        return x * y 