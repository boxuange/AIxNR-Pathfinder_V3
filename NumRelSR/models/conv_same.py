import torch
from torch import nn
import torch.nn.functional as F


class Conv3dSame(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        dtype: torch.dtype = torch.double,
    ):
        super().__init__()
        if stride != 1:
            raise ValueError("Conv3dSame currently supports stride=1 only")

        self.padding_mode = str(padding_mode).lower()
        if self.padding_mode in ("zero", "zeros"):
            self.pad_mode = "constant"
            self.pad_value = 0.0
        elif self.padding_mode in ("reflect", "replicate", "circular"):
            self.pad_mode = self.padding_mode
            self.pad_value = 0.0
        else:
            raise ValueError(
                f"Unsupported padding_mode={padding_mode!r}. Use zeros|reflect|replicate|circular."
            )

        if isinstance(kernel_size, int):
            kx = ky = kz = kernel_size
        else:
            kz, ky, kx = kernel_size

        if isinstance(dilation, int):
            dx = dy = dz = dilation
        else:
            dz, dy, dx = dilation

        self._pad = self._same_pad_3d(kx, ky, kz, dx, dy, dz)

        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
            dtype=dtype,
        )

    @staticmethod
    def _same_pad_1d(kernel: int, dilation: int) -> tuple[int, int]:
        total = dilation * (kernel - 1)
        left = total // 2
        right = total - left
        return left, right

    @classmethod
    def _same_pad_3d(
        cls,
        kx: int,
        ky: int,
        kz: int,
        dx: int,
        dy: int,
        dz: int,
    ) -> tuple[int, int, int, int, int, int]:
        px0, px1 = cls._same_pad_1d(kx, dx)
        py0, py1 = cls._same_pad_1d(ky, dy)
        pz0, pz1 = cls._same_pad_1d(kz, dz)
        return (px0, px1, py0, py1, pz0, pz1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, self._pad, mode=self.pad_mode, value=self.pad_value)
        return self.conv(x)
