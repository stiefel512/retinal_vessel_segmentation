from omegaconf import OmegaConf

import torch
from torch import nn
from typing import Literal
try:
    from .blocks import DualConvBlock, DownConvBlock, UpConvBlock
except ImportError:
    from blocks import DualConvBlock, DownConvBlock, UpConvBlock

class UNet(nn.Module):
    def __init__(self, in_channels, num_classes, norm: Literal['batch', 'instance'], num_levels: int = 4, base_channels: int = 64):
        super(UNet, self).__init__()
        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.norm = norm
        self.num_levels = num_levels
        self.base_channels = base_channels

        # Encoder
        self.down_blocks.append(DualConvBlock(in_channels, base_channels, norm))
        for i in range(1, num_levels):
            self.down_blocks.append(DownConvBlock(base_channels * (2 ** (i - 1)), base_channels * (2 ** i), norm))
        
        # Decoder
        self.up_blocks.append(UpConvBlock(base_channels * (2 ** (num_levels - 1)), base_channels * (2 ** (num_levels - 2)), norm))
        for i in range(num_levels - 2, 0, -1):
            self.up_blocks.append(UpConvBlock(base_channels * (2 ** i), base_channels * (2 ** (i - 1)), norm))
        self.out_conv = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x):
        skip_connections = []
        for down in self.down_blocks:
            x = down(x)
            skip_connections.append(x)

        skip_connections = skip_connections[:-1][::-1]  # Exclude the last one and reverse

        for i, up in enumerate(self.up_blocks):
            x = up(x, skip_connections[i])

        x = self.out_conv(x)
        return x
    

def build_model(cfg: OmegaConf) -> nn.Module:
    """Build the model based on the configuration

    Args:
        cfg (OmegaConf): The configuration

    Returns:
        nn.Module: The built model
    """
    model_cfg = cfg.model
    if model_cfg.name == "unet":
        return UNet(
            in_channels=3,
            num_classes=1,
            norm=model_cfg.norm,
            num_levels=model_cfg.num_levels,
            base_channels=model_cfg.base_channels,
        )
    else:
        raise ValueError(f"Unsupported model name: {model_cfg.name}")

