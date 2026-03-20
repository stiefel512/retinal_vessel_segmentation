import torch
from torch import nn
from typing import Literal

class DualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, norm: Literal['batch', 'instance']):
        super(DualConvBlock, self).__init__()
        if norm == 'batch':
            norm_layer = nn.BatchNorm2d
        elif norm == 'instance':
            norm_layer = nn.InstanceNorm2d
        else:
            raise ValueError("norm must be either 'batch' or 'instance'")

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = norm_layer(out_channels)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = norm_layer(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)

        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu2(x)

        return x
    
class DownConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, norm: Literal['batch', 'instance']):
        super(DownConvBlock, self).__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv_block = DualConvBlock(in_channels, out_channels, norm)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv_block(x)
        return x
    
class UpConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, norm: Literal['batch', 'instance']):
        super(UpConvBlock, self).__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv_block = DualConvBlock(in_channels, out_channels, norm)

    def forward(self, x, skip):
        x = self.upconv(x)
        x = torch.cat((x, skip), dim=1)
        x = self.conv_block(x)
        return x