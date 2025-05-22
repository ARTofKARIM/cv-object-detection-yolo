"""YOLO-inspired object detection model in PyTorch."""
import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, pad, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock(channels, channels // 2, 1),
            ConvBlock(channels // 2, channels, 3),
        )

    def forward(self, x):
        return x + self.block(x)

class DarknetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer0 = ConvBlock(3, 32, 3)
        self.layer1 = self._make_layer(32, 64, 1)
        self.layer2 = self._make_layer(64, 128, 2)
        self.layer3 = self._make_layer(128, 256, 8)
        self.layer4 = self._make_layer(256, 512, 8)
        self.layer5 = self._make_layer(512, 1024, 4)

    def _make_layer(self, in_ch, out_ch, n_blocks):
        layers = [ConvBlock(in_ch, out_ch, 3, stride=2)]
        for _ in range(n_blocks):
            layers.append(ResidualBlock(out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        out3 = self.layer3(x)
        out4 = self.layer4(out3)
        out5 = self.layer5(out4)
        return out3, out4, out5

class YOLOHead(nn.Module):
    def __init__(self, in_channels, num_classes, num_anchors=3):
        super().__init__()
        self.num_classes = num_classes
        out_ch = num_anchors * (5 + num_classes)
        self.conv = nn.Sequential(
            ConvBlock(in_channels, in_channels // 2, 1),
            ConvBlock(in_channels // 2, in_channels, 3),
            ConvBlock(in_channels, in_channels // 2, 1),
            nn.Conv2d(in_channels // 2, out_ch, 1),
        )

    def forward(self, x):
        return self.conv(x)

class YOLODetector(nn.Module):
    def __init__(self, num_classes=80):
        super().__init__()
        self.backbone = DarknetBackbone()
        self.head_large = YOLOHead(1024, num_classes)
        self.head_medium = YOLOHead(512, num_classes)
        self.head_small = YOLOHead(256, num_classes)

    def forward(self, x):
        out3, out4, out5 = self.backbone(x)
        det_large = self.head_large(out5)
        det_medium = self.head_medium(out4)
        det_small = self.head_small(out3)
        return det_large, det_medium, det_small
