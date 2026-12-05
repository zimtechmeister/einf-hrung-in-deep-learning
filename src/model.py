"""CNN architectures built from scratch strictly within the 800,000 parameter budget.

Two clean, easy-to-explain models are provided:
  1. BaselineCNN (493,349 params):
     Classic 4-stage Conv -> BatchNorm -> ReLU -> MaxPool backbone with
     Global Average Pooling (AdaptiveAvgPool2d) and a 2-layer FC head with Dropout.
  2. MiniResNet (733,607 params with SE, 721,373 without SE):
     4-stage Residual CNN (24 -> 48 -> 96 -> 144 channels) with SiLU activations,
     optional Squeeze-and-Excitation (SE) channel attention, spatial Dropout2d,
     Global Average Pooling, and a 2-layer FC classifier with Dropout.

Why Global Average Pooling (GAP)?
  Flattening a spatial feature map directly into a Linear layer consumes hundreds
  of thousands of parameters and overfits on ~1,950 training images. GAP reduces
  each feature map to a single spatial average, keeping the FC head tiny (~20k
  params) so >95% of our 800k budget goes into convolutional feature extraction.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import MAX_PARAMETERS
from src.utils import assert_parameter_budget


class ConvBNReLU(nn.Module):
    """Standard Conv3x3 -> BatchNorm -> ReLU building block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """Clean 4-stage VGG-style CNN baseline (493,349 parameters).

    Architecture:
      Stage 1: 3  -> 32  (2x Conv3x3 + BN + ReLU) + MaxPool(2)
      Stage 2: 32 -> 64  (2x Conv3x3 + BN + ReLU) + MaxPool(2)
      Stage 3: 64 -> 128 (2x Conv3x3 + BN + ReLU) + MaxPool(2)
      Stage 4: 128 -> 160 (1x Conv3x3 + BN + ReLU) + MaxPool(2)
      Head:    AdaptiveAvgPool2d(1) -> Dropout -> FC(160->128) -> ReLU -> Dropout -> FC(128->5)
    """

    def __init__(self, num_classes: int = 5, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Stage 1
            ConvBNReLU(3, 32),
            ConvBNReLU(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 2
            ConvBNReLU(32, 64),
            ConvBNReLU(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 3
            ConvBNReLU(64, 128),
            ConvBNReLU(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.1),
            # Stage 4
            ConvBNReLU(128, 160),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.15),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(160, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.75),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class SqueezeExcite(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.se(x)


class ResidualBlock(nn.Module):
    """Basic residual block with optional downsampling and SE channel attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        use_se: bool = True,
        drop_2d: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(p=drop_2d) if drop_2d > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SqueezeExcite(out_ch) if use_se else nn.Identity()

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + identity)


class MiniResNet(nn.Module):
    """Compact Residual CNN with SE attention (733,607 parameters).

    Architecture:
      Stem:    Conv3x3(3 -> 24, stride=2) + BN + SiLU + MaxPool(2)
      Stage 1: 1x ResBlock(24 -> 24, stride=1)
      Stage 2: 2x ResBlock(24 -> 48, stride=2)
      Stage 3: 2x ResBlock(48 -> 96, stride=2)
      Stage 4: 1x ResBlock(96 -> 144, stride=2)
      Head:    AdaptiveAvgPool2d(1) -> Dropout -> FC(144->96) -> SiLU -> Dropout -> FC(96->5)
    """

    def __init__(
        self,
        num_classes: int = 5,
        dropout: float = 0.4,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage1 = self._make_stage(24, 24, num_blocks=1, stride=1, use_se=use_se, drop_2d=0.0)
        self.stage2 = self._make_stage(24, 48, num_blocks=2, stride=2, use_se=use_se, drop_2d=0.05)
        self.stage3 = self._make_stage(48, 96, num_blocks=2, stride=2, use_se=use_se, drop_2d=0.10)
        self.stage4 = self._make_stage(96, 144, num_blocks=1, stride=2, use_se=use_se, drop_2d=0.15)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(144, 96),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout * 0.75),
            nn.Linear(96, num_classes),
        )
        self._init_weights()

    @staticmethod
    def _make_stage(
        in_ch: int,
        out_ch: int,
        num_blocks: int,
        stride: int,
        use_se: bool,
        drop_2d: float,
    ) -> nn.Sequential:
        blocks = [ResidualBlock(in_ch, out_ch, stride=stride, use_se=use_se, drop_2d=drop_2d)]
        for _ in range(1, num_blocks):
            blocks.append(ResidualBlock(out_ch, out_ch, stride=1, use_se=use_se, drop_2d=drop_2d))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(
    model_name: str,
    num_classes: int = 5,
    dropout: float = 0.4,
    use_se: bool = True,
    max_params: int = MAX_PARAMETERS,
) -> nn.Module:
    """Instantiate a model by name and enforce the <= 800,000 parameter cap."""
    if model_name == "baseline_cnn":
        model: nn.Module = BaselineCNN(num_classes=num_classes, dropout=dropout)
    elif model_name == "mini_resnet":
        model = MiniResNet(num_classes=num_classes, dropout=dropout, use_se=use_se)
    else:
        raise ValueError(
            f"Unknown model_name: {model_name!r} (expected 'baseline_cnn' or 'mini_resnet')"
        )

    assert_parameter_budget(model, max_params=max_params)
    return model
