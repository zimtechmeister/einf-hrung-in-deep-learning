"""CNN architectures built from scratch strictly within the 800,000 parameter budget.

Architectures available:
  1. baseline_cnn       (~493k params): 4-stage VGG-style Conv-BN-ReLU baseline.
  2. mini_resnet        (~734k params): 4-stage ResNet with SE attention.
  3. clothing_resse_net (776,639 params): Valentin's Run 5 5-stage Dilated ResSENet
                        with Concat(Avg+Max) pooling (exact checkpoint compatibility).
  4. clothing_resse_slim (~385k params): Narrower version of ClothingResSENet for
                        <= 800k parameter multi-architecture ensembles.
  5. fused_mbconv_net   (~765k params): EfficientNetV2-inspired hybrid (Fused 3x3
                        early stages + 5x5 Depthwise MBConv + SE + DropPath + ConcatPool).
  6. fused_mbconv_slim  (~385k params): Compact version of FusedMBConvNet for
                        <= 800k parameter multi-architecture ensembles.
  7. convnext_se_micro  (~765k params): ConvNeXt-inspired CNN with 7x7 depthwise
                        kernels, SE channel attention, LayerScale, DropPath & ConcatPool.
  8. convnext_se_slim   (~385k params): Compact version of ConvNeXtSEMicro for
                        <= 800k parameter multi-architecture ensembles.
  9. ClothingEnsembleNet: Single nn.Module wrapping 2+ compact models whose combined
                        parameter count strictly obeys <= 800,000 parameters.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import MAX_PARAMETERS
from src.utils import assert_parameter_budget


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    """Stochastic Depth per sample (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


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


class SqueezeExcite(nn.Module):
    """Lightweight 1x1-conv Squeeze-and-Excitation channel attention block."""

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


# ---------------------------------------------------------------------------
# 1. BaselineCNN (493,349 params)
# ---------------------------------------------------------------------------

class BaselineCNN(nn.Module):
    """Clean 4-stage VGG-style CNN baseline (493,349 parameters)."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBNReLU(3, 32),
            ConvBNReLU(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNReLU(32, 64),
            ConvBNReLU(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNReLU(64, 128),
            ConvBNReLU(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.1),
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


# ---------------------------------------------------------------------------
# 2. MiniResNet (733,607 params with SE)
# ---------------------------------------------------------------------------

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
    """Compact Residual CNN with SE attention (733,607 parameters)."""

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


# ---------------------------------------------------------------------------
# 3. ClothingResSENet (Exact Run 5: 776,639 params) + Slim variant (~385k)
# ---------------------------------------------------------------------------

class SEBlock(nn.Module):
    """Linear Squeeze-and-Excitation block (matches Run 5 checkpoint keys)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class ResSEBlock(nn.Module):
    """Residual SE block with optional dilated second conv + MaxPool2d."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dropout2d: float = 0.0,
        dilation: int = 1,
        se_reduction: int = 4,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                out_ch,
                out_ch,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SEBlock(out_ch, reduction=se_reduction)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.SiLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop = nn.Dropout2d(dropout2d) if dropout2d > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.se(self.conv(x)) + self.shortcut(x))
        out = self.pool(out)
        return self.drop(out)


class ClothingResSENet(nn.Module):
    """5-stage Dilated ResSENet with Concat(Avg+Max) pooling.

    Default widths (24, 48, 80, 128, 136) = 776,639 parameters (exact Run 5).
    """

    def __init__(
        self,
        num_classes: int = 5,
        widths: tuple[int, int, int, int, int] = (24, 48, 80, 128, 136),
        head_hidden: int = 96,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = widths
        self.features = nn.Sequential(
            ResSEBlock(3, c1, dropout2d=0.00, dilation=1),
            ResSEBlock(c1, c2, dropout2d=0.00, dilation=1),
            ResSEBlock(c2, c3, dropout2d=0.00, dilation=1),
            ResSEBlock(c3, c4, dropout2d=0.05, dilation=2),
            ResSEBlock(c4, c5, dropout2d=0.10, dilation=2),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c5 * 2, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(max(dropout - 0.10, 0.10)),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        avg_f = self.avg_pool(x).flatten(1)
        max_f = self.max_pool(x).flatten(1)
        return self.classifier(torch.cat([avg_f, max_f], dim=1))


# ---------------------------------------------------------------------------
# 4. FusedMBConvNet (EfficientNetV2-inspired Hybrid: Fused 3x3 + 5x5 DW MBConv)
# ---------------------------------------------------------------------------

class MBConvBlock(nn.Module):
    """Inverted Residual block with 5x5 Depthwise Conv, SE attention, and DropPath."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand_ratio: float = 2.5,
        kernel_size: int = 5,
        se_reduction: int = 8,
        drop_path: float = 0.0,
        use_downsample_shortcut: bool = False,
    ) -> None:
        super().__init__()
        hidden = int(round(in_ch * expand_ratio))
        self.use_residual = stride == 1 and in_ch == out_ch
        padding = kernel_size // 2

        layers: list[nn.Module] = []
        if hidden != in_ch:
            layers.extend([
                nn.Conv2d(in_ch, hidden, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=hidden,
                bias=False,
            ),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            SqueezeExcite(hidden, reduction=se_reduction),
            nn.Conv2d(hidden, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.block = nn.Sequential(*layers)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.shortcut: nn.Module | None = None
        if use_downsample_shortcut and not self.use_residual:
            sc_layers: list[nn.Module] = []
            if stride == 2:
                sc_layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
            sc_layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ])
            self.shortcut = nn.Sequential(*sc_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            return x + self.drop_path(out)
        if self.shortcut is not None:
            return self.shortcut(x) + self.drop_path(out)
        return out


class FusedMBConvNet(nn.Module):
    """Hybrid CNN: full-resolution Fused ResSE early stages + 5x5 MBConv deep stages.

    Combines strong early spatial inductive bias (full-res 3x3 convs in Stages 1-2)
    with parameter-efficient 5x5 depthwise inverted residuals in Stages 3-5,
    allowing 2x the depth and wide receptive fields within <= 800k parameters.
    """

    def __init__(
        self,
        num_classes: int = 5,
        widths: tuple[int, int, int, int, int] = (24, 48, 80, 120, 160),
        depths: tuple[int, int, int] = (2, 3, 2),
        expand_ratio: float = 2.5,
        dropout: float = 0.35,
        drop_path_rate: float = 0.15,
        head_hidden: int = 96,
        use_downsample_shortcut: bool = False,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = widths
        d3, d4, d5 = depths
        total_mb = d3 + d4 + d5
        dpr = [drop_path_rate * i / max(total_mb - 1, 1) for i in range(total_mb)]

        # Stages 1 & 2: full-resolution Fused 3x3 ResSE blocks (224 -> 112 -> 56)
        self.early = nn.Sequential(
            ResSEBlock(3, c1, dropout2d=0.0, dilation=1, se_reduction=4),
            ResSEBlock(c1, c2, dropout2d=0.0, dilation=1, se_reduction=4),
        )

        # Stages 3, 4, 5: 5x5 Depthwise MBConv + SE + DropPath (56 -> 28 -> 14 -> 7)
        mb_blocks: list[nn.Module] = []
        idx = 0
        stage_specs = [(c2, c3, d3), (c3, c4, d4), (c4, c5, d5)]
        for in_c, out_c, num_b in stage_specs:
            mb_blocks.append(
                MBConvBlock(
                    in_c,
                    out_c,
                    stride=2,
                    expand_ratio=expand_ratio,
                    kernel_size=5,
                    se_reduction=8,
                    drop_path=dpr[idx],
                    use_downsample_shortcut=use_downsample_shortcut,
                )
            )
            idx += 1
            for _ in range(1, num_b):
                mb_blocks.append(
                    MBConvBlock(
                        out_c,
                        out_c,
                        stride=1,
                        expand_ratio=expand_ratio,
                        kernel_size=5,
                        se_reduction=8,
                        drop_path=dpr[idx],
                        use_downsample_shortcut=use_downsample_shortcut,
                    )
                )
                idx += 1
        self.deep = nn.Sequential(*mb_blocks)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c5 * 2, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(max(dropout - 0.10, 0.10)),
            nn.Linear(head_hidden, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.early(x)
        x = self.deep(x)
        avg_f = self.avg_pool(x).flatten(1)
        max_f = self.max_pool(x).flatten(1)
        return self.classifier(torch.cat([avg_f, max_f], dim=1))


# ---------------------------------------------------------------------------
# 5. ConvNeXtSEMicro (Large 7x7 Depthwise Kernels + SE + LayerScale + DropPath)
# ---------------------------------------------------------------------------

class ConvNeXtSEBlock(nn.Module):
    """ConvNeXt-style block with 7x7 depthwise conv, BN, SE, LayerScale & DropPath."""

    def __init__(
        self,
        dim: int,
        expand_ratio: float = 2.5,
        kernel_size: int = 7,
        se_reduction: int = 8,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        hidden = int(round(dim * expand_ratio))
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=False
        )
        self.bn = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.se = SqueezeExcite(hidden, reduction=se_reduction)
        self.pwconv2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(1, dim, 1, 1))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dwconv(x)
        out = self.bn(out)
        out = self.pwconv1(out)
        out = self.act(out)
        out = self.se(out)
        out = self.pwconv2(out)
        return x + self.drop_path(self.gamma * out)


class ConvNeXtSEMicro(nn.Module):
    """Compact ConvNeXt-SE CNN with overlapping stem and 7x7 depthwise kernels."""

    def __init__(
        self,
        num_classes: int = 5,
        dims: tuple[int, int, int, int] = (44, 80, 128, 172),
        depths: tuple[int, int, int, int] = (2, 2, 3, 2),
        expand_ratio: float = 2.5,
        dropout: float = 0.35,
        drop_path_rate: float = 0.15,
        head_hidden: int = 96,
    ) -> None:
        super().__init__()
        d1, d2, d3, d4 = dims
        # Gentle overlapping stem (224 -> 112 -> 56) preserves edges better than 4x4 patchify
        self.stem = nn.Sequential(
            nn.Conv2d(3, d1 // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(d1 // 2),
            nn.GELU(),
            nn.Conv2d(d1 // 2, d1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(d1),
            nn.GELU(),
        )

        total_blocks = sum(depths)
        dpr = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]

        stages: list[nn.Module] = []
        idx = 0
        for s_idx, (dim, depth) in enumerate(zip(dims, depths)):
            if s_idx > 0:
                prev_dim = dims[s_idx - 1]
                stages.append(
                    nn.Sequential(
                        nn.BatchNorm2d(prev_dim),
                        nn.Conv2d(prev_dim, dim, kernel_size=3, stride=2, padding=1, bias=False),
                    )
                )
            for _ in range(depth):
                stages.append(
                    ConvNeXtSEBlock(
                        dim=dim,
                        expand_ratio=expand_ratio,
                        kernel_size=7,
                        se_reduction=8,
                        drop_path=dpr[idx],
                    )
                )
                idx += 1
        self.stages = nn.Sequential(*stages)
        self.norm = nn.BatchNorm2d(d4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d4 * 2, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.GELU(),
            nn.Dropout(max(dropout - 0.10, 0.10)),
            nn.Linear(head_hidden, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.norm(self.stages(x))
        avg_f = self.avg_pool(x).flatten(1)
        max_f = self.max_pool(x).flatten(1)
        return self.classifier(torch.cat([avg_f, max_f], dim=1))


# ---------------------------------------------------------------------------
# 6. ClothingEnsembleNet (Strictly <= 800,000 total parameters combined!)
# ---------------------------------------------------------------------------

class ClothingEnsembleNet(nn.Module):
    """Single nn.Module combining multiple compact CNNs within <= 800k total params.

    Averages calibrated softmax probabilities (or logits) across diverse sub-models
    while strictly obeying sum(p.numel() for p in self.parameters()) <= 800,000.
    """

    def __init__(
        self,
        submodels: list[nn.Module],
        weights: list[float] | None = None,
        mode: str = "prob",
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(submodels)
        w = weights if weights is not None else [1.0 / len(submodels)] * len(submodels)
        w_sum = sum(w)
        self.register_buffer("weights", torch.tensor([x / w_sum for x in w], dtype=torch.float32))
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "logit":
            out = sum(w * m(x) for w, m in zip(self.weights, self.models))
            return out
        # Probability averaging converted back to log-probabilities so CrossEntropyLoss works
        probs = sum(w * F.softmax(m(x), dim=1) for w, m in zip(self.weights, self.models))
        return torch.log(probs.clamp(min=1e-7))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

MODEL_REGISTRY = (
    "baseline_cnn",
    "mini_resnet",
    "clothing_resse_net",
    "clothing_resse_slim",
    "clothing_resse_tiny",
    "fused_mbconv_net",
    "fused_mbconv_slim",
    "fused_mbconv_tiny",
    "fused_mbconv_v2",
    "fused_mbconv_v2_slim",
    "fused_mbconv_v2_tiny",
    "convnext_se_micro",
    "convnext_se_slim",
    "convnext_se_tiny",
)


def build_model(
    model_name: str,
    num_classes: int = 5,
    dropout: float = 0.35,
    use_se: bool = True,
    max_params: int = MAX_PARAMETERS,
) -> nn.Module:
    """Instantiate a model by name and strictly enforce the <= 800,000 parameter cap."""
    if model_name == "baseline_cnn":
        model: nn.Module = BaselineCNN(num_classes=num_classes, dropout=dropout)
    elif model_name == "mini_resnet":
        model = MiniResNet(num_classes=num_classes, dropout=dropout, use_se=use_se)
    elif model_name == "clothing_resse_net":
        model = ClothingResSENet(num_classes=num_classes, dropout=dropout)
    elif model_name == "clothing_resse_slim":
        model = ClothingResSENet(
            num_classes=num_classes,
            widths=(20, 36, 60, 88, 96),
            head_hidden=80,
            dropout=dropout,
        )
    elif model_name == "clothing_resse_tiny":
        model = ClothingResSENet(
            num_classes=num_classes,
            widths=(16, 32, 48, 72, 76),
            head_hidden=64,
            dropout=dropout,
        )
    elif model_name == "fused_mbconv_net":
        model = FusedMBConvNet(
            num_classes=num_classes,
            widths=(24, 48, 84, 128, 168),
            depths=(2, 3, 2),
            expand_ratio=2.5,
            dropout=dropout,
            drop_path_rate=0.15,
            head_hidden=96,
        )
    elif model_name == "fused_mbconv_slim":
        model = FusedMBConvNet(
            num_classes=num_classes,
            widths=(20, 40, 68, 100, 128),
            depths=(2, 2, 2),
            expand_ratio=2.25,
            dropout=dropout,
            drop_path_rate=0.12,
            head_hidden=80,
        )
    elif model_name == "fused_mbconv_tiny":
        model = FusedMBConvNet(
            num_classes=num_classes,
            widths=(16, 32, 56, 84, 108),
            depths=(2, 2, 2),
            expand_ratio=2.25,
            dropout=dropout,
            drop_path_rate=0.10,
            head_hidden=64,
        )
    elif model_name == "fused_mbconv_v2":
        model = FusedMBConvNet(
            num_classes=num_classes,
            widths=(24, 48, 80, 124, 160),
            depths=(2, 3, 2),
            expand_ratio=2.5,
            dropout=dropout,
            drop_path_rate=0.15,
            head_hidden=96,
            use_downsample_shortcut=True,
        )
    elif model_name == "fused_mbconv_v2_slim":
        model = FusedMBConvNet(
            num_classes=num_classes,
            widths=(20, 40, 68, 100, 128),
            depths=(2, 2, 2),
            expand_ratio=2.25,
            dropout=dropout,
            drop_path_rate=0.12,
            head_hidden=80,
            use_downsample_shortcut=True,
        )
    elif model_name == "fused_mbconv_v2_tiny":
        model = FusedMBConvNet(
            num_classes=num_classes,
            widths=(16, 32, 54, 80, 104),
            depths=(2, 2, 2),
            expand_ratio=2.25,
            dropout=dropout,
            drop_path_rate=0.10,
            head_hidden=64,
            use_downsample_shortcut=True,
        )
    elif model_name == "convnext_se_micro":
        model = ConvNeXtSEMicro(
            num_classes=num_classes,
            dims=(36, 68, 104, 136),
            depths=(2, 2, 3, 2),
            expand_ratio=2.25,
            dropout=dropout,
            drop_path_rate=0.15,
            head_hidden=96,
        )
    elif model_name == "convnext_se_slim":
        model = ConvNeXtSEMicro(
            num_classes=num_classes,
            dims=(28, 52, 76, 100),
            depths=(2, 2, 2, 2),
            expand_ratio=2.0,
            dropout=dropout,
            drop_path_rate=0.12,
            head_hidden=80,
        )
    elif model_name == "convnext_se_tiny":
        model = ConvNeXtSEMicro(
            num_classes=num_classes,
            dims=(24, 44, 64, 84),
            depths=(2, 2, 2, 2),
            expand_ratio=2.0,
            dropout=dropout,
            drop_path_rate=0.10,
            head_hidden=64,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name!r} (expected one of {MODEL_REGISTRY})")

    assert_parameter_budget(model, max_params=max_params)
    return model
