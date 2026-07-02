"""
MobileNetV3 backbone implementation.

Architecture matches d-li14/mobilenetv3.pytorch exactly for pretrained weight
compatibility. Classifier removed; returns multi-scale features for downstream
detection and segmentation heads.

Reference:
    Searching for MobileNetV3
    https://arxiv.org/abs/1905.02244

Pretrained weights:
    https://github.com/d-li14/mobilenetv3.pytorch/tree/master/pretrained
"""

import logging
import math
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Pretrained weight URLs (d-li14/mobilenetv3.pytorch, ImageNet-1K)
_WEIGHT_URLS = {
    "small": "https://github.com/d-li14/mobilenetv3.pytorch/raw/master/pretrained/mobilenetv3-small-55df8e1f.pth",
    "large": "https://github.com/d-li14/mobilenetv3.pytorch/raw/master/pretrained/mobilenetv3-large-1cd25616.pth",
}


def _make_divisible(v: float, divisor: int, min_value: int | None = None) -> int:
    """Ensure channel count is divisible by divisor (typically 8).

    Taken from the original TensorFlow implementation to ensure compatibility.
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class h_sigmoid(nn.Module):
    """Hard Sigmoid: ReLU6(x + 3) / 6."""

    def __init__(self, inplace: bool = True) -> None:
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    """Hard Swish: x * h_sigmoid(x)."""

    def __init__(self, inplace: bool = True) -> None:
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sigmoid(x)


class SELayer(nn.Module):
    """Squeeze-and-Excitation module."""

    def __init__(self, channel: int, reduction: int = 4) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, _make_divisible(channel // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(_make_divisible(channel // reduction, 8), channel),
            h_sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


def conv_3x3_bn(inp: int, oup: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        h_swish(),
    )


def conv_1x1_bn(inp: int, oup: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        h_swish(),
    )


class InvertedResidual(nn.Module):
    """MobileNetV3 inverted residual block.

    Two Sequential paths depending on whether expansion is needed,
    matching d-li14 reference exactly for state_dict compatibility.
    """

    def __init__(
        self,
        inp: int,
        hidden_dim: int,
        oup: int,
        kernel_size: int,
        stride: int,
        use_se: bool,
        use_hs: bool,
    ) -> None:
        super().__init__()
        assert stride in [1, 2]
        self.identity = stride == 1 and inp == oup

        if inp == hidden_dim:
            self.conv = nn.Sequential(
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride,
                          (kernel_size - 1) // 2, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                h_swish() if use_hs else nn.ReLU(inplace=True),
                # SE
                SELayer(hidden_dim) if use_se else nn.Identity(),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                # pw
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                h_swish() if use_hs else nn.ReLU(inplace=True),
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride,
                          (kernel_size - 1) // 2, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                # SE
                SELayer(hidden_dim) if use_se else nn.Identity(),
                h_swish() if use_hs else nn.ReLU(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.identity:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV3(nn.Module):
    """MobileNetV3 backbone with multi-scale feature extraction.

    Architecture matches d-li14/mobilenetv3.pytorch exactly so that pretrained
    ImageNet weights load without key mapping. The classifier is removed;
    instead, features are extracted at multiple spatial resolutions for use by
    detection and segmentation heads.

    Feature extraction points (indexed into self.features):
        Large: C2(1/4, 24ch), C3(1/8, 40ch), C4(1/16, 112ch), C5(1/32, 960ch)
        Small: C2(1/4, 16ch), C3(1/8, 24ch), C4(1/16, 48ch), C5(1/32, 576ch)

    Args:
        cfgs: Block configurations [kernel, expand_ratio, out_ch, SE, HS, stride].
        mode: 'large' or 'small'.
        width_mult: Channel width multiplier (default 1.0).
        pretrained: Load ImageNet pretrained weights.
    """

    # Feature extraction indices: last layer before each spatial reduction.
    # Index into self.features (0 = initial conv, 1..N = inverted residual blocks).
    # fmt: off
    _FEATURE_INDICES = {
        #                    C2   C3   C4   (C5 is always self.conv output)
        "large": {
            "indices":      (3,   6,   12),
            "out_channels": (24,  40,  112),
        },
        "small": {
            "indices":      (1,   3,   8),
            "out_channels": (16,  24,  48),
        },
    }
    # fmt: on

    def __init__(
        self,
        cfgs: list[list],
        mode: str,
        width_mult: float = 1.0,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        assert mode in ("large", "small")
        self.cfgs = cfgs
        self.mode = mode

        # Build features — structure matches d-li14 reference exactly
        input_channel = _make_divisible(16 * width_mult, 8)
        layers: list[nn.Module] = [conv_3x3_bn(3, input_channel, 2)]

        block = InvertedResidual
        exp_size = 0
        for k, t, c, use_se, use_hs, s in self.cfgs:
            output_channel = _make_divisible(c * width_mult, 8)
            exp_size = _make_divisible(input_channel * t, 8)
            layers.append(block(input_channel, exp_size, output_channel, k, s, use_se, use_hs))
            input_channel = output_channel

        self.features = nn.Sequential(*layers)

        # Last 1x1 conv (matches reference: conv_1x1_bn(input_channel, exp_size))
        self.conv = conv_1x1_bn(input_channel, exp_size)

        # Feature extraction metadata
        feat_info = self._FEATURE_INDICES[mode]
        self._feature_indices = feat_info["indices"]
        c2, c3, c4 = feat_info["out_channels"]
        c5 = exp_size  # output of self.conv
        self.out_channels = (c2, c3, c4, c5)

        self._initialize_weights()

        if pretrained:
            self._load_pretrained_weights()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract multi-scale features.

        Returns:
            List of 4 feature tensors [C2, C3, C4, C5] at strides
            [1/4, 1/8, 1/16, 1/32] relative to input.
        """
        features: list[torch.Tensor] = []

        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self._feature_indices:
                features.append(x)

        # C5: last 1x1 conv output
        x = self.conv(x)
        features.append(x)

        return features

    def _initialize_weights(self) -> None:
        """Kaiming initialization matching d-li14 reference."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

    def _load_pretrained_weights(self) -> None:
        """Download and load ImageNet pretrained weights.

        Weights are cached in the pretrained/ directory at the project root.
        Classifier weights from the reference model are skipped (not needed
        for feature extraction). Only matching keys are loaded.
        """
        url = _WEIGHT_URLS[self.mode]
        filename = url.split("/")[-1]

        # Resolve pretrained/ dir relative to project root
        project_root = Path(__file__).resolve().parents[4]  # src/multitask_perception/modeling/backbones/ → root
        cache_dir = project_root / "pretrained"
        cache_dir.mkdir(exist_ok=True)
        weight_path = cache_dir / filename

        # Download if not cached
        if not weight_path.exists():
            logger.info("Downloading MobileNetV3-%s pretrained weights to %s", self.mode, weight_path)
            state_dict = torch.hub.load_state_dict_from_url(url, model_dir=str(cache_dir), file_name=filename)
        else:
            logger.info("Loading MobileNetV3-%s pretrained weights from %s", self.mode, weight_path)
            state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)

        # Filter out classifier and avgpool keys (we don't have those layers)
        model_keys = set(self.state_dict().keys())
        loaded = {k: v for k, v in state_dict.items() if k in model_keys}
        skipped = [k for k in state_dict if k not in model_keys]

        self.load_state_dict(loaded, strict=False)

        logger.info(
            "Loaded %d/%d pretrained params. Skipped %d (classifier/avgpool): %s",
            len(loaded), len(model_keys), len(skipped), skipped,
        )


class MobileNetV3Small(MobileNetV3):
    """MobileNetV3-Small backbone (~2.5M params) — ultra fast.

    Output features: [C2(16ch), C3(24ch), C4(48ch), C5(576ch)]
    at strides [1/4, 1/8, 1/16, 1/32].
    """

    def __init__(self, pretrained: bool = False) -> None:
        cfgs = [
            # k,    t,   c, SE, HS, s
            [3,    1,  16,  1,  0,  2],
            [3,  4.5,  24,  0,  0,  2],
            [3, 3.67,  24,  0,  0,  1],
            [5,    4,  40,  1,  1,  2],
            [5,    6,  40,  1,  1,  1],
            [5,    6,  40,  1,  1,  1],
            [5,    3,  48,  1,  1,  1],
            [5,    3,  48,  1,  1,  1],
            [5,    6,  96,  1,  1,  2],
            [5,    6,  96,  1,  1,  1],
            [5,    6,  96,  1,  1,  1],
        ]
        super().__init__(cfgs, mode="small", pretrained=pretrained)


class MobileNetV3Large(MobileNetV3):
    """MobileNetV3-Large backbone (~5.4M params) — fast.

    Output features: [C2(24ch), C3(40ch), C4(112ch), C5(960ch)]
    at strides [1/4, 1/8, 1/16, 1/32].
    """

    def __init__(self, pretrained: bool = False) -> None:
        cfgs = [
            # k,   t,   c, SE, HS, s
            [3,    1,  16,  0,  0,  1],
            [3,    4,  24,  0,  0,  2],
            [3,    3,  24,  0,  0,  1],
            [5,    3,  40,  1,  0,  2],
            [5,    3,  40,  1,  0,  1],
            [5,    3,  40,  1,  0,  1],
            [3,    6,  80,  0,  1,  2],
            [3,  2.5,  80,  0,  1,  1],
            [3,  2.3,  80,  0,  1,  1],
            [3,  2.3,  80,  0,  1,  1],
            [3,    6, 112,  1,  1,  1],
            [3,    6, 112,  1,  1,  1],
            [5,    6, 160,  1,  1,  2],
            [5,    6, 160,  1,  1,  1],
            [5,    6, 160,  1,  1,  1],
        ]
        super().__init__(cfgs, mode="large", pretrained=pretrained)
