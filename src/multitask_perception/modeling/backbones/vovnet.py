"""VoVNet (One-Shot Aggregation) V1 backbone implementation.

Paper-faithful port of the official V1 implementation, mirroring its module
naming (``stem``, ``stage2``..``stage5``, ``OSA{n}_{i}``) so official
checkpoints could be loaded in the future. This is V1: NO effective-SE and NO
depthwise separable convs (those belong to V2). The classifier is dropped; the
backbone emits a C2-C5 pyramid at strides (4, 8, 16, 32) as a
``list[torch.Tensor]`` ``[C2, C3, C4, C5]``.

Reference:
    An Energy and GPU-Computation Efficient Backbone Network for Real-Time
    Object Detection
    https://arxiv.org/abs/1904.09730
    Official code: https://github.com/stigma0617/VoVNet.pytorch
"""

import logging
from collections import OrderedDict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def conv3x3(
    in_channels: int, out_channels: int, module_name: str, postfix: str, stride: int = 1
) -> list[tuple[str, nn.Module]]:
    """3x3 Conv -> BN -> ReLU as named ordered-dict entries."""
    return [
        (
            f"{module_name}_{postfix}/conv",
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
        ),
        (f"{module_name}_{postfix}/norm", nn.BatchNorm2d(out_channels)),
        (f"{module_name}_{postfix}/relu", nn.ReLU(inplace=True)),
    ]


def conv1x1(
    in_channels: int, out_channels: int, module_name: str, postfix: str, stride: int = 1
) -> list[tuple[str, nn.Module]]:
    """1x1 Conv -> BN -> ReLU as named ordered-dict entries."""
    return [
        (
            f"{module_name}_{postfix}/conv",
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                padding=0,
                bias=False,
            ),
        ),
        (f"{module_name}_{postfix}/norm", nn.BatchNorm2d(out_channels)),
        (f"{module_name}_{postfix}/relu", nn.ReLU(inplace=True)),
    ]


class OSAModule(nn.Module):
    """One-Shot Aggregation module (V1)."""

    def __init__(
        self,
        in_ch: int,
        stage_ch: int,
        concat_ch: int,
        layer_per_block: int,
        module_name: str,
        identity: bool = False,
    ) -> None:
        super().__init__()
        self.identity = identity
        self.layers = nn.ModuleList()

        in_channel = in_ch
        for i in range(layer_per_block):
            self.layers.append(
                nn.Sequential(OrderedDict(conv3x3(in_channel, stage_ch, module_name, str(i))))
            )
            in_channel = stage_ch

        # Aggregate input + all intermediate features, then 1x1 concat conv.
        in_channel = in_ch + layer_per_block * stage_ch
        self.concat = nn.Sequential(
            OrderedDict(conv1x1(in_channel, concat_ch, module_name, "concat"))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity_feat = x
        output = [x]
        for layer in self.layers:
            x = layer(x)
            output.append(x)
        x = torch.cat(output, dim=1)
        xt = self.concat(x)
        if self.identity:
            xt = xt + identity_feat
        return xt


class OSAStage(nn.Sequential):
    """A VoVNet stage: optional leading maxpool + N OSA modules."""

    def __init__(
        self,
        in_ch: int,
        stage_ch: int,
        concat_ch: int,
        block_per_stage: int,
        layer_per_block: int,
        stage_num: int,
        add_pool: bool,
    ) -> None:
        super().__init__()
        if add_pool:
            self.add_module("Pooling", nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True))

        module_name = f"OSA{stage_num}_1"
        self.add_module(
            module_name,
            OSAModule(in_ch, stage_ch, concat_ch, layer_per_block, module_name, identity=False),
        )
        for i in range(block_per_stage - 1):
            module_name = f"OSA{stage_num}_{i + 2}"
            self.add_module(
                module_name,
                OSAModule(
                    concat_ch,
                    stage_ch,
                    concat_ch,
                    layer_per_block,
                    module_name,
                    identity=True,
                ),
            )


class VoVNet(nn.Module):
    """VoVNet V1 backbone emitting a C2-C5 pyramid.

    Args:
        config_stage_ch: Mid (stage) channels per stage.
        config_concat_ch: Output (concat) channels per stage.
        block_per_stage: Number of OSA modules per stage.
        layer_per_block: Convs per OSA module (5 for V1).
        pretrained: Accepted for API parity; logs a warning (no stable
            official download).
    """

    def __init__(
        self,
        config_stage_ch: list[int],
        config_concat_ch: list[int],
        block_per_stage: list[int],
        layer_per_block: int = 5,
        pretrained: bool = False,
    ) -> None:
        super().__init__()

        # Stem: 3x3 s2, 3x3 s1, 3x3 s2 -> stride 4, 128 channels.
        stem = conv3x3(3, 64, "stem", "1", stride=2)
        stem += conv3x3(64, 64, "stem", "2", stride=1)
        stem += conv3x3(64, 128, "stem", "3", stride=2)
        self.stem = nn.Sequential(OrderedDict(stem))

        # in-channel chain: stage 2 consumes the 128-channel stem, subsequent
        # stages consume the previous stage output.
        stem_out_ch = [128]
        in_ch_list = stem_out_ch + config_concat_ch[:-1]

        self.stages = nn.ModuleList()
        for i in range(4):  # stages 2..5
            add_pool = i != 0  # stage 2 has no leading pool
            self.stages.append(
                OSAStage(
                    in_ch_list[i],
                    config_stage_ch[i],
                    config_concat_ch[i],
                    block_per_stage[i],
                    layer_per_block,
                    stage_num=i + 2,
                    add_pool=add_pool,
                )
            )

        self.out_channels = tuple(config_concat_ch)

        self._initialize_weights()

        if pretrained:
            logger.warning(
                "VoVNet pretrained weights are not wired (no stable official "
                "download). Using random initialization."
            )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return [C2, C3, C4, C5] at strides [1/4, 1/8, 1/16, 1/32]."""
        x = self.stem(x)
        features: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features

    def _initialize_weights(self) -> None:
        """Official V1 init: kaiming on Conv2d, BN weight=1 bias=0."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


class VoVNet27Slim(VoVNet):
    """VoVNet-27-slim backbone. Pyramid channels: (128, 256, 384, 512)."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__(
            config_stage_ch=[64, 80, 96, 112],
            config_concat_ch=[128, 256, 384, 512],
            block_per_stage=[1, 1, 1, 1],
            layer_per_block=5,
            pretrained=pretrained,
        )


class VoVNet39(VoVNet):
    """VoVNet-39 backbone. Pyramid channels: (256, 512, 768, 1024)."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__(
            config_stage_ch=[128, 160, 192, 224],
            config_concat_ch=[256, 512, 768, 1024],
            block_per_stage=[1, 1, 2, 2],
            layer_per_block=5,
            pretrained=pretrained,
        )
