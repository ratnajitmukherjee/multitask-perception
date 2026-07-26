"""HarDNet (Harmonic Dense Network) backbone implementation.

Paper-faithful port of the official implementation so that official ImageNet
checkpoints (keyed ``base.{idx}....``) can be loaded in the future. The
classifier is dropped; the backbone emits a C2-C5 pyramid at strides
(4, 8, 16, 32) as a ``list[torch.Tensor]`` ``[C2, C3, C4, C5]``.

Reference:
    HarDNet: A Low Memory Traffic Network
    https://arxiv.org/abs/1909.00948
    Official code: https://github.com/PingoLH/Pytorch-HarDNet
"""

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Official pretrained weight URLs (ImageNet-1K), keyed ``base.{idx}....``.
_WEIGHT_URLS = {
    68: "https://ping-chao.com/hardnet/hardnet68-5d684880.pth",
    85: "https://ping-chao.com/hardnet/hardnet85-a28faa00.pth",
}


class ConvLayer(nn.Sequential):
    """Conv -> BatchNorm -> ReLU6.

    ReLU6 (rather than ReLU) is kept to stay bit-compatible with the official
    checkpoints.
    """

    def __init__(
        self, in_channels: int, out_channels: int, kernel: int = 3, stride: int = 1
    ) -> None:
        super().__init__()
        self.add_module(
            "conv",
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel,
                stride=stride,
                padding=kernel // 2,
                bias=False,
            ),
        )
        self.add_module("norm", nn.BatchNorm2d(out_channels))
        self.add_module("relu", nn.ReLU6(inplace=True))


class HarDBlock(nn.Module):
    """Harmonic Dense block with per-layer link topology."""

    def get_link(
        self, layer: int, base_ch: int, growth_rate: int, grmul: float
    ) -> tuple[int, int, list[int]]:
        """Compute (out_channels, in_channels, link) for a layer.

        Verbatim harmonic link algorithm from the official repo.
        """
        if layer == 0:
            return base_ch, 0, []
        out_channels = growth_rate
        link = []
        for i in range(10):
            dv = 2**i
            if layer % dv == 0:
                k = layer - dv
                link.append(k)
                if i > 0:
                    out_channels *= grmul
        out_channels = int(int(out_channels + 1) / 2) * 2  # round to even
        in_channels = 0
        for i in link:
            ch, _, _ = self.get_link(i, base_ch, growth_rate, grmul)
            in_channels += ch
        return out_channels, in_channels, link

    def __init__(
        self,
        in_channels: int,
        growth_rate: int,
        grmul: float,
        n_layers: int,
    ) -> None:
        super().__init__()
        # Per-layer link list (one entry per conv layer). The official repo
        # historically kept a single flat ``self.links`` shared across layers,
        # which is a bug; here each layer owns its own link list.
        self.links: list[list[int]] = []
        self.layers = nn.ModuleList()
        self.out_channels = 0

        for i in range(n_layers):
            outch, inch, link = self.get_link(i + 1, in_channels, growth_rate, grmul)
            self.links.append(link)
            self.layers.append(ConvLayer(inch, outch))
            # Accumulate the block output width: layers at even index (0-based)
            # or the final layer contribute to the block output.
            if (i % 2 == 0) or (i == n_layers - 1):
                self.out_channels += outch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layers_ = [x]
        for i, layer in enumerate(self.layers):
            link = self.links[i]
            tin = [layers_[j] for j in link]
            if len(tin) > 1:
                inp = torch.cat(tin, dim=1)
            else:
                inp = tin[0]
            out = layer(inp)
            layers_.append(out)

        t = len(layers_)
        out_ = []
        for i in range(t):
            if (i == t - 1) or (i % 2 == 1):
                out_.append(layers_[i])
        return torch.cat(out_, dim=1)


class HarDNet(nn.Module):
    """HarDNet backbone emitting a C2-C5 pyramid.

    Args:
        depth: 68 or 85 (selects the official channel/layer schedule).
        pretrained: Load official ImageNet weights (not yet wired; logs a
            warning).
    """

    def __init__(self, depth: int, pretrained: bool = False) -> None:
        super().__init__()
        assert depth in (68, 85), f"Unsupported HarDNet depth: {depth}"
        self.depth = depth

        if depth == 68:
            first_ch = [32, 64]
            ch_list = [128, 256, 320, 640, 1024]
            gr = [14, 16, 20, 40, 160]
            n_layers = [8, 16, 16, 16, 4]
            downsamp = [1, 0, 1, 1, 0]
            drop_after_last_block = False
            # Base-module indices of the transition-conv (1x1) outputs that form
            # the pyramid taps (+ final), verified by tracing at 512x512.
            self._feature_indices = (4, 9, 12, 15)
            self.out_channels = (128, 320, 640, 1024)
        else:  # 85
            first_ch = [48, 96]
            ch_list = [192, 256, 320, 480, 720, 1280]
            gr = [24, 24, 28, 36, 48, 256]
            n_layers = [8, 16, 16, 16, 16, 4]
            downsamp = [1, 0, 1, 0, 1, 0]
            drop_after_last_block = True
            # Index 18 (not 17) because a Dropout occupies index 17.
            self._feature_indices = (4, 9, 14, 18)
            self.out_channels = (192, 320, 720, 1280)

        grmul = 1.7
        blks = len(n_layers)

        self.base = nn.ModuleList()
        # Stem: two ConvLayers (first stride-2) + maxpool -> stride 4.
        self.base.append(ConvLayer(3, first_ch[0], kernel=3, stride=2))
        self.base.append(ConvLayer(first_ch[0], first_ch[1], kernel=3))
        self.base.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        ch = first_ch[1]
        for i in range(blks):
            blk = HarDBlock(ch, gr[i], grmul, n_layers[i])
            ch = blk.out_channels
            self.base.append(blk)
            # HarDNet85: a Dropout sits right after the last block to keep
            # official state_dict indices aligned.
            if drop_after_last_block and i == blks - 1:
                self.base.append(nn.Dropout(0.1))
            self.base.append(ConvLayer(ch, ch_list[i], kernel=1))
            ch = ch_list[i]
            if downsamp[i] == 1:
                self.base.append(nn.MaxPool2d(kernel_size=2, stride=2))

        if pretrained:
            self._load_pretrained_weights()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return [C2, C3, C4, C5] at strides [1/4, 1/8, 1/16, 1/32]."""
        features: list[torch.Tensor] = []
        for i, layer in enumerate(self.base):
            x = layer(x)
            if i in self._feature_indices:
                features.append(x)
        return features

    def _load_pretrained_weights(self) -> None:
        """Placeholder for official ImageNet weight loading.

        The official checkpoints exist at ``_WEIGHT_URLS`` with ``base.{idx}``
        keys. Wiring is deferred; log a warning so callers know the model is
        randomly initialised.
        """
        logger.warning(
            "HarDNet%d pretrained weights are not yet wired. Using random "
            "initialization. Official checkpoint: %s",
            self.depth,
            _WEIGHT_URLS[self.depth],
        )


class HarDNet68(HarDNet):
    """HarDNet-68 backbone. Pyramid channels: (128, 320, 640, 1024)."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__(depth=68, pretrained=pretrained)


class HarDNet85(HarDNet):
    """HarDNet-85 backbone. Pyramid channels: (192, 320, 720, 1280)."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__(depth=85, pretrained=pretrained)
