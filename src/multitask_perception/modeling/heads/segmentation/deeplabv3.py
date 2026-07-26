"""
DeepLabV3+ segmentation head.

Implements the DeepLabV3+ architecture (arXiv:1802.02611) with:
  - ASPP (Atrous Spatial Pyramid Pooling) on a high-level backbone feature
  - Low-level feature decoder fusion at stride 4 (C2)
  - Full-resolution output via bilinear upsampling

Reference: VainF/DeepLabV3Plus-Pytorch, network/_deeplab.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from multitask_perception.modeling.losses.segmentation_loss import SegmentationLoss


# --------------------------------------------------------------------------- #
# ASPP building blocks
# --------------------------------------------------------------------------- #


class _ConvBnRelu(nn.Sequential):
    """1×1 or 3×3 conv → BN → ReLU (bias=False before BN)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        padding: int = 0,
        dilation: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class _ASPPConv(_ConvBnRelu):
    """3×3 atrous conv → BN → ReLU, a single dilated branch of ASPP."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )


class _ASPPPooling(nn.Module):
    """Global average pooling branch → 1×1 conv → BN → ReLU → upsample."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv_bn_relu = _ConvBnRelu(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool → project → upsample back to x's spatial size."""
        size = x.shape[2:]
        x = self.pool(x)
        x = self.conv_bn_relu(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class _ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling module (5 parallel branches).

    Branches:
        1. 1×1 conv
        2–4. Three 3×3 dilated convs with scaled atrous rates
        5. Global average pooling branch

    All branches output ``aspp_channels`` feature maps. They are concatenated
    (→ 5 * aspp_channels) and projected back to ``aspp_channels`` with a 1×1
    conv, BN, ReLU, and dropout.

    Args:
        in_channels: Number of input channels (from the selected backbone level).
        aspp_channels: Number of output channels per branch (and final output).
        atrous_rates: Three scaled dilation rates (tuple of ints).
        dropout: Dropout probability applied after the projection.
    """

    def __init__(
        self,
        in_channels: int,
        aspp_channels: int,
        atrous_rates: tuple[int, int, int],
        dropout: float,
    ) -> None:
        super().__init__()
        r1, r2, r3 = atrous_rates
        self.branches = nn.ModuleList(
            [
                _ConvBnRelu(in_channels, aspp_channels, kernel_size=1),
                _ASPPConv(in_channels, aspp_channels, r1),
                _ASPPConv(in_channels, aspp_channels, r2),
                _ASPPConv(in_channels, aspp_channels, r3),
                _ASPPPooling(in_channels, aspp_channels),
            ]
        )
        self.project = nn.Sequential(
            nn.Conv2d(5 * aspp_channels, aspp_channels, 1, bias=False),
            nn.BatchNorm2d(aspp_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ASPP features."""
        feats = [branch(x) for branch in self.branches]
        return self.project(torch.cat(feats, dim=1))


# --------------------------------------------------------------------------- #
# DeepLabV3Head
# --------------------------------------------------------------------------- #


class DeepLabV3Head(nn.Module):
    """DeepLabV3+ segmentation head.

    Implements the encoder-decoder architecture from arXiv:1802.02611:
      1. Select a high-level feature map (default: C4 at OS16) and pass it
         through ASPP.
      2. Upsample the ASPP output to the low-level feature's spatial size.
      3. Project the low-level feature (default: C2 at stride 4) to a small
         number of channels (default: 48).
      4. Concatenate and refine with two 3×3 convs.
      5. Classify with a 1×1 conv and upsample ×4 to full input resolution.

    Config keys consumed (all under ``MODEL.HEADS.SEGMENTATION``):
        NUM_CLASSES (int): Number of output classes.
        OUTPUT_STRIDE (int): Controls which backbone level drives ASPP; 16 or 32.
        ASPP_INDEX (int): Override backbone index for ASPP input (-1 = auto).
        DECODER_INDEX (int): Backbone index for the low-level feature (default 0).
        ASPP_CHANNELS (int): Output channels per ASPP branch (default 256).
        LOW_LEVEL_CHANNELS_REDUCED (int): Projected low-level channels (default 48).
        ATROUS_RATES (tuple[int,int,int]): Base atrous rates (default (6,12,18)).
        DROPOUT (float): Dropout after ASPP projection (default 0.5).

    Backbone ``MODEL.BACKBONE.OUT_CHANNELS`` is a 4-tuple (C2, C3, C4, C5)
    at strides (4, 8, 16, 32).

    Args:
        cfg: YACS CfgNode with the merged configuration.
    """

    def __init__(self, cfg) -> None:
        super().__init__()

        # ------------------------------------------------------------------ #
        # Resolve configuration
        # ------------------------------------------------------------------ #
        out_channels: tuple[int, ...] = tuple(cfg.MODEL.BACKBONE.OUT_CHANNELS)
        seg_cfg = cfg.MODEL.HEADS.SEGMENTATION
        num_classes: int = seg_cfg.NUM_CLASSES
        output_stride: int = seg_cfg.OUTPUT_STRIDE  # 16 or 32
        aspp_channels: int = seg_cfg.ASPP_CHANNELS
        low_level_reduced: int = seg_cfg.LOW_LEVEL_CHANNELS_REDUCED
        base_rates: tuple[int, int, int] = tuple(seg_cfg.ATROUS_RATES)  # type: ignore[arg-type]
        dropout: float = seg_cfg.DROPOUT
        decoder_index: int = seg_cfg.DECODER_INDEX  # typically 0 → C2

        # ASPP feature index: auto-derive from output_stride if set to -1
        aspp_index_cfg: int = seg_cfg.ASPP_INDEX
        if aspp_index_cfg < 0:
            # OS16 → C4 (index 2); OS32 → C5 (index 3)
            aspp_index = 2 if output_stride == 16 else 3
        else:
            aspp_index = aspp_index_cfg

        # Scale atrous rates: rate * 16 // OUTPUT_STRIDE applied per-rate.
        # At OS16 → unchanged (6,12,18); at OS32 → halved (3,6,9).
        # Integer division is applied per-rate (not via a pre-computed scale
        # factor) to avoid floor(16/32)=0 multiplying all rates to zero.
        scaled_rates: tuple[int, int, int] = tuple(  # type: ignore[assignment]
            r * 16 // output_stride for r in base_rates
        )

        # Record indices for use in forward()
        self._aspp_index = aspp_index
        self._decoder_index = decoder_index
        self._num_classes = num_classes

        # ------------------------------------------------------------------ #
        # ASPP (operates on the high-level feature)
        # ------------------------------------------------------------------ #
        aspp_in_channels = out_channels[aspp_index]
        self.aspp = _ASPP(aspp_in_channels, aspp_channels, scaled_rates, dropout)

        # ------------------------------------------------------------------ #
        # Decoder: low-level feature projection
        # ------------------------------------------------------------------ #
        low_level_in_channels = out_channels[decoder_index]
        self.low_level_project = _ConvBnRelu(low_level_in_channels, low_level_reduced)

        # ------------------------------------------------------------------ #
        # Decoder: refinement + classifier
        # ------------------------------------------------------------------ #
        fused_channels = aspp_channels + low_level_reduced  # 256 + 48 = 304
        self.decoder = nn.Sequential(
            nn.Conv2d(fused_channels, aspp_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(aspp_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(aspp_channels, aspp_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(aspp_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(aspp_channels, num_classes, 1, bias=False),
        )

        # ------------------------------------------------------------------ #
        # Loss
        # ------------------------------------------------------------------ #
        self.criterion = SegmentationLoss(n_classes=num_classes, loss_type="ce", ignore_idx=255)

        # Weight initialisation (mirrors VainF reference)
        self._init_weights()

    # ---------------------------------------------------------------------- #
    # Weight init
    # ---------------------------------------------------------------------- #

    def _init_weights(self) -> None:
        """Kaiming normal for Conv2d; constant 1/0 for BN."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # ---------------------------------------------------------------------- #
    # Forward
    # ---------------------------------------------------------------------- #

    def forward(
        self,
        features: list[torch.Tensor],
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Run DeepLabV3+ forward pass.

        Args:
            features: Feature pyramid ``[C2, C3, C4, C5]`` from the backbone.
                Each tensor has shape ``[B, C_i, H_i, W_i]``.
            targets: Optional segmentation mask ``[B, H, W]`` (integer class
                ids; 255 = ignore index).  Must be provided in training mode to
                compute the loss.

        Returns:
            In train mode with targets provided:
                ``(logits, loss)`` — logits shape ``[B, num_classes, H, W]``;
                loss is a scalar.
            Otherwise:
                ``logits`` — shape ``[B, num_classes, H, W]``.

        Notes:
            ``H`` and ``W`` are the full input spatial dimensions.  Internally
            the decoder operates at stride 4; the final ×4 upsample uses
            ``scale_factor=4`` (valid for input sizes divisible by 4).
        """
        # ---- high-level feature → ASPP ----------------------------------
        aspp_in = features[self._aspp_index]
        aspp_out = self.aspp(aspp_in)

        # ---- low-level feature → project --------------------------------
        low = features[self._decoder_index]
        low_projected = self.low_level_project(low)

        # ---- upsample ASPP output to low-level spatial size -------------
        aspp_upsampled = F.interpolate(
            aspp_out,
            size=low_projected.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        # ---- fuse and classify ------------------------------------------
        fused = torch.cat([low_projected, aspp_upsampled], dim=1)
        logits = self.decoder(fused)  # [B, num_classes, H/4, W/4]

        # ---- final upsample to input resolution (×4) --------------------
        # low-level feature is at stride 4, so ×4 recovers full resolution.
        # scale_factor=4 is exact for input sizes divisible by 4.
        logits = F.interpolate(logits, scale_factor=4, mode="bilinear", align_corners=False)

        # ---- loss (training only) ----------------------------------------
        if self.training and targets is not None:
            loss = self.criterion(logits, targets.long())
            return logits, loss

        return logits


__all__ = ["DeepLabV3Head"]
