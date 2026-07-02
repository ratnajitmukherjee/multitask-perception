"""
SegFormer all-MLP decode head — real implementation.

Reference: Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation
with Transformers", NeurIPS 2021, arXiv:2105.15203.
Official code: https://github.com/NVlabs/SegFormer (mmseg/models/decode_heads/segformer_head.py)

Fidelity notes
--------------
The NVlabs/mmseg reference uses an ``MLP`` module that:
    1. Flattens spatial dims → shape ``[B, H*W, C_in]``
    2. Applies ``nn.Linear(C_in, embed_dim)``
    3. Reshapes back to ``[B, embed_dim, H, W]``

A ``nn.Conv2d(C_in, embed_dim, kernel_size=1)`` is **mathematically identical**:
it applies the same learned weight matrix independently to every spatial position
without any spatial mixing (no padding, stride=1, kernel=1×1).  We use the
``Conv2d(1×1)`` form here because it avoids the reshape dance and integrates
cleanly with the rest of the convolutional decoder, while producing exactly the
same outputs as the linear formulation.

Pipeline (follows the reference exactly):
    1. Per-level linear projection (Conv1×1) → ``embed_dim`` channels.
    2. Upsample levels C3/C4/C5 to C2 resolution (stride-4 map) via
       bilinear interpolation (size-based, no scale_factor).
    3. Concatenate all 4 maps → ``4 * embed_dim`` channels.
    4. Fuse: Conv1×1 → BN → ReLU → Dropout2d.
    5. Classify: Conv1×1 → ``num_classes`` logits.
    6. Upsample logits ×4 → full input resolution (stride-4 map is already at
       H/4 × W/4, so a ×4 upsample recovers the original H × W).
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from multitask_perception.modeling.losses.segmentation_loss import SegmentationLoss


class SegFormerHead(nn.Module):
    """SegFormer all-MLP decode head.

    Decodes a 4-level feature pyramid ``[C2, C3, C4, C5]`` (strides 4/8/16/32)
    produced by any of the supported backbones and outputs per-pixel class logits
    at the original input resolution.

    The per-level ``nn.Conv2d(..., kernel_size=1)`` projections are equivalent to
    the ``nn.Linear`` projections used in the original mmseg reference — see module
    docstring for details.

    Args:
        cfg: YACS config node.  Reads:
            ``cfg.MODEL.BACKBONE.OUT_CHANNELS``     — (C2, C3, C4, C5) ints
            ``cfg.MODEL.HEADS.SEGMENTATION.NUM_CLASSES`` — number of output classes
            ``cfg.MODEL.HEADS.SEGMENTATION.EMBED_DIM``  — projection width (default 256)
            ``cfg.MODEL.HEADS.SEGMENTATION.DROPOUT``    — dropout prob (default 0.1)
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__()

        out_channels: tuple[int, ...] = tuple(cfg.MODEL.BACKBONE.OUT_CHANNELS)
        if len(out_channels) != 4:
            raise ValueError(
                f"SegFormerHead expects exactly 4 backbone output channels "
                f"(C2,C3,C4,C5), got {len(out_channels)}: {out_channels}"
            )

        num_classes: int = cfg.MODEL.HEADS.SEGMENTATION.NUM_CLASSES
        embed_dim: int = cfg.MODEL.HEADS.SEGMENTATION.EMBED_DIM  # default 256
        dropout: float = cfg.MODEL.HEADS.SEGMENTATION.DROPOUT  # default 0.1

        # ------------------------------------------------------------------
        # Step 1 — per-level linear projection (Conv1×1 ≡ per-pixel Linear)
        # ------------------------------------------------------------------
        # One projection per pyramid level; channels come from out_channels so
        # the head generalises across all backbone variants without hardcoding.
        self.proj_c2 = nn.Conv2d(out_channels[0], embed_dim, kernel_size=1, bias=False)
        self.proj_c3 = nn.Conv2d(out_channels[1], embed_dim, kernel_size=1, bias=False)
        self.proj_c4 = nn.Conv2d(out_channels[2], embed_dim, kernel_size=1, bias=False)
        self.proj_c5 = nn.Conv2d(out_channels[3], embed_dim, kernel_size=1, bias=False)

        # ------------------------------------------------------------------
        # Step 2 — fusion block (Conv1×1 → BN → ReLU)
        # ------------------------------------------------------------------
        self.fuse_conv = nn.Conv2d(4 * embed_dim, embed_dim, kernel_size=1, bias=False)
        self.fuse_bn = nn.BatchNorm2d(embed_dim)
        self.fuse_relu = nn.ReLU(inplace=True)

        # ------------------------------------------------------------------
        # Step 3 — dropout + classifier
        # ------------------------------------------------------------------
        self.dropout = nn.Dropout2d(p=dropout)
        self.classifier = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

        # ------------------------------------------------------------------
        # Loss
        # ------------------------------------------------------------------
        self.criterion = SegmentationLoss(n_classes=num_classes, loss_type="ce", ignore_idx=255)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        features: list[torch.Tensor],
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Decode a 4-level feature pyramid to full-resolution class logits.

        Args:
            features: ``[C2, C3, C4, C5]`` — feature maps at strides 4/8/16/32.
                Shapes: ``[B, c_i, H/s_i, W/s_i]``.
            targets: Ground-truth segmentation mask ``[B, H, W]`` (integer class
                ids, 255 = ignore index).  Required during training.

        Returns:
            Training (``self.training and targets is not None``):
                ``(logits [B, num_classes, H, W], scalar loss)``
            Inference:
                ``logits [B, num_classes, H, W]``
        """
        c2, c3, c4, c5 = features  # unpack in order (stride 4 → stride 32)

        # -- Step 1: project each level to embed_dim --
        p2 = self.proj_c2(c2)  # [B, embed_dim, H/4,  W/4 ]
        p3 = self.proj_c3(c3)  # [B, embed_dim, H/8,  W/8 ]
        p4 = self.proj_c4(c4)  # [B, embed_dim, H/16, W/16]
        p5 = self.proj_c5(c5)  # [B, embed_dim, H/32, W/32]

        # -- Step 2: upsample C3/C4/C5 to C2's spatial size (size-based) --
        ref_size = p2.shape[2:]  # (H/4, W/4)
        p3 = F.interpolate(p3, size=ref_size, mode="bilinear", align_corners=False)
        p4 = F.interpolate(p4, size=ref_size, mode="bilinear", align_corners=False)
        p5 = F.interpolate(p5, size=ref_size, mode="bilinear", align_corners=False)

        # -- Step 3: concatenate → [B, 4*embed_dim, H/4, W/4] --
        fused = torch.cat([p2, p3, p4, p5], dim=1)

        # -- Step 4: fuse (Conv1×1 → BN → ReLU → Dropout2d) --
        fused = self.fuse_conv(fused)
        fused = self.fuse_bn(fused)
        fused = self.fuse_relu(fused)
        fused = self.dropout(fused)

        # -- Step 5: classify --
        logits = self.classifier(fused)  # [B, num_classes, H/4, W/4]

        # -- Step 6: upsample ×4 to full input resolution --
        # The fused map is at stride-4 (H/4 × W/4).  Inputs use spatial sizes
        # divisible by 4 (384, 512, 768), so ×4 recovers the original H × W
        # exactly without needing to know the input size explicitly.
        logits = F.interpolate(logits, scale_factor=4, mode="bilinear", align_corners=False)

        if self.training and targets is not None:
            loss = self.criterion(logits, targets.long())
            return logits, loss

        return logits


__all__ = ["SegFormerHead"]
