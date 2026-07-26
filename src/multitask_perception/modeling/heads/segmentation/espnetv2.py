"""
ESPNetV2 segmentation head.

Real decoder implementation following the EdgeNets reference
(sacmehta/EdgeNets, model/segmentation/espnetv2.py).

Decoder cascade (C5 → C2, then ×4 upsample to input resolution):

    C5  ──► PyrPool(C5, dec[0]=4B) ─────────────────────────────────────┐
                                                                         │
    C4  ─[EfficientPWConv(C4,4B)]──► add ──► BR ──► PyrPool(4B, dec[1]=3B) ──┐
                                                                               │
    C3  ─[EfficientPWConv(C3,3B)]──► add ──► BR ──► PyrPool(3B, dec[2]=2B) ──┐
                                                                               │
    C2  ─[EfficientPWConv(C2,2B)]──► add ──► BR ──► PyrPool(2B, num_cls,     │
                                                              last_layer_br=False)
                                                                               │
    logits ──► ×4 bilinear upsample ──► [B, num_cls, H_in, W_in]

Reference fidelity:
  - Merge op: element-wise ADD (not concat), faithful to EdgeNets.
  - proj_planes: min(num_classes // 2, base_dec_planes), shared across all
    four EfficientPyrPool calls, matching the reference exactly.
  - BR (BN+PReLU) applied after each skip merge, before the next PyrPool,
    matching bu_br_l2/l3/l4 in the reference (no BR before the first PyrPool).
  - Upsampling: size-based F.interpolate in the decoder cascade; ×4
    scale_factor only for the final stride-4 → input resolution step.
  - Bug guard: a fresh list(pyr_pool_scales) is passed to every
    EfficientPyrPool so EfficientPyrPool.__init__'s in-place sort cannot
    corrupt a shared list.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from multitask_perception.modeling.layers.efficient_pt import EfficientPWConv
from multitask_perception.modeling.layers.efficient_pyramid_pool import EfficientPyrPool
from multitask_perception.modeling.layers.espnetv2_utils import BR
from multitask_perception.modeling.losses.segmentation_loss import SegmentationLoss


class ESPNetV2Head(nn.Module):
    """ESPNetV2 segmentation decoder head.

    Implements the bottom-up decoder cascade from the EdgeNets reference.
    Each stage applies EfficientPyrPool on the current feature map, then
    upsamples and merges the next shallower encoder skip via EfficientPWConv
    (element-wise addition) before feeding into the following stage.

    Args:
        cfg: YACS configuration node.  Required keys under
             ``MODEL.HEADS.SEGMENTATION``:

             * ``NUM_CLASSES``      (int)   — number of output classes.
             * ``BASE_DEC_PLANES``  (int)   — base decoder channel count *B*;
               decoder planes are [4B, 3B, 2B, num_classes].
             * ``PROJ_PLANES``      (int)   — projection channels inside each
               EfficientPyrPool.  When 0 (default) the value is
               ``min(num_classes // 2, B)`` matching the EdgeNets default.
             * ``PYR_POOL_SCALES``  (tuple) — scales for EfficientPyrPool,
               default (2.0, 1.5, 1.0, 0.5, 0.1).

             ``MODEL.BACKBONE.OUT_CHANNELS`` must be a 4-tuple (C2, C3, C4, C5).
    """

    def __init__(self, cfg) -> None:
        super().__init__()

        # ------------------------------------------------------------------ #
        # Read config
        # ------------------------------------------------------------------ #
        out_channels = cfg.MODEL.BACKBONE.OUT_CHANNELS  # (C2, C3, C4, C5)
        c2, c3, c4, c5 = (int(c) for c in out_channels)

        num_classes: int = int(cfg.MODEL.HEADS.SEGMENTATION.NUM_CLASSES)
        base_b: int = int(cfg.MODEL.HEADS.SEGMENTATION.BASE_DEC_PLANES)  # B
        proj_planes_cfg: int = int(cfg.MODEL.HEADS.SEGMENTATION.PROJ_PLANES)
        pyr_pool_scales = list(cfg.MODEL.HEADS.SEGMENTATION.PYR_POOL_SCALES)

        self.num_classes = num_classes

        # Decoder channel widths: [4B, 3B, 2B, num_classes]
        dec: list[int] = [4 * base_b, 3 * base_b, 2 * base_b, num_classes]

        # proj_planes: EdgeNets uses min(classes // 2, base_dec_planes) when
        # not explicitly overridden.
        if proj_planes_cfg == 0:
            proj_planes: int = min(num_classes // 2, base_b)
            # Guard: proj_planes must be >= 1 for CBR to be valid.
            proj_planes = max(proj_planes, 1)
        else:
            proj_planes = proj_planes_cfg

        # ------------------------------------------------------------------ #
        # Stage 1: PyrPool on C5 → dec[0] channels
        # ------------------------------------------------------------------ #
        self.pyr_pool_l1 = EfficientPyrPool(
            in_planes=c5,
            proj_planes=proj_planes,
            out_planes=dec[0],
            scales=list(pyr_pool_scales),  # fresh copy — avoids in-place sort bug
        )

        # ------------------------------------------------------------------ #
        # Stage 2: upsample + C4 skip + BR + PyrPool → dec[1] channels
        # ------------------------------------------------------------------ #
        self.skip_proj_c4 = EfficientPWConv(c4, dec[0])
        self.br_l2 = BR(dec[0])
        self.pyr_pool_l2 = EfficientPyrPool(
            in_planes=dec[0],
            proj_planes=proj_planes,
            out_planes=dec[1],
            scales=list(pyr_pool_scales),  # fresh copy
        )

        # ------------------------------------------------------------------ #
        # Stage 3: upsample + C3 skip + BR + PyrPool → dec[2] channels
        # ------------------------------------------------------------------ #
        self.skip_proj_c3 = EfficientPWConv(c3, dec[1])
        self.br_l3 = BR(dec[1])
        self.pyr_pool_l3 = EfficientPyrPool(
            in_planes=dec[1],
            proj_planes=proj_planes,
            out_planes=dec[2],
            scales=list(pyr_pool_scales),  # fresh copy
        )

        # ------------------------------------------------------------------ #
        # Stage 4: upsample + C2 skip + BR + PyrPool → num_classes channels
        # (last_layer_br=False: raw logits, no BN+PReLU on the output)
        # ------------------------------------------------------------------ #
        self.skip_proj_c2 = EfficientPWConv(c2, dec[2])
        self.br_l4 = BR(dec[2])
        self.pyr_pool_l4 = EfficientPyrPool(
            in_planes=dec[2],
            proj_planes=proj_planes,
            out_planes=num_classes,
            scales=list(pyr_pool_scales),  # fresh copy
            last_layer_br=False,
        )

        # ------------------------------------------------------------------ #
        # Loss
        # ------------------------------------------------------------------ #
        self.criterion = SegmentationLoss(
            n_classes=num_classes,
            loss_type="ce",
            ignore_idx=255,
        )

    # ---------------------------------------------------------------------- #
    # Forward
    # ---------------------------------------------------------------------- #

    def forward(
        self,
        features: list[torch.Tensor],
        targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the ESPNetV2 decoder cascade.

        Args:
            features: List of four feature maps ``[C2, C3, C4, C5]`` at
                strides 4 / 8 / 16 / 32 respectively.
            targets:  Ground-truth segmentation mask ``[B, H, W]`` of dtype
                long (ignore_index=255).  Required only in training mode.

        Returns:
            Training: ``(logits, loss)`` where *logits* is
            ``[B, num_classes, H_in, W_in]`` and *loss* is a scalar.

            Eval: ``logits`` tensor ``[B, num_classes, H_in, W_in]``.
        """
        c2_feat, c3_feat, c4_feat, c5_feat = features

        # ---- Stage 1: deep feature → dec[0] channels -------------------- #
        x = self.pyr_pool_l1(c5_feat)

        # ---- Stage 2: upsample to C4, merge C4 skip, PyrPool ------------- #
        x = F.interpolate(x, size=c4_feat.shape[2:], mode="bilinear", align_corners=False)
        x = x + self.skip_proj_c4(c4_feat)
        x = self.br_l2(x)
        x = self.pyr_pool_l2(x)

        # ---- Stage 3: upsample to C3, merge C3 skip, PyrPool ------------- #
        x = F.interpolate(x, size=c3_feat.shape[2:], mode="bilinear", align_corners=False)
        x = x + self.skip_proj_c3(c3_feat)
        x = self.br_l3(x)
        x = self.pyr_pool_l3(x)

        # ---- Stage 4: upsample to C2, merge C2 skip, PyrPool ------------- #
        x = F.interpolate(x, size=c2_feat.shape[2:], mode="bilinear", align_corners=False)
        x = x + self.skip_proj_c2(c2_feat)
        x = self.br_l4(x)
        x = self.pyr_pool_l4(x)  # [B, num_classes, H/4, W/4]

        # ---- Final ×4 upsample to input resolution ----------------------- #
        logits = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)

        if self.training and targets is not None:
            loss = self.criterion(logits, targets.long())
            return logits, loss

        return logits


__all__ = ["ESPNetV2Head"]
