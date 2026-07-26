# ------------------------------------------------------------------------------
# Portions of this code are from
# EdgeNets (https://github.com/sacmehta/EdgeNets)
# NOTE:Implementation of ESPNetv2 Segmentation Loss in Multitask Framework
# ------------------------------------------------------------------------------
import torch
from torch import nn


class SegmentationLoss(nn.Module):
    def __init__(
        self,
        n_classes=21,
        loss_type="ce",
        ignore_idx=255,
        class_wts=None,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.n_classes = n_classes
        self.ignore_idx = ignore_idx
        self.smooth = 1e-6
        self.class_wts = class_wts

        if self.loss_type == "bce":
            self.loss_fn = nn.BCEWithLogitsLoss(weight=self.class_wts)
        else:
            self.loss_fn = nn.CrossEntropyLoss(ignore_index=self.ignore_idx, weight=self.class_wts)

    def convert_to_one_hot(self, x):
        n, h, w = x.size()
        # remove the 255 index
        x[x == self.ignore_idx] = self.n_classes
        x = x.unsqueeze(1)

        # convert to one hot vector (matches the target device)
        x_one_hot = torch.zeros(n, self.n_classes + 1, h, w, device=x.device)
        x_one_hot = x_one_hot.scatter_(1, x, 1)

        return x_one_hot[:, : self.n_classes, :, :].contiguous()

    def forward(self, inputs, target):
        # Derive the device from the logits so the target lands on the same
        # device regardless of CPU/GPU.
        ref = inputs[0] if isinstance(inputs, tuple) else inputs
        if isinstance(target, list):
            target = torch.stack(target)
        target = target.to(ref.device)

        # CrossEntropyLoss(ignore_index=...) yields NaN when every pixel is
        # ignored (mean over zero valid elements). Treat that degenerate batch
        # as a differentiable zero anchored to the logits; genuine numerical
        # NaNs from diverging training still propagate loudly.
        if self.loss_type != "bce" and not (target != self.ignore_idx).any():
            return (ref * 0.0).sum()

        if isinstance(inputs, tuple):
            tuple_len = len(inputs)
            assert tuple_len == 2
            loss = 0
            for i in range(tuple_len):
                if target.dim() == 3 and self.loss_type == "bce":
                    target = self.convert_to_one_hot(target)
                loss_ = self.loss_fn(inputs[i], target)
                loss += loss_
            return loss
        else:
            if target.dim() == 3 and self.loss_type == "bce":
                target = self.convert_to_one_hot(target)
            return self.loss_fn(inputs, target)
