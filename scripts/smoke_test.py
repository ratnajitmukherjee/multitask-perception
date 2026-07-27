"""Smoke-test harness for the multitask perception model matrix.

This CLI harness enumerates a matrix of ``task x backbone x head x input-size``
combinations, builds each model programmatically (no YAML), and exercises both
an evaluation forward pass and a training forward+backward pass with synthetic
inputs and targets.  It is intended as an end-to-end sanity check that every
backbone/head pairing constructs, runs, and produces finite, differentiable
losses.

The harness intentionally avoids ``engine/*`` (trainer/inference are known to be
broken); it drives ``build_model`` and the model's ``forward`` directly.

Matrix (default NUM_CLASSES: detection 10, segmentation 19):
    * detection    : 6 backbones x {CenterNet, NanoDet} x 3 sizes         =  36
    * segmentation : 6 backbones x {DeepLabV3, ESPNetV2, SegFormer} x 3   =  54
    * multitask    : 6 backbones x 2 det x 3 seg x 3 sizes                = 108
    Total                                                                  = 198

Per cell:
    EVAL  : ``model.eval()`` + ``no_grad`` on ``randn(EVAL_BATCH, 3, S, S)``;
            asserts segmentation logits are ``[B, C, S, S]`` and/or detection
            output is a list of ``B`` Container objects.
    TRAIN : ``model.train()`` on ``randn(TRAIN_BATCH, 3, S, S)`` with synthetic
            seg masks and/or detection targets; asserts every loss is finite and
            ``backward()`` on the total loss succeeds.

Each cell is isolated in try/except so one failure does not halt the matrix.

Example:
    poetry run python scripts/smoke_test.py --tasks detection \\
        --backbones hardnet68 --sizes 384 --jsonl /tmp/smoke.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from yacs.config import CfgNode as CN

from multitask_perception.config import get_cfg_defaults
from multitask_perception.config.head_configs import seg_sub_cfg_dict, sub_cfg_dict
from multitask_perception.modeling.build import build_model

# --------------------------------------------------------------------------- #
# Matrix definitions
# --------------------------------------------------------------------------- #

# Backbone name -> C2-C5 OUT_CHANNELS (set explicitly to avoid auto-fill guesses).
BACKBONE_OUT_CHANNELS: dict[str, tuple[int, int, int, int]] = {
    "hardnet68": (128, 320, 640, 1024),
    "hardnet85": (192, 320, 720, 1280),
    "vovnet27_slim": (128, 256, 384, 512),
    "vovnet39": (256, 512, 768, 1024),
    "mobilenet_v3_large": (24, 40, 112, 960),
    "mobilenet_v3_small": (16, 24, 48, 576),
}

ALL_BACKBONES: list[str] = list(BACKBONE_OUT_CHANNELS.keys())
ALL_DET_HEADS: list[str] = ["CenterNet", "NanoDet"]
ALL_SEG_HEADS: list[str] = ["DeepLabV3", "ESPNetV2", "SegFormer"]
ALL_SIZES: list[int] = [384, 512, 768]
ALL_TASKS: list[str] = ["detection", "segmentation", "multitask"]

DEFAULT_DET_CLASSES: int = 10
DEFAULT_SEG_CLASSES: int = 19
SEG_IGNORE_INDEX: int = 255
MAX_OBJS: int = 128  # CenterNet sparse-target capacity


# --------------------------------------------------------------------------- #
# Config construction (programmatic; mirrors train.py merge order)
# --------------------------------------------------------------------------- #


def _centernet_extra_cfg(num_classes: int) -> CN:
    """Build the CenterNet head-specific config sub-tree.

    The empty ``centernet_cfg`` gate does not provide the deconv/predictor keys
    the head reads; they are supplied here as nested ``CfgNode`` sub-trees
    (YACS rejects plain ``dict`` values).

    Args:
        num_classes: Number of detection classes; also the heatmap channel count.

    Returns:
        A ``MODEL.HEADS.DETECTION``-rooted CfgNode ready to merge.
    """
    extra = CN(new_allowed=True)
    extra.MODEL = CN(new_allowed=True)
    extra.MODEL.HEADS = CN(new_allowed=True)
    extra.MODEL.HEADS.DETECTION = CN(new_allowed=True)

    head_config = CN(new_allowed=True)
    head_config.hm = num_classes
    head_config.wh = 2
    head_config.reg = 2
    extra.MODEL.HEADS.DETECTION.HEAD_CONFIG = head_config

    loss_weights = CN(new_allowed=True)
    loss_weights.hm = 1.0
    loss_weights.wh = 0.1
    loss_weights.reg = 1.0
    extra.MODEL.HEADS.DETECTION.LOSS_WEIGHTS = loss_weights

    extra.MODEL.HEADS.DETECTION.NUM_DECONV_LAYERS = 3
    extra.MODEL.HEADS.DETECTION.DECONV_LAYER_CONFIG = [512, 256, 128]
    extra.MODEL.HEADS.DETECTION.DECONV_KERNEL = [4, 4, 4]
    extra.MODEL.HEADS.DETECTION.HEAD_CONV = 128
    return extra


def build_cfg(
    *,
    backbone: str,
    image_size: int,
    det_head: str | None,
    seg_head: str | None,
    det_classes: int,
    seg_classes: int,
) -> CN:
    """Build a frozen config for a single matrix cell, programmatically.

    Mirrors ``train.py`` merge order: defaults -> detection sub-config ->
    segmentation sub-config -> cell overrides -> freeze.

    Args:
        backbone: Backbone name (key of ``BACKBONE_OUT_CHANNELS``).
        image_size: Square input side length in pixels (divisible by 32).
        det_head: Detection head name, or ``None`` to disable detection.
        seg_head: Segmentation head name, or ``None`` to disable segmentation.
        det_classes: Number of detection classes.
        seg_classes: Number of segmentation classes.

    Returns:
        A frozen yacs ``CfgNode`` ready for ``build_model``.

    Raises:
        ValueError: If neither task is enabled or the backbone is unknown.
    """
    if backbone not in BACKBONE_OUT_CHANNELS:
        raise ValueError(f"Unknown backbone: {backbone}")
    if det_head is None and seg_head is None:
        raise ValueError("At least one of det_head / seg_head must be set")

    cfg = get_cfg_defaults()

    enabled: list[str] = []
    if det_head is not None:
        enabled.append("detection")
    if seg_head is not None:
        enabled.append("segmentation")
    cfg.TASK.ENABLED = enabled

    cfg.MODEL.DEVICE = "cpu"  # overridden at runtime via .to(device); build stays cheap
    cfg.MODEL.BACKBONE.NAME = backbone
    cfg.MODEL.BACKBONE.OUT_CHANNELS = BACKBONE_OUT_CHANNELS[backbone]
    cfg.INPUT.IMAGE_SIZE = image_size

    if det_head is not None:
        cfg.MODEL.HEADS.DETECTION.NAME = det_head
        cfg.MODEL.HEADS.DETECTION.NUM_CLASSES = det_classes
        cfg.merge_from_other_cfg(sub_cfg_dict[det_head.lower()])
        if det_head.lower() == "centernet":
            cfg.merge_from_other_cfg(_centernet_extra_cfg(det_classes))

    if seg_head is not None:
        cfg.MODEL.HEADS.SEGMENTATION.NAME = seg_head
        cfg.MODEL.HEADS.SEGMENTATION.NUM_CLASSES = seg_classes
        cfg.merge_from_other_cfg(seg_sub_cfg_dict[seg_head.lower()])

    cfg.freeze()
    return cfg


# --------------------------------------------------------------------------- #
# Synthetic target builders (integrated from Wave 2 workers A/B)
# --------------------------------------------------------------------------- #


def _gaussian_2d(shape: tuple[int, int], sigma: float = 1.0) -> np.ndarray:
    """Return a 2D unnormalized Gaussian kernel of the given shape."""
    m, n = ((ss - 1.0) / 2.0 for ss in shape)
    y, x = np.ogrid[-m : m + 1, -n : n + 1]
    kernel = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    kernel[kernel < np.finfo(kernel.dtype).eps * kernel.max()] = 0
    return kernel


def _gaussian_radius(det_size: tuple[int, int], min_overlap: float = 0.7) -> float:
    """Compute the CenterNet Gaussian splat radius for a box size."""
    height, width = det_size
    a1 = 1
    b1 = height + width
    r1 = (b1 + math.sqrt(b1**2 - 4 * width * height * (1 - min_overlap) / (1 + min_overlap))) / 2
    a2 = 4
    b2 = 2 * (height + width)
    r2 = (b2 + math.sqrt(b2**2 - 16 * (1 - min_overlap) * width * height)) / 2
    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    r3 = (b3 + math.sqrt(b3**2 - 4 * a3 * (min_overlap - 1) * width * height)) / 2
    return min(r1, r2, r3)


def _draw_umich_gaussian(heatmap: np.ndarray, center: np.ndarray, radius: int) -> None:
    """Splat a Gaussian peak into ``heatmap`` at ``center`` (in-place, np.maximum)."""
    diameter = 2 * radius + 1
    gaussian = _gaussian_2d((diameter, diameter), sigma=diameter / 6.0)
    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape[:2]
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)
    masked_heatmap = heatmap[y - top : y + bottom, x - left : x + right]
    masked_gaussian = gaussian[radius - top : radius + bottom, radius - left : radius + right]
    if min(masked_heatmap.shape) > 0 and min(masked_gaussian.shape) > 0:
        np.maximum(masked_heatmap, masked_gaussian, out=masked_heatmap)


def make_centernet_targets(
    cfg: CN,
    batch_size: int,
    image_size: int,
    num_classes: int,
    device: torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    """Build synthetic-but-valid CenterNet targets for a train-mode forward pass.

    The CenterNet loss calculator expects ``targets["boxes"]`` to be a
    pre-rendered heatmap dict; it does NOT rasterize raw boxes internally.  This
    replicates the dataset-time ``CenterNetHeadTransform``: it renders Gaussian
    heatmaps and populates the sparse index arrays (wh, reg, ind, reg_mask).

    The head operates at down_ratio=4 (C5 stride-32 through 3 x stride-2
    deconvs), so target resolution is ``image_size // 4``.

    Args:
        cfg: Frozen config (unused; accepted for builder-signature symmetry).
        batch_size: Number of images in the batch.
        image_size: Square input side length in pixels.
        num_classes: Number of detection classes (== heatmap channel count).
        device: Torch device for the returned tensors.

    Returns:
        ``{"boxes": {"hm", "wh", "reg", "ind", "reg_mask"}}`` where ``hm`` is
        ``[B, num_classes, H, W]`` float32 and the sparse arrays are
        ``[B, MAX_OBJS, ...]`` with ``H = W = image_size // 4``.
    """
    del cfg  # unused; kept for symmetry with other builders
    output_h = image_size // 4
    output_w = image_size // 4
    num_boxes_per_image = 4

    hm = np.zeros((batch_size, num_classes, output_h, output_w), dtype=np.float32)
    wh = np.zeros((batch_size, MAX_OBJS, 2), dtype=np.float32)
    reg = np.zeros((batch_size, MAX_OBJS, 2), dtype=np.float32)
    ind = np.zeros((batch_size, MAX_OBJS), dtype=np.int64)
    reg_mask = np.zeros((batch_size, MAX_OBJS), dtype=np.uint8)

    for b in range(batch_size):
        for k in range(num_boxes_per_image):
            cls_id = k % num_classes
            x1_n = 0.10 + k * 0.08
            y1_n = 0.10 + k * 0.07
            x2_n = x1_n + 0.18
            y2_n = y1_n + 0.18

            bx1, by1 = x1_n * output_w, y1_n * output_h
            bx2, by2 = x2_n * output_w, y2_n * output_h
            w_hm, h_hm = bx2 - bx1, by2 - by1
            if w_hm <= 0 or h_hm <= 0:
                continue

            center = np.array([(bx1 + bx2) / 2.0, (by1 + by2) / 2.0], dtype=np.float32)
            center_int = center.astype(np.int32)
            center_int[0] = int(np.clip(center_int[0], 0, output_w - 1))
            center_int[1] = int(np.clip(center_int[1], 0, output_h - 1))

            radius = max(0, int(_gaussian_radius((math.ceil(h_hm), math.ceil(w_hm)))))
            _draw_umich_gaussian(hm[b, cls_id], center_int, radius)

            wh[b, k] = [w_hm, h_hm]
            ind[b, k] = int(center_int[1]) * output_w + int(center_int[0])
            reg[b, k] = center - center_int
            reg_mask[b, k] = 1

    return {
        "boxes": {
            "hm": torch.from_numpy(hm).to(device),
            "wh": torch.from_numpy(wh).to(device),
            "reg": torch.from_numpy(reg).to(device),
            "ind": torch.from_numpy(ind).to(device),
            "reg_mask": torch.from_numpy(reg_mask).to(device),
        }
    }


def make_nanodet_targets(
    cfg: CN,
    batch_size: int,
    image_size: int,
    num_classes: int,
    device: torch.device,
) -> dict[str, list[np.ndarray]]:
    """Build synthetic-but-valid NanoDet train targets for model.forward().

    NanoDet performs on-the-fly ATSS anchor assignment inside its loss; that
    code calls ``torch.from_numpy(...)`` on each per-image entry, so every entry
    MUST be a plain numpy array (not a torch tensor).

    Args:
        cfg: Frozen config (unused; accepted for builder-signature symmetry).
        batch_size: Number of images in the batch.
        image_size: Square input side length in pixels (divisible by 32).
        num_classes: Number of detection classes.
        device: Torch device (unused here; the loss moves arrays internally).

    Returns:
        ``{"boxes": list[np.ndarray], "labels": list[np.ndarray]}`` of length
        ``batch_size``; boxes are ``(N_i, 4)`` float32 xyxy pixel coords and
        labels are ``(N_i,)`` int64 in ``[0, num_classes)``.
    """
    del cfg, device  # unused; the loss handles device placement internally
    rng = np.random.default_rng(seed=42)
    boxes_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for _ in range(batch_size):
        num_boxes = 3
        x1 = rng.uniform(0, image_size * 0.7, size=num_boxes).astype(np.float32)
        y1 = rng.uniform(0, image_size * 0.7, size=num_boxes).astype(np.float32)
        w = rng.uniform(10, image_size * 0.3, size=num_boxes).astype(np.float32)
        h = rng.uniform(10, image_size * 0.3, size=num_boxes).astype(np.float32)
        x2 = np.clip(x1 + w, 0, image_size).astype(np.float32)
        y2 = np.clip(y1 + h, 0, image_size).astype(np.float32)

        boxes = np.stack([x1, y1, x2, y2], axis=1)
        labels = rng.integers(0, num_classes, size=num_boxes).astype(np.int64)
        boxes_list.append(boxes)
        labels_list.append(labels)

    return {"boxes": boxes_list, "labels": labels_list}


def make_seg_mask(
    batch_size: int,
    image_size: int,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a synthetic segmentation mask ``[B, H, W]`` (int64) with ignore patches.

    Values are class ids in ``[0, num_classes)`` with a few 255 (ignore) patches
    sprinkled in, matching the loss's ignore_index handling.

    Args:
        batch_size: Number of images.
        image_size: Square side length in pixels.
        num_classes: Number of segmentation classes.
        device: Torch device for the returned tensor.

    Returns:
        Long tensor of shape ``[batch_size, image_size, image_size]``.
    """
    mask = torch.randint(0, num_classes, (batch_size, image_size, image_size), dtype=torch.long)
    # Sprinkle a couple of ignore-index (255) patches so the loss exercises its
    # ignore path but never sees an all-ignored mask (which returns 0.0).
    patch = max(4, image_size // 16)
    mask[:, :patch, :patch] = SEG_IGNORE_INDEX
    mask[:, -patch:, -patch:] = SEG_IGNORE_INDEX
    return mask.to(device)


def build_targets(
    cfg: CN,
    *,
    det_head: str | None,
    seg_head: str | None,
    batch_size: int,
    image_size: int,
    det_classes: int,
    seg_classes: int,
    device: torch.device,
) -> dict[str, Any]:
    """Assemble the combined train-target dict for the enabled tasks.

    Args:
        cfg: Frozen cell config.
        det_head: Detection head name or ``None``.
        seg_head: Segmentation head name or ``None``.
        batch_size: Train batch size.
        image_size: Square input side length.
        det_classes: Detection class count.
        seg_classes: Segmentation class count.
        device: Torch device.

    Returns:
        A targets dict combining detection keys (``boxes``/``labels``) and/or the
        segmentation key (``seg_mask``), as required by ``model.forward``.
    """
    targets: dict[str, Any] = {}
    if det_head == "CenterNet":
        targets.update(make_centernet_targets(cfg, batch_size, image_size, det_classes, device))
    elif det_head == "NanoDet":
        targets.update(make_nanodet_targets(cfg, batch_size, image_size, det_classes, device))
    if seg_head is not None:
        targets["seg_mask"] = make_seg_mask(batch_size, image_size, seg_classes, device)
    return targets


# --------------------------------------------------------------------------- #
# Loss aggregation (avoids CenterNet double-counting)
# --------------------------------------------------------------------------- #

# CenterNet emits a pre-weighted total under "loss" alongside its components
# ("hm_loss", "wh_loss", "off_loss"); summing the total with its components
# double-counts. We therefore add the total and DROP its components, but keep
# every other loss (e.g. "seg_loss" in a multitask cell) so all enabled tasks
# still contribute to the backward pass.
_CENTERNET_TOTAL_KEY: str = "loss"
_CENTERNET_COMPONENT_KEYS: frozenset[str] = frozenset({"hm_loss", "wh_loss", "off_loss"})


def aggregate_loss(losses: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reduce a combined loss dict to a single scalar for backward().

    Handles CenterNet's redundant total key without dropping other tasks: if
    ``"loss"`` (the weighted CenterNet total) is present, its component keys are
    excluded to avoid double-counting, but any non-CenterNet loss (e.g.
    ``"seg_loss"`` from a multitask cell) is still summed in. NanoDet and
    segmentation dicts have no total key, so their values are summed directly.

    Args:
        losses: Mapping of loss name to scalar tensor.

    Returns:
        A single scalar tensor suitable for ``.backward()``.

    Raises:
        ValueError: If ``losses`` is empty.
    """
    if not losses:
        raise ValueError("Empty loss dict; nothing to back-propagate")

    if _CENTERNET_TOTAL_KEY in losses:
        drop = _CENTERNET_COMPONENT_KEYS
        return sum(v for k, v in losses.items() if k not in drop)
    return sum(losses.values())


# --------------------------------------------------------------------------- #
# Per-cell execution
# --------------------------------------------------------------------------- #


@dataclass
class Cell:
    """A single matrix cell to exercise."""

    task: str
    backbone: str
    image_size: int
    det_head: str | None
    seg_head: str | None

    def label(self) -> str:
        """Return a compact human-readable label for this cell."""
        heads = "+".join(h for h in (self.det_head, self.seg_head) if h)
        return f"{self.task}/{self.backbone}/{heads}/{self.image_size}"


@dataclass
class CellResult:
    """The outcome of exercising one cell."""

    cell: Cell
    eval_pass: bool | None = None
    train_pass: bool | None = None
    error: str | None = None
    seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        """Serialize to a flat JSON-friendly record."""
        return {
            "task": self.cell.task,
            "backbone": self.cell.backbone,
            "image_size": self.cell.image_size,
            "det_head": self.cell.det_head,
            "seg_head": self.cell.seg_head,
            "eval_pass": self.eval_pass,
            "train_pass": self.train_pass,
            "error": self.error,
            "seconds": round(self.seconds, 3),
            **self.extra,
        }

    def ok(self) -> bool:
        """Return True if the cell passed every stage that was run."""
        if self.error is not None:
            return False
        stages = [s for s in (self.eval_pass, self.train_pass) if s is not None]
        return all(stages) and bool(stages)


def _assert_eval_outputs(
    cell: Cell, outputs: dict[str, Any], batch_size: int, seg_classes: int, size: int
) -> None:
    """Validate eval-mode outputs; raise AssertionError on any mismatch."""
    if cell.seg_head is not None:
        logits = outputs["segmentation"]
        assert isinstance(logits, torch.Tensor), "seg output is not a tensor"
        assert logits.shape == (batch_size, seg_classes, size, size), (
            f"seg logits shape {tuple(logits.shape)} != " f"{(batch_size, seg_classes, size, size)}"
        )
    if cell.det_head is not None:
        det = outputs["detection"]
        assert isinstance(det, list), f"det output is {type(det).__name__}, expected list"
        assert len(det) == batch_size, f"det list len {len(det)} != batch {batch_size}"


def run_cell(
    cell: Cell,
    *,
    device: torch.device,
    eval_batch: int,
    train_batch: int,
    det_classes: int,
    seg_classes: int,
    skip_eval: bool,
    skip_train: bool,
) -> CellResult:
    """Build and exercise a single matrix cell (eval and/or train).

    All errors are captured; the caller decides how to report and continue.

    Args:
        cell: The cell specification.
        device: Torch device to run on.
        eval_batch: Batch size for the eval pass.
        train_batch: Batch size for the train pass (>= 2 for BatchNorm).
        det_classes: Detection class count.
        seg_classes: Segmentation class count.
        skip_eval: If True, skip the eval stage.
        skip_train: If True, skip the train stage.

    Returns:
        A populated :class:`CellResult`.
    """
    result = CellResult(cell=cell)
    start = time.perf_counter()
    model = None
    try:
        cfg = build_cfg(
            backbone=cell.backbone,
            image_size=cell.image_size,
            det_head=cell.det_head,
            seg_head=cell.seg_head,
            det_classes=det_classes,
            seg_classes=seg_classes,
        )
        model = build_model(cfg).to(device)

        # ---- EVAL --------------------------------------------------------
        if not skip_eval:
            model.eval()
            images = torch.randn(eval_batch, 3, cell.image_size, cell.image_size, device=device)
            with torch.no_grad():
                outputs, _, _ = model(images)
            _assert_eval_outputs(cell, outputs, eval_batch, seg_classes, cell.image_size)
            result.eval_pass = True
            del images, outputs

        # ---- TRAIN -------------------------------------------------------
        if not skip_train:
            model.train()
            images = torch.randn(train_batch, 3, cell.image_size, cell.image_size, device=device)
            targets = build_targets(
                cfg,
                det_head=cell.det_head,
                seg_head=cell.seg_head,
                batch_size=train_batch,
                image_size=cell.image_size,
                det_classes=det_classes,
                seg_classes=seg_classes,
                device=device,
            )
            _, losses, _ = model(images, targets=targets)
            assert losses, "train forward returned an empty loss dict"
            for name, value in losses.items():
                assert torch.is_tensor(value), f"loss '{name}' is not a tensor"
                assert torch.isfinite(value).all(), f"loss '{name}' is not finite: {value}"
            total = aggregate_loss(losses)
            total.backward()
            grad_ok = any(
                p.grad is not None for p in model.backbone.parameters() if p.requires_grad
            )
            assert grad_ok, "no backbone parameter received a gradient"
            result.train_pass = True
            result.extra["loss_keys"] = sorted(losses.keys())
            del images, targets, losses, total

    except Exception as exc:  # noqa: BLE001 — matrix must continue on any failure
        result.error = str(exc).splitlines()[0][:300] if str(exc) else repr(exc)[:300]
    finally:
        if model is not None:
            del model
        gc.collect()
        result.seconds = time.perf_counter() - start
    return result


# --------------------------------------------------------------------------- #
# Matrix enumeration
# --------------------------------------------------------------------------- #


def enumerate_cells(
    *,
    tasks: list[str],
    backbones: list[str],
    det_heads: list[str],
    seg_heads: list[str],
    sizes: list[int],
) -> list[Cell]:
    """Enumerate all matrix cells for the requested filters.

    Args:
        tasks: Subset of ``{detection, segmentation, multitask}``.
        backbones: Backbone names.
        det_heads: Detection head names.
        seg_heads: Segmentation head names.
        sizes: Input sizes.

    Returns:
        The ordered list of cells (detection, then segmentation, then multitask).
    """
    cells: list[Cell] = []
    for size in sizes:
        if "detection" in tasks:
            for backbone in backbones:
                for det in det_heads:
                    cells.append(Cell("detection", backbone, size, det_head=det, seg_head=None))
        if "segmentation" in tasks:
            for backbone in backbones:
                for seg in seg_heads:
                    cells.append(Cell("segmentation", backbone, size, det_head=None, seg_head=seg))
        if "multitask" in tasks:
            for backbone in backbones:
                for det in det_heads:
                    for seg in seg_heads:
                        cells.append(Cell("multitask", backbone, size, det_head=det, seg_head=seg))
    return cells


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def print_summary(results: list[CellResult]) -> int:
    """Print a per-(task x size) pass/fail table and return the failure count.

    Args:
        results: All cell results.

    Returns:
        Number of failed cells.
    """
    tasks = sorted({r.cell.task for r in results})
    sizes = sorted({r.cell.image_size for r in results})

    print("\n" + "=" * 60)
    print("SMOKE TEST SUMMARY (pass / total)")
    print("=" * 60)
    header = "task".ljust(14) + "".join(f"{s:>12}" for s in sizes) + f"{'TOTAL':>12}"
    print(header)
    print("-" * len(header))

    total_fail = 0
    for task in tasks:
        row = task.ljust(14)
        task_pass = task_total = 0
        for size in sizes:
            cells = [r for r in results if r.cell.task == task and r.cell.image_size == size]
            passed = sum(1 for r in cells if r.ok())
            task_pass += passed
            task_total += len(cells)
            row += f"{f'{passed}/{len(cells)}':>12}"
        row += f"{f'{task_pass}/{task_total}':>12}"
        total_fail += task_total - task_pass
        print(row)

    grand_pass = sum(1 for r in results if r.ok())
    print("-" * len(header))
    print(f"{'GRAND TOTAL'.ljust(14)}{'':>{12 * len(sizes)}}{f'{grand_pass}/{len(results)}':>12}")

    if total_fail:
        print("\nFAILURES:")
        for r in results:
            if not r.ok():
                print(f"  [FAIL] {r.cell.label()}  ->  {r.error or 'stage assertion failed'}")
    print("=" * 60)
    return total_fail


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _resolve_device(requested: str) -> torch.device:
    """Resolve the ``--device`` flag (``auto`` picks cuda if available)."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the smoke-test harness."""
    parser = argparse.ArgumentParser(description="Multitask perception smoke-test matrix.")
    parser.add_argument("--tasks", nargs="+", default=ALL_TASKS, choices=ALL_TASKS)
    parser.add_argument("--backbones", nargs="+", default=ALL_BACKBONES, choices=ALL_BACKBONES)
    parser.add_argument("--det-heads", nargs="+", default=ALL_DET_HEADS, choices=ALL_DET_HEADS)
    parser.add_argument("--seg-heads", nargs="+", default=ALL_SEG_HEADS, choices=ALL_SEG_HEADS)
    parser.add_argument("--sizes", nargs="+", type=int, default=ALL_SIZES)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--train-batch", type=int, default=2)
    parser.add_argument("--det-classes", type=int, default=DEFAULT_DET_CLASSES)
    parser.add_argument("--seg-classes", type=int, default=DEFAULT_SEG_CLASSES)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--jsonl", default=None, help="Append one JSON record per cell here.")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the smoke-test matrix and return a process exit code."""
    args = parse_args(argv)
    device = _resolve_device(args.device)

    if args.train_batch < 2 and not args.skip_train:
        print("WARNING: train-batch < 2 breaks train-mode BatchNorm; forcing 2.", file=sys.stderr)
        args.train_batch = 2

    cells = enumerate_cells(
        tasks=args.tasks,
        backbones=args.backbones,
        det_heads=args.det_heads,
        seg_heads=args.seg_heads,
        sizes=sorted(args.sizes),
    )

    print(
        f"Running {len(cells)} cells on {device} "
        f"(eval_batch={args.eval_batch}, train_batch={args.train_batch})"
    )

    jsonl_fh = open(args.jsonl, "a", encoding="utf-8") if args.jsonl else None
    results: list[CellResult] = []
    try:
        for idx, cell in enumerate(cells, start=1):
            result = run_cell(
                cell,
                device=device,
                eval_batch=args.eval_batch,
                train_batch=args.train_batch,
                det_classes=args.det_classes,
                seg_classes=args.seg_classes,
                skip_eval=args.skip_eval,
                skip_train=args.skip_train,
            )
            results.append(result)
            status = "PASS" if result.ok() else "FAIL"
            detail = "" if result.ok() else f"  :: {result.error or 'assertion'}"
            print(
                f"[{idx:>3}/{len(cells)}] {status}  {cell.label():<48} "
                f"({result.seconds:6.1f}s){detail}",
                flush=True,
            )
            if jsonl_fh is not None:
                jsonl_fh.write(json.dumps(result.to_record()) + "\n")
                jsonl_fh.flush()
    finally:
        if jsonl_fh is not None:
            jsonl_fh.close()

    failures = print_summary(results)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
