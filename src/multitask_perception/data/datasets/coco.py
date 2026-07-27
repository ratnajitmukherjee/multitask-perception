"""
COCO-format detection dataset (works for BDD100K converted to COCO, COCO 2017,
and any other COCO-style annotation file).

Contract with the rest of the pipeline:
    __getitem__ -> (image_tensor, targets_dict, index)
    - image_tensor: float32 [3, S, S] (transform pipeline output)
    - targets_dict (train, NanoDet): {"boxes": float32 (N, 4) xyxy pixels at
      IMAGE_SIZE scale, "labels": int64 (N,) contiguous 0-based class ids}
    - targets_dict (train, CenterNet): {"boxes": {hm, wh, reg, ind, reg_mask}}
      (the head transform pre-renders heatmaps from percent-coordinate boxes)
    - targets_dict (eval): {} — evaluation reads ground truth from the COCO
      annotation file directly, keyed by the returned dataset index.
"""
import logging
import os

import cv2
import numpy as np
import torch.utils.data

logger = logging.getLogger(__name__)


class COCODataset(torch.utils.data.Dataset):
    def __init__(
        self,
        data_dir: str,
        ann_file: str,
        transform=None,
        target_transform=None,
        remove_empty: bool = False,
        image_format: str = "RGB",
    ):
        from pycocotools.coco import COCO

        self.data_dir = data_dir
        self.ann_file = ann_file
        self.transform = transform
        self.target_transform = target_transform
        self.image_format = image_format
        self.coco = COCO(ann_file)

        ids = sorted(self.coco.imgs.keys())
        if remove_empty:
            # Training on images without boxes gives NanoDet/CenterNet nothing
            # to assign; drop them up front.
            ids = [i for i in ids if len(self.coco.getAnnIds(imgIds=i, iscrowd=None)) > 0]
            dropped = len(self.coco.imgs) - len(ids)
            if dropped:
                logger.info("COCODataset: dropped %d images without annotations", dropped)
        self.ids = ids

        cat_ids = sorted(self.coco.getCatIds())
        self.coco_id_to_contiguous_id = {c: i for i, c in enumerate(cat_ids)}
        self.contiguous_id_to_coco_id = {i: c for c, i in self.coco_id_to_contiguous_id.items()}
        self.class_names = tuple(c["name"] for c in self.coco.loadCats(cat_ids))

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        boxes, labels = self._get_annotation(image_id)
        image = self._read_image(image_id)
        seg_mask = None

        if self.transform is not None:
            image, boxes, labels, seg_mask = self.transform(image, boxes, labels, seg_mask)

        targets = {}
        if self.target_transform is not None:
            first, second = self.target_transform(boxes, labels)
            if isinstance(first, dict):
                # CenterNetHeadTransform -> (heatmap dict, []); the loss reads
                # targets["boxes"]["hm"] etc. after default_collate stacks them.
                targets = {"boxes": first}
            else:
                # NanoDetTargetTransform -> (boxes, labels) numpy arrays. The
                # augmentations can filter every box out; keep shapes stable.
                targets = {
                    "boxes": np.asarray(first, dtype=np.float32).reshape(-1, 4),
                    "labels": np.asarray(second, dtype=np.int64).reshape(-1),
                }
        return image, targets, index

    def get_img_info(self, index: int) -> dict:
        image_id = self.ids[index]
        info = self.coco.imgs[image_id]
        return {"id": image_id, "width": info["width"], "height": info["height"]}

    def _get_annotation(self, image_id: int):
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = [a for a in self.coco.loadAnns(ann_ids) if a.get("iscrowd", 0) == 0]
        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w < 1 or h < 1:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.coco_id_to_contiguous_id[ann["category_id"]])
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        return boxes, labels

    def _read_image(self, image_id: int) -> np.ndarray:
        file_name = self.coco.imgs[image_id]["file_name"]
        path = os.path.join(self.data_dir, file_name)
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        if self.image_format == "RGB":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
