"""
Detection evaluation dispatch. Currently COCO-style mAP via pycocotools,
which covers BDD100K-in-COCO-format and COCO itself.
"""
import json
import logging
import os
from typing import Any

from multitask_perception.data.datasets.coco import COCODataset

logger = logging.getLogger(__name__)

_STAT_NAMES = ("mAP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")


def evaluate(cfg: Any, dataset, predictions, output_dir: str, **kwargs) -> dict:
    """
    Evaluate detection predictions against a dataset's ground truth.

    Args:
        cfg: Full config (input size used to rescale boxes).
        dataset: The evaluation dataset.
        predictions: List of detection Containers indexed by dataset index
            (boxes xyxy at IMAGE_SIZE scale, labels contiguous 0-based, scores).
        output_dir: Directory for result artifacts.

    Returns:
        {"metrics": {...}} — COCO bbox AP stats.
    """
    if isinstance(dataset, COCODataset):
        return coco_evaluation(cfg, dataset, predictions, output_dir)
    raise NotImplementedError(
        f"No evaluator for dataset type {type(dataset).__name__}. "
        f"Supported: COCODataset."
    )


def coco_evaluation(cfg: Any, dataset: COCODataset, predictions, output_dir: str) -> dict:
    from pycocotools.cocoeval import COCOeval

    input_size = float(cfg.INPUT.IMAGE_SIZE)
    coco_results = []
    for index, prediction in enumerate(predictions):
        if prediction is None or len(prediction["boxes"]) == 0:
            continue
        img_info = dataset.get_img_info(index)
        w_scale = img_info["width"] / input_size
        h_scale = img_info["height"] / input_size

        boxes = prediction["boxes"].numpy()
        labels = prediction["labels"].numpy()
        scores = prediction["scores"].numpy()

        for box, label, score in zip(boxes, labels, scores):
            x1, y1, x2, y2 = box
            coco_results.append(
                {
                    "image_id": img_info["id"],
                    "category_id": dataset.contiguous_id_to_coco_id[int(label)],
                    "bbox": [
                        float(x1 * w_scale),
                        float(y1 * h_scale),
                        float((x2 - x1) * w_scale),
                        float((y2 - y1) * h_scale),
                    ],
                    "score": float(score),
                }
            )

    if not coco_results:
        logger.warning("No detections produced; returning zero metrics.")
        return {"metrics": {name: 0.0 for name in _STAT_NAMES}}

    result_file = os.path.join(output_dir, "bbox_results.json")
    with open(result_file, "w") as f:
        json.dump(coco_results, f)

    coco_dt = dataset.coco.loadRes(result_file)
    coco_eval = COCOeval(dataset.coco, coco_dt, iouType="bbox")
    # Restrict evaluation to the images we actually predicted on (the dataset
    # may have dropped annotation-less images at train time, not here, but a
    # smoke/synthetic run can evaluate a subset).
    coco_eval.params.imgIds = [dataset.get_img_info(i)["id"] for i in range(len(dataset))]
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    metrics = {name: float(coco_eval.stats[i]) for i, name in enumerate(_STAT_NAMES)}
    logger.info("COCO bbox metrics: %s", metrics)
    return {"metrics": metrics}
