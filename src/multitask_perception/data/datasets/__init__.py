"""
Dataset construction: resolves DATASETS.TRAIN/TEST names through the catalog
and instantiates the matching dataset class.
"""
import logging
from typing import Any

from torch.utils.data import ConcatDataset, Dataset

from multitask_perception.data.datasets.catalog import DatasetCatalog
from multitask_perception.data.datasets.coco import COCODataset

logger = logging.getLogger(__name__)

_DATASET_FACTORIES = {
    "COCODataset": COCODataset,
}


def build_dataset(
    dataset_list: list[str],
    cfg: Any,
    transform=None,
    target_transform=None,
    is_train: bool = True,
) -> list[Dataset]:
    """
    Build datasets from a list of catalog names.

    Args:
        dataset_list: Names from DATASETS.TRAIN or DATASETS.TEST.
        cfg: Full config (dataset root, image format, class-count validation).
        transform: Image transform pipeline.
        target_transform: Head-specific target transform (train only).
        is_train: Training mode; concatenates datasets and drops empty images.

    Returns:
        Training: single-element list with the (possibly concatenated) dataset.
        Evaluation: one dataset per name.
    """
    if not dataset_list:
        raise ValueError(
            "No datasets configured. Set DATASETS.TRAIN / DATASETS.TEST in the YAML."
        )

    datasets = []
    for name in dataset_list:
        spec = DatasetCatalog.get(name, cfg)
        factory = _DATASET_FACTORIES[spec["factory"]]
        dataset = factory(
            transform=transform,
            target_transform=target_transform,
            remove_empty=is_train,
            image_format=cfg.INPUT.FORMAT,
            **spec["args"],
        )
        _validate_num_classes(cfg, name, dataset)
        logger.info("Dataset %s: %d images", name, len(dataset))
        datasets.append(dataset)

    if not is_train:
        return datasets
    if len(datasets) > 1:
        return [ConcatDataset(datasets)]
    return datasets


def _validate_num_classes(cfg: Any, name: str, dataset: Dataset) -> None:
    """Fail fast when the annotation categories disagree with the config."""
    if "detection" not in cfg.TASK.ENABLED:
        return
    num_classes = getattr(dataset, "num_classes", None)
    configured = cfg.MODEL.HEADS.DETECTION.NUM_CLASSES
    if num_classes is not None and num_classes != configured:
        raise ValueError(
            f"Dataset {name!r} has {num_classes} categories "
            f"({getattr(dataset, 'class_names', '?')}) but "
            f"MODEL.HEADS.DETECTION.NUM_CLASSES = {configured}. "
            f"Update the YAML to match the annotation file."
        )
