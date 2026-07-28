"""
Dataset catalog: maps dataset names (used in DATASETS.TRAIN/VAL/TEST) to
on-disk locations relative to the dataset root.

Root resolution order:
    1. cfg.DATASETS.PATH (set it in the experiment YAML)
    2. MTP_DATASETS_ROOT environment variable
    3. "datasets/" relative to the current working directory (repo root)

Expected BDD100K (COCO format) layout under the root:

    <root>/bdd100k/
        images/100k/train/*.jpg          (or images/train/)
        images/100k/val/*.jpg            (or images/val/)
        annotations/det_train_coco.json  (alternates accepted, see catalog)
        annotations/det_val_coco.json

Each catalog entry lists candidate relative paths; the first one that exists
on disk wins, so common converter output names all work without renaming.
"""
import os
from typing import Any


_DEFAULT_ROOT = "datasets"


class DatasetCatalog:
    DATASETS: dict[str, dict[str, Any]] = {
        "bdd100k_train": {
            "factory": "COCODataset",
            "data_dir": (
                "bdd100k/images/100k/train",
                "bdd100k/images/train",
            ),
            "ann_file": (
                "bdd100k/annotations/det_train_coco.json",
                "bdd100k/annotations/det_train_cocofmt.json",
                "bdd100k/annotations/instances_train.json",
                "bdd100k/labels/det_20/det_train_cocofmt.json",
            ),
        },
        "bdd100k_val": {
            "factory": "COCODataset",
            "data_dir": (
                "bdd100k/images/100k/val",
                "bdd100k/images/val",
            ),
            "ann_file": (
                "bdd100k/annotations/det_val_coco.json",
                "bdd100k/annotations/det_val_cocofmt.json",
                "bdd100k/annotations/instances_val.json",
                "bdd100k/labels/det_20/det_val_cocofmt.json",
            ),
        },
        "coco_2017_train": {
            "factory": "COCODataset",
            "data_dir": ("coco/train2017",),
            "ann_file": ("coco/annotations/instances_train2017.json",),
        },
        "coco_2017_val": {
            "factory": "COCODataset",
            "data_dir": ("coco/val2017",),
            "ann_file": ("coco/annotations/instances_val2017.json",),
        },
    }

    @staticmethod
    def resolve_root(cfg: Any) -> str:
        """Resolve the dataset root directory (see module docstring for order)."""
        configured = getattr(cfg.DATASETS, "PATH", "") if cfg is not None else ""
        if configured:
            return configured
        return os.environ.get("MTP_DATASETS_ROOT", _DEFAULT_ROOT)

    @staticmethod
    def get(name: str, cfg: Any = None) -> dict[str, Any]:
        """
        Resolve a dataset name to concrete factory arguments.

        Args:
            name: Catalog entry name (e.g. "bdd100k_train").
            cfg: Config used to resolve the dataset root (optional).

        Returns:
            Dict with "factory" (class name) and "args" (data_dir, ann_file).

        Raises:
            KeyError: If the name is not in the catalog.
            FileNotFoundError: If none of the candidate paths exist, with every
                attempted absolute path listed so the fix is obvious.
        """
        if name not in DatasetCatalog.DATASETS:
            raise KeyError(
                f"Unknown dataset: {name!r}. "
                f"Available datasets: {sorted(DatasetCatalog.DATASETS.keys())}. "
                f"Add new entries in multitask_perception/data/datasets/catalog.py."
            )
        entry = DatasetCatalog.DATASETS[name]
        root = DatasetCatalog.resolve_root(cfg)
        data_dir = _first_existing(root, entry["data_dir"], name, "image directory")
        ann_file = _first_existing(root, entry["ann_file"], name, "annotation file")
        return {
            "factory": entry["factory"],
            "args": {"data_dir": data_dir, "ann_file": ann_file},
        }


def _first_existing(root: str, candidates: tuple[str, ...], name: str, kind: str) -> str:
    tried = []
    for rel in candidates:
        path = os.path.join(root, rel)
        if os.path.exists(path):
            return path
        tried.append(os.path.abspath(path))
    raise FileNotFoundError(
        f"Dataset {name!r}: no {kind} found under root {os.path.abspath(root)!r}. "
        f"Tried: {tried}. "
        f"Set DATASETS.PATH in your YAML (or MTP_DATASETS_ROOT env var) to the "
        f"directory that contains the dataset folder, and place files in one of "
        f"the expected locations above."
    )
