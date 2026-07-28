"""
Class-name lists for per-class metric display (--precision_display).
Keyed by the --dataset_type CLI argument.
"""

segmentation_classes = {
    "bdd": [
        "road", "sidewalk", "building", "wall", "fence", "pole",
        "traffic light", "traffic sign", "vegetation", "terrain", "sky",
        "person", "rider", "car", "truck", "bus", "train", "motorcycle",
        "bicycle",
    ],
    "cityscapes": [
        "road", "sidewalk", "building", "wall", "fence", "pole",
        "traffic light", "traffic sign", "vegetation", "terrain", "sky",
        "person", "rider", "car", "truck", "bus", "train", "motorcycle",
        "bicycle",
    ],
}

detection_classes = {
    "bdd": [
        "pedestrian", "rider", "car", "truck", "bus", "train",
        "motorcycle", "bicycle", "traffic light", "traffic sign",
    ],
}
