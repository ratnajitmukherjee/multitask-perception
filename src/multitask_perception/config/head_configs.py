"""
Head-specific configuration nodes.

Each head (detection or segmentation) may introduce its own config keys (e.g.
NanoDet needs PAN/REG_MAX/STRIDES; DeepLabV3 needs ASPP settings). These
sub-configs use new_allowed=True so that YAML experiment files can add
arbitrary keys without modifying defaults.

- sub_cfg_dict maps LOWERCASE detection head names to their CfgNode.
  Entry points look up sub_cfg_dict[det_name.lower()] and merge it before
  merge_from_file.
- seg_sub_cfg_dict maps LOWERCASE segmentation head names to their CfgNode.
  Entry points look up seg_sub_cfg_dict[seg_name.lower()] and merge it before
  merge_from_file, mirroring the detection flow.

All name lookups in this codebase are case-insensitive: consumers must lower()
the configured name before indexing either dict.
"""
from yacs.config import CfgNode as CN


# CenterNet: empty node, all keys come from the YAML config
centernet_cfg = CN(new_allowed=True)

# NanoDet: provides defaults for detection head and loss sub-configs
nanodet_cfg = CN(new_allowed=True)
nanodet_cfg.MODEL = CN(new_allowed=True)
nanodet_cfg.MODEL.HEADS = CN(new_allowed=True)
nanodet_cfg.MODEL.HEADS.DETECTION = CN(new_allowed=True)
nanodet_cfg.MODEL.HEADS.DETECTION.FEAT_CHANNELS = 96
nanodet_cfg.MODEL.HEADS.DETECTION.STACKED_CONVS = 2
nanodet_cfg.MODEL.HEADS.DETECTION.SHARE_CLS_REG = True
nanodet_cfg.MODEL.HEADS.DETECTION.REG_MAX = 7
nanodet_cfg.MODEL.HEADS.DETECTION.STRIDES = [8, 16, 32]
nanodet_cfg.MODEL.HEADS.DETECTION.NORM_CFG_TYPE = "BN"
nanodet_cfg.MODEL.HEADS.DETECTION.PAN = CN(new_allowed=True)
nanodet_cfg.MODEL.HEADS.DETECTION.PAN.OUT_CHANNELS = 96
nanodet_cfg.MODEL.HEADS.DETECTION.LOSS = CN(new_allowed=True)
nanodet_cfg.MODEL.HEADS.DETECTION.LOSS.OCTAVE_BASE_SCALE = 5
nanodet_cfg.MODEL.HEADS.DETECTION.LOSS.SCALES_PER_OCTAVE = 1


# Mapping from LOWERCASE detection head name to its sub-config.
# Look up with MODEL.HEADS.DETECTION.NAME.lower().
sub_cfg_dict = {
    "centernet": centernet_cfg,
    "nanodet": nanodet_cfg,
}


# --------------------------------------------------------------------------- #
# Segmentation head sub-configs (real heads land in Wave 1; this is the config
# foundation only). Each merges into MODEL.HEADS.SEGMENTATION.
# --------------------------------------------------------------------------- #
def _seg_cfg() -> CN:
    """Build a MODEL.HEADS.SEGMENTATION-rooted new_allowed node."""
    node = CN(new_allowed=True)
    node.MODEL = CN(new_allowed=True)
    node.MODEL.HEADS = CN(new_allowed=True)
    node.MODEL.HEADS.SEGMENTATION = CN(new_allowed=True)
    return node


# DeepLabV3: ASPP + decoder. ASPP_INDEX/DECODER_INDEX are auto-derived (-1/0)
# rather than hard-coded per config.
deeplabv3_cfg = _seg_cfg()
deeplabv3_cfg.MODEL.HEADS.SEGMENTATION.OUTPUT_STRIDE = 16
deeplabv3_cfg.MODEL.HEADS.SEGMENTATION.ASPP_INDEX = -1  # auto (deepest feature)
deeplabv3_cfg.MODEL.HEADS.SEGMENTATION.DECODER_INDEX = 0  # auto (shallowest feature)
deeplabv3_cfg.MODEL.HEADS.SEGMENTATION.ASPP_CHANNELS = 256
deeplabv3_cfg.MODEL.HEADS.SEGMENTATION.LOW_LEVEL_CHANNELS_REDUCED = 48
deeplabv3_cfg.MODEL.HEADS.SEGMENTATION.ATROUS_RATES = (6, 12, 18)
deeplabv3_cfg.MODEL.HEADS.SEGMENTATION.DROPOUT = 0.5

# SegFormer: lightweight all-MLP decoder.
segformer_cfg = _seg_cfg()
segformer_cfg.MODEL.HEADS.SEGMENTATION.EMBED_DIM = 256
segformer_cfg.MODEL.HEADS.SEGMENTATION.DROPOUT = 0.1

# ESPNetV2: efficient pyramidal decoder.
espnetv2_cfg = _seg_cfg()
espnetv2_cfg.MODEL.HEADS.SEGMENTATION.BASE_DEC_PLANES = 16
espnetv2_cfg.MODEL.HEADS.SEGMENTATION.PROJ_PLANES = 0  # auto
espnetv2_cfg.MODEL.HEADS.SEGMENTATION.PYR_POOL_SCALES = (2.0, 1.5, 1.0, 0.5, 0.1)


# Mapping from LOWERCASE segmentation head name to its sub-config.
# segformer_b0 aliases segformer's config.
seg_sub_cfg_dict = {
    "deeplabv3": deeplabv3_cfg,
    "segformer": segformer_cfg,
    "segformer_b0": segformer_cfg,
    "espnetv2": espnetv2_cfg,
}
