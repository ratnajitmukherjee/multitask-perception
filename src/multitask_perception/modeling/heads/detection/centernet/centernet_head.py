# ------------------------------------------------------------------------------
# Portions of this code are from
# CornerNet (https://github.com/princeton-vl/CornerNet)
# NOTE:Implementation of CenterNet Head in Multitask Framework
# ------------------------------------------------------------------------------

import torch.nn as nn

from multitask_perception.modeling import registry
from multitask_perception.modeling.heads.detection.centernet.centernet_inference import (
    centernet_eval_process,
)
from multitask_perception.modeling.heads.detection.centernet.centernet_loss_calculator import (
    CtdetLoss,
)
from multitask_perception.modeling.heads.detection.centernet.centernet_predictor import (
    CenterNetHeadPredictor,
)
from multitask_perception.modeling.heads.detection.centernet.decode import (
    centernet_post_process,
)


@registry.HEADS.register("CenterNetHead")
class CenterNetHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # initializing the CenterNet Head
        self.centernet_pred = CenterNetHeadPredictor(cfg)
        self.centernet_loss = CtdetLoss(cfg)

    def forward(self, features, targets=None):
        # CenterNet operates on the deepest feature map (C5, stride 32); the
        # predictor's deconv stack upsamples it back to stride 4.
        input_feature = features[-1]
        if input_feature is None:
            assert "ERROR: Input Feature not found in backbone"
        output_features = self.centernet_pred(input_feature)
        if self.training:
            return self._forward_train(output_features, targets)
        else:
            return self._forward_test(output_features[0])

    def _forward_train(self, output_features, targets):
        loss_stats = self.centernet_loss(output_features, targets)
        return output_features[0], loss_stats

    def _forward_test(self, output_features):
        onnx_export = self.cfg.EXPORT == "onnx"
        if onnx_export:
            raise NotImplementedError(
                "CenterNet ONNX export is not supported: the CenternetHelper "
                "TensorRT operators were never ported to this repo. Run with "
                "EXPORT='' for standard PyTorch inference."
            )

        bboxes, clses, scores, width, height = centernet_eval_process(
            output_features, self.cfg.INPUT.IMAGE_SIZE, onnx_export
        )
        detections = centernet_post_process(bboxes, clses, scores, self.cfg.INPUT.IMAGE_SIZE)

        return detections, {}
