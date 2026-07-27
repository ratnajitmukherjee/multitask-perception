import logging
import os
import time

import torch
import torch.utils.data
from tqdm import tqdm
import numpy as np

from multitask_perception.data.build import make_data_loader
from multitask_perception.data.datasets.evaluation import evaluate
from multitask_perception.utils.confusion_matrix import ConfusionMatrix

from multitask_perception.utils import dist_util, mkdir
from multitask_perception.utils.dist_util import synchronize, is_main_process
from multitask_perception.data.datasets.dataset_class_names import segmentation_classes


def _accumulate_predictions_from_multiple_gpus(predictions_per_gpu):
    all_predictions = dist_util.all_gather(predictions_per_gpu)
    if not dist_util.is_main_process():
        return
    # merge the list of dicts
    predictions = {}
    for p in all_predictions:
        predictions.update(p)
    # convert a dict where the key is the index in a list
    image_ids = list(sorted(predictions.keys()))
    if len(image_ids) != image_ids[-1] + 1:
        logger = logging.getLogger("Object Detection.inference")
        logger.warning(
            "Number of images that were gathered from multiple processes is not "
            "a contiguous set. Some images might be missing from the evaluation"
        )

    # convert to a list
    predictions = [predictions[i] for i in image_ids]
    return predictions


def compute_on_dataset(cfg, model, data_loader, device, precision_display):
    has_detection = "detection" in cfg.TASK.ENABLED
    has_segmentation = "segmentation" in cfg.TASK.ENABLED

    conf_mat = None
    if has_segmentation:
        if not cfg.DATALOADER.INCLUDE_BACKGROUND:
            classes = int(cfg.MODEL.HEADS.SEGMENTATION.NUM_CLASSES) + 1
        else:
            classes = int(cfg.MODEL.HEADS.SEGMENTATION.NUM_CLASSES)
        conf_mat = ConfusionMatrix(classes)

    detection_pred_dict = {}
    cpu_device = torch.device("cpu")
    for batch in tqdm(data_loader):
        images, targets, image_ids = batch
        with torch.no_grad():
            # model.forward returns (outputs, losses, temporal_state)
            outputs, _, _ = model(images.to(device))

        if has_detection:
            det_outputs = [o.to(cpu_device) for o in outputs["detection"]]
            detection_pred_dict.update(
                {int(img_id): result for img_id, result in zip(image_ids, det_outputs)}
            )

        # Segmentation metrics need ground-truth masks; detection-only
        # datasets yield no eval targets, so guard on both.
        if has_segmentation and conf_mat is not None and targets is not None:
            seg_targets = targets.to(device)
            conf_mat.update(seg_targets.flatten(), outputs["segmentation"].argmax(1).flatten())

    seg_dict = None
    if conf_mat is not None:
        seg_dict = dict()
        acc_global, mean_iou, class_wise_iou = conf_mat.get_metrics()
        seg_dict["pix_acc"] = acc_global
        seg_dict["mean_iou"] = mean_iou
        if precision_display is True:
            seg_dict["class_iou"] = class_wise_iou

    return detection_pred_dict, seg_dict


def get_inference_time(model, data_loader, device, test_it=501):
    run_time = []
    data_sampler = iter(data_loader)
    use_cuda_events = device.type == "cuda" and torch.cuda.is_available()

    with torch.no_grad():
        for i in range(test_it):
            try:
                images, targets, image_ids = next(data_sampler)
            except StopIteration:
                data_sampler = iter(data_loader)
                images, targets, image_ids = next(data_sampler)
            images = images.to(device)

            if use_cuda_events:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                start.record()
                model(images)
                end.record()
                torch.cuda.synchronize()
                run_time.append(start.elapsed_time(end))
            else:
                t0 = time.perf_counter()
                model(images)
                run_time.append((time.perf_counter() - t0) * 1000.0)

    run_time = run_time[1:]
    avg_run_time = np.mean(run_time)

    return avg_run_time


def inference(
    cfg,
    model,
    data_loader,
    dataset_name,
    device,
    get_inf_time=False,
    output_folder=None,
    use_cached=False,
    **kwargs,
):
    dataset = data_loader.dataset
    logger = logging.getLogger("Object Detection.inference")
    logger.info("Evaluating {} dataset({} images):".format(dataset_name, len(dataset)))
    predictions_path = os.path.join(output_folder, "predictions.pth")

    inf_time = 0

    if get_inf_time:
        inf_time = get_inference_time(model, data_loader, device)
        logger.info("Model Inference Time: {} ms".format(inf_time))

    if use_cached and os.path.exists(predictions_path):
        predictions = torch.load(predictions_path, map_location="cpu")
        seg_dict = None
    else:
        precision_display = kwargs.get("precision_display")
        det_predictions, seg_dict = compute_on_dataset(
            cfg, model, data_loader, device, precision_display
        )
        synchronize()
        predictions = _accumulate_predictions_from_multiple_gpus(det_predictions)
    if not is_main_process():
        return None
    if output_folder and predictions:
        torch.save(predictions, predictions_path)

    if "detection" in cfg.TASK.ENABLED and predictions:
        det_dict = evaluate(
            cfg, dataset=dataset, predictions=predictions, output_dir=output_folder, **kwargs
        )
    else:
        det_dict = {"metrics": {}}
    return inf_time, det_dict, seg_dict


@torch.no_grad()
def do_evaluation(cfg, model, distributed, get_inf_time=False, **kwargs):
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module
    model.eval()
    device = torch.device(cfg.MODEL.DEVICE)
    data_loaders_val = make_data_loader(cfg, is_train=False, distributed=distributed)
    eval_results = []
    inf_speed_results = []
    logger = logging.getLogger("Object Detection.inference")
    for dataset_name, data_loader in zip(cfg.DATASETS.TEST, data_loaders_val):
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference", dataset_name)
        if not os.path.exists(output_folder):
            mkdir(output_folder)
        result = inference(
            cfg, model, data_loader, dataset_name, device, get_inf_time, output_folder, **kwargs
        )
        if result is None:  # non-main process in distributed eval
            continue
        inf_time, eval_result, seg_result = result
        inf_speed_results.append(inf_time)

        if seg_result is not None:
            logger.info("Pixel Acc: {0}".format(round(seg_result["pix_acc"], 2)))
            logger.info("Mean IOU: {0}".format(round(seg_result["mean_iou"], 2)))
            if kwargs.get("precision_display") and "class_iou" in seg_result:
                # class wise IoU in case of precision display
                seg_classes = segmentation_classes.get(kwargs.get("dataset_type", ""), [])
                for seg_class, class_iou in zip(seg_classes, seg_result["class_iou"]):
                    logger.info("Category IOU {0} : {1}".format(seg_class, round(class_iou, 2)))
            eval_result["metrics"].update(seg_result)
        eval_results.append(eval_result)
    return inf_speed_results, eval_results
