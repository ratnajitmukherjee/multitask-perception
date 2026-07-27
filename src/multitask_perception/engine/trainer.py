import collections.abc
import datetime
import logging
import os
import time
import torch
import torch.distributed as dist

from multitask_perception.engine.inference import do_evaluation
from multitask_perception.utils import dist_util
from multitask_perception.utils.metric_logger import MetricLogger
from multitask_perception.utils.energy_meter import EnergyMeter
from contextlib import ExitStack

# CenterNet's loss calculator returns its weighted total under "loss" plus the
# individual components; summing everything would double-count. NanoDet and the
# segmentation/depth heads return components only.
_CENTERNET_TOTAL_KEY = "loss"
_CENTERNET_COMPONENT_KEYS = frozenset({"hm_loss", "wh_loss", "off_loss"})
_NON_DETECTION_KEYS = frozenset({"seg_loss", "depth_loss"})


def aggregate_loss(cfg, loss_dict):
    """Combine per-task losses into one scalar, applying MODEL.LOSS_WEIGHTS.

    Detection = every key that is not seg/depth; if CenterNet's total key is
    present its components are excluded to avoid double-counting.
    """
    det_keys = [k for k in loss_dict if k not in _NON_DETECTION_KEYS]
    if _CENTERNET_TOTAL_KEY in loss_dict:
        det_keys = [k for k in det_keys if k not in _CENTERNET_COMPONENT_KEYS]

    total = 0.0
    if det_keys:
        total = cfg.MODEL.LOSS_WEIGHTS.DETECTION * sum(loss_dict[k] for k in det_keys)
    if "seg_loss" in loss_dict:
        total = total + cfg.MODEL.LOSS_WEIGHTS.SEGMENTATION * loss_dict["seg_loss"]
    if "depth_loss" in loss_dict:
        total = total + cfg.MODEL.LOSS_WEIGHTS.DEPTH * loss_dict["depth_loss"]
    return total


def write_metric(eval_result, prefix, summary_writer, global_step):
    for key in eval_result:
        value = eval_result[key]
        tag = '{}/{}'.format(prefix, key)
        if isinstance(value, collections.abc.Mapping):
            write_metric(value, tag, summary_writer, global_step)
        else:
            summary_writer.add_scalar(tag, value, global_step=global_step)


def reduce_loss_dict(loss_dict):
    """
    Reduce the loss dictionary from all processes so that process with rank
    0 has the averaged results. Returns a dict with the same fields as
    loss_dict, after reduction.
    """
    world_size = dist_util.get_world_size()
    if world_size < 2:
        return loss_dict
    with torch.no_grad():
        loss_names = []
        all_losses = []
        for k in sorted(loss_dict.keys()):
            loss_names.append(k)
            all_losses.append(loss_dict[k])
        all_losses = torch.stack(all_losses, dim=0)
        dist.reduce(all_losses, dst=0)
        if dist.get_rank() == 0:
            # only main process gets accumulated, so only divide by
            # world_size in this case
            all_losses /= world_size
        reduced_losses = {k: v for k, v in zip(loss_names, all_losses)}
    return reduced_losses


def do_train(cfg, model,
             data_loader,
             optimizer,
             scheduler,
             checkpointer,
             device,
             arguments,
             args):
    logger = logging.getLogger(cfg.LOGGER.NAME + ".trainer")
    logger.info("Start training ...")
    meters = MetricLogger()

    model.train()
    save_to_disk = dist_util.get_rank() == 0
    if args.use_tensorboard and save_to_disk and args.local_rank == 0:
        import tensorboardX

        summary_writer = tensorboardX.SummaryWriter(log_dir=os.path.join(cfg.OUTPUT_DIR, 'tf_logs'))
    else:
        summary_writer = None

    max_iter = len(data_loader)
    start_iter = arguments["iteration"]
    start_training_time = time.time()
    end = time.time()

    with EnergyMeter(writer=summary_writer, dir=checkpointer.save_dir) if args.calc_energy else ExitStack():
        for iteration, (images, targets, _) in enumerate(data_loader, start_iter):
            iteration = iteration + 1
            arguments["iteration"] = iteration

            images = images.to(device)
            # Container.to() moves tensor values and leaves non-tensor entries
            # (NanoDet's per-image numpy boxes/labels, CenterNet's collated
            # heatmap dict) untouched; those are moved inside the losses.
            targets = targets.to(device)
            # model.forward returns (outputs, losses, temporal_state)
            _, loss_dict, _ = model(images, targets=targets)
            loss = aggregate_loss(cfg, loss_dict)
            # reduce losses over all GPUs for logging purposes
            loss_dict_reduced = reduce_loss_dict(loss_dict)
            losses_reduced = aggregate_loss(cfg, loss_dict_reduced)
            meters.update(total_loss=losses_reduced, **loss_dict_reduced)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            batch_time = time.time() - end
            end = time.time()
            meters.update(time=batch_time)
            if iteration % args.log_step == 0:
                eta_seconds = meters.time.global_avg * (max_iter - iteration)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                logger.info(
                    meters.delimiter.join([
                        "iter: {iter:06d}",
                        "epo: {epo:d}",
                        "lr: {lr:.9f}",
                        "ImShape: {ImShape[0]}, {ImShape[1]}",
                        '{meters}',
                        "eta: {eta}",
                        'mem: {mem}M',
                    ]).format(
                        iter=iteration,
                        epo=iteration // max(1, len(data_loader.dataset) // cfg.DATALOADER.BATCH_SIZE),
                        lr=optimizer.param_groups[0]['lr'],
                        ImShape=(images.data.size(2), images.data.size(3)),
                        meters=str(meters),
                        eta=eta_string,
                        mem=round(torch.cuda.max_memory_allocated() / 1024.0 / 1024.0)
                        if torch.cuda.is_available() else 0,
                    )
                )
                if summary_writer:
                    global_step = iteration
                    summary_writer.add_scalar('losses/total_loss', losses_reduced, global_step=global_step)
                    for loss_name, loss_item in loss_dict_reduced.items():
                        summary_writer.add_scalar('losses/{}'.format(loss_name), loss_item, global_step=global_step)
                    summary_writer.add_scalar('lr', optimizer.param_groups[0]['lr'], global_step=global_step)

            if iteration % args.save_step == 0:
                checkpointer.save("model_{:06d}".format(iteration), **arguments)

            if args.eval_step > 0 and iteration % args.eval_step == 0 and not iteration == max_iter:
                inf_time, eval_results = do_evaluation(cfg, model, distributed=args.distributed,
                                                       iteration=iteration, precision_display=args.precision_display,
                                                       iou_threshold=args.iou_threshold, dataset_type=args.dataset_type)
                if dist_util.get_rank() == 0 and summary_writer:
                    for eval_result, dataset in zip(eval_results, cfg.DATASETS.TEST):
                        write_metric(eval_result['metrics'], 'metrics/' + dataset, summary_writer, iteration)
                model.train()  # *IMPORTANT*: change to train mode after eval.

    checkpointer.save("model_final", **arguments)
    # compute training time
    total_training_time = int(time.time() - start_training_time)
    total_time_str = str(datetime.timedelta(seconds=total_training_time))
    logger.info("Total training time: {} ({:.4f} s / it)".format(total_time_str, total_training_time / max_iter))
    return model
