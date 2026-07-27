import torch
import random
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

from multitask_perception.data import samplers
from multitask_perception.data.datasets import build_dataset
from multitask_perception.data.transforms import build_transforms, build_target_transform
from multitask_perception.structures.container import Container


class BatchCollator:
    def __init__(self, is_train=True,head_name=""):
        self.is_train = is_train
        self.head_name=head_name

    def __call__(self, batch):
        transposed_batch = list(zip(*batch))
        images = default_collate(transposed_batch[0])
        img_ids = default_collate(transposed_batch[2])
        list_targets = transposed_batch[1]
        if self.is_train:

            if "nanodet" in self.head_name.lower():
                targets = Container(
                    {key: ([d[key] for d in list_targets]) for key in list_targets[0]}
                )
            else:
                targets = Container(
                    {key: default_collate([d[key] for d in list_targets]) for key in list_targets[0]}
                )
        # to check if there are more optimized ways of doing this.
        else:
            # Eval targets are only needed for segmentation metrics; detection
            # evaluation reads ground truth from the annotation file instead.
            if list_targets and isinstance(list_targets[0], dict) and 'seg_mask' in list_targets[0]:
                targets = default_collate([t['seg_mask'] for t in list_targets])
            else:
                targets = None
        return images, targets, img_ids


class MultiScaleBatchCollator:
    def __init__(self, is_train=True, batch_size=8):
        self.is_train = is_train
        self.batch_count = 0
        # 320 to 608
        self.random_range = (10, 19)
        self.batch_size = batch_size

    def __call__(self, batch):
        transposed_batch = list(zip(*batch))
        images = default_collate(transposed_batch[0])
        img_ids = default_collate(transposed_batch[2])

        if self.is_train and self.batch_count > 0 and self.batch_count % 10 == 0:
            img_size = random.randint(*self.random_range) * 32
            # Resize images to input shape
            images = torch.stack([resize(img, img_size) for img in images])
        self.batch_count += 1

        if self.is_train:
            list_targets = transposed_batch[1]
            targets = Container(
                {key: default_collate([d[key] for d in list_targets]) for key in list_targets[0]}
            )
        else:
            targets = None
        return images, targets, img_ids


def make_data_loader(cfg, is_train=True, distributed=False, max_iter=None, start_iter=0):
    train_transform = build_transforms(cfg, is_train=is_train)
    target_transform = build_target_transform(cfg) if is_train else None
    dataset_list = cfg.DATASETS.TRAIN if is_train else cfg.DATASETS.TEST
    datasets = build_dataset(dataset_list, cfg, transform=train_transform, target_transform=target_transform, is_train=is_train)

    shuffle = is_train or distributed

    data_loaders = []

    for dataset in datasets:
        if distributed:
            sampler = samplers.DistributedSampler(dataset, shuffle=shuffle)
        elif shuffle:
            sampler = torch.utils.data.RandomSampler(dataset)
        else:
            sampler = torch.utils.data.sampler.SequentialSampler(dataset)

        batch_size = cfg.DATALOADER.BATCH_SIZE if is_train else cfg.TEST.BATCH_SIZE
        batch_sampler = torch.utils.data.sampler.BatchSampler(sampler=sampler, batch_size=batch_size, drop_last=is_train)
        if max_iter is not None:
            batch_sampler = samplers.IterationBasedBatchSampler(batch_sampler, num_iterations=max_iter, start_iter=start_iter)

        data_loader = DataLoader(dataset, num_workers=cfg.DATALOADER.NUM_WORKERS, batch_sampler=batch_sampler,
                                 pin_memory=cfg.DATALOADER.PIN_MEMORY, collate_fn=MultiScaleBatchCollator(is_train, batch_size) if cfg.DATALOADER.MULTISCALE else BatchCollator(is_train,cfg.MODEL.HEADS.DETECTION.NAME))
        data_loaders.append(data_loader)

    if is_train:
        # during training, a single (possibly concatenated) data_loader is returned
        assert len(data_loaders) == 1
        return data_loaders[0]
    return data_loaders
