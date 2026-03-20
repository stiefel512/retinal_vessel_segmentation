import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import LRScheduler
import random
import numpy as np

from data.dataset import RetinalVesselDataset, build_dataset
from losses.loss import WeightedBCELoss, DiceLoss, ComboLoss, FocalLoss

import os
from pathlib import Path

from typing import Literal
from omegaconf import OmegaConf


def init_weights(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
        if m.weight is not None:
            nn.init.ones_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def get_device() -> torch.device:
    """Get the device on which to train and run the network

    Returns:
        torch.device: The device
    """
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device


def set_seed(seed: int) -> None:
    """Set all the different seeds, for experiment reproducibility

    Args:
        seed (int): The seed
    """
    # Set python's seed
    random.seed(seed)
    
    # Numpy's seed
    np.random.seed(seed)
    
    # PyTorch's seed
    torch.manual_seed(seed)
    
    # PyTorch cuda's seed
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # cuDNN/Backend determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    os.environ["PYTHONHASHSEED"] = str(seed)   


def seed_worker(worker_id):
    """Seed DataLoader workers, to ensure consistent training order and augmentations across runs

    Args:
        worker_id (_type_): The ID of the worker to be seeded
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_optimizer(cfg: OmegaConf, model: nn.Module) -> torch.optim.Optimizer:
    """Build the optimizer from configuration

    Args:
        cfg (OmegaConf): The configuration
        model (nn.Module): The model whose parameters to optimize

    Returns:
        torch.optim.Optimizer: The optimizer
    """
    opt_cfg = cfg.optimizer
    name = opt_cfg.name.lower()

    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=opt_cfg.lr,
            weight_decay=opt_cfg.get("weight_decay", 0),
        )
    elif name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=opt_cfg.lr,
            weight_decay=opt_cfg.get("weight_decay", 1e-2),
        )
    elif name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=opt_cfg.lr,
            momentum=opt_cfg.get("momentum", 0),
            weight_decay=opt_cfg.get("weight_decay", 0),
        )
    else:
        raise ValueError(f"Unsupported optimizer: '{opt_cfg.name}'")


def build_scheduler(cfg: OmegaConf, optimizer: torch.optim.Optimizer) -> LRScheduler:
    """Build the LR scheduler from configuration

    Args:
        cfg (OmegaConf): The configuration
        optimizer (torch.optim.Optimizer): The optimizer to schedule

    Returns:
        LRScheduler: The scheduler
    """
    sched_cfg = cfg.scheduler
    name = sched_cfg.name.lower()

    if name == "cosineannealinglr":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=sched_cfg.T_max,
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )
    elif name == "cosineannealingwarmrestarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=sched_cfg.T_0,
            T_mult=sched_cfg.get("T_mult", 1),
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )
    else:
        raise ValueError(f"Unsupported scheduler: '{sched_cfg.name}'")


def build_dataloader(cfg: OmegaConf, stage: Literal["train", "val", "test"]) -> DataLoader:
    """Build the dataloader for the given stage

    Args:
        cfg (OmegaConf): The configuration
        stage (Literal["train", "val", "test"]): The stage to build the dataloader for

    Returns:
        DataLoader: The dataloader
    """

    dataset = build_dataset(
        cfg=cfg,
        stage=stage,
        splits_dir=Path(cfg.data.data_dir) / "splits" ,
    )
    
    if stage == "train":
        g = torch.Generator()
        g.manual_seed(cfg.experiment.seed)
        return DataLoader(
            dataset, 
            batch_size=cfg.training.batch_size, 
            shuffle=True,
            num_workers=cfg.training.num_workers,
            worker_init_fn=seed_worker,
            generator=g,
            pin_memory=True
            )
    else:
        return DataLoader(
            dataset, 
            batch_size=cfg.training.batch_size, 
            shuffle=False,
            num_workers=cfg.training.num_workers,
            pin_memory=False
            )


def get_loss_fn(cfg: OmegaConf) -> nn.Module:
    """Build the loss function from configuration

    Args:
        cfg (OmegaConf): The configuration

    Returns:
        nn.Module: The loss function
    """
    loss_cfg = cfg.training.loss
    name = loss_cfg.name.lower()

    if name == "weighted_bce":
        return WeightedBCELoss(pos_weight=loss_cfg.get("pos_weight", 1.0))
    elif name == "dice":
        return DiceLoss(smooth=loss_cfg.get("smooth", 1.0))
    elif name == "combo":
        return ComboLoss(
            pos_weight=loss_cfg.get("pos_weight", 1.0),
            smooth=loss_cfg.get("smooth", 1.0),
            bce_weight=loss_cfg.get("bce_weight", 0.5),
        )
    elif name == "focal":
        return FocalLoss(
            alpha=loss_cfg.get("alpha", 0.25),
            gamma=loss_cfg.get("gamma", 2.0),
        )
    else:
        raise ValueError(f"Unsupported loss function: '{loss_cfg.name}'")