"""
Training and evaluation loop.
"""

import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR
from torch.utils.data import DataLoader

from lvg.config import ExperimentConfig
from lvg.data.class_weights import class_weights
from lvg.run import append_history, save_predictions

OPTIMIZERS = {"adamw": torch.optim.AdamW}


def build_criterion(config: ExperimentConfig, train_frame: pl.DataFrame, device: torch.device) -> nn.Module:
    return nn.CrossEntropyLoss(weight=class_weights(train_frame, config.train.class_weights).to(device))


def build_optimizer(config: ExperimentConfig, model: nn.Module) -> Optimizer:
    return OPTIMIZERS[config.train.optimizer](model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay)


def build_scheduler(config: ExperimentConfig, optimizer: Optimizer, steps_per_epoch: int) -> LRScheduler:
    """
    Linear warmup -> cos decay to 0
    Once per batch.
    """
    warmup, total = config.train.warmup_epochs * steps_per_epoch, config.train.epochs * steps_per_epoch
    return SequentialLR(
        optimizer,
        [LinearLR(optimizer, start_factor=1 / warmup, total_iters=warmup), CosineAnnealingLR(optimizer, T_max=total - warmup)],
        milestones=[warmup],
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    grad_clip: float,
) -> float:
    """
    One pass over the loader.

    :return: MTL per image
    """
    model.train()
    total, count = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True).float(), labels.to(device, non_blocking=True)

        # autocast on CUDA/ROCm only
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss = criterion(model(images), labels)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total += loss.item() * len(labels)
        count += len(labels)
    return total / count


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    :return: (ML per image, softmax probs, labels) in load ord.
    """
    model.eval()
    total, probs, targets = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True).float(), labels.to(device, non_blocking=True)
        logits = model(images)
        total += criterion(logits, labels).item() * len(labels)
        probs.append(logits.softmax(dim=1).cpu())
        targets.append(labels.cpu())
    proba, y_true = torch.cat(probs).numpy(), torch.cat(targets).numpy()
    return total / len(y_true), proba, y_true


def fit(
    config: ExperimentConfig,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    out_dir: Path,
) -> list[dict[str, float]]:
    """
    Train loop with checkpointing. Each epoch is appended to out_dir/history.csv as it finishes.

    TODO: early stopping & best pt selecion after metrics in #6

    :param device:
    :param criterion:
    :param val_loader:
    :param train_loader:
    :param model:
    :param config:
    :param out_dir: run directory from lvg.run.create_run_dir
    :return: one dict per epoch
    """
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer, len(train_loader))
    scaler = torch.amp.GradScaler(device.type, enabled=config.train.amp and device.type == "cuda")

    history = []
    for epoch in range(config.train.epochs):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, config.train.grad_clip)
        val_loss, _, _ = evaluate(model, val_loader, criterion, device)
        torch.save(model.state_dict(), out_dir / "last.pt")
        end = time.perf_counter()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": end - start,
        }
        append_history(out_dir, row)
        history.append(row)
    return history


def predict(
    model: nn.Module, loader: DataLoader, frame: pl.DataFrame, criterion: nn.Module, device: torch.device, path: Path
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate an unshuffled loader and write per-image predictions to path.

    :param frame: images in loader order, e.g. HAM10kDataset.frame
    :return: (ML per image, softmax probs, labels) in load ord.
    """
    loss, proba, y_true = evaluate(model, loader, criterion, device)
    save_predictions(path, frame, proba, y_true)
    return loss, proba, y_true
