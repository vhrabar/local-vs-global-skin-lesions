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
from lvg.data.dataset import HAM10kLoader
from lvg.metrics import classification_metrics
from lvg.run import append_history, save_predictions

OPTIMIZERS = {"adamw": torch.optim.AdamW}
SELECTION_METRIC = "macro_f1"


def build_criterion(config: ExperimentConfig, train_frame: pl.DataFrame, device: torch.device) -> nn.Module:
    return nn.CrossEntropyLoss(
        weight=class_weights(train_frame, config.train.class_weights).to(device),
        label_smoothing=config.train.label_smoothing,
    )


def build_optimizer(config: ExperimentConfig, model: nn.Module) -> Optimizer:
    return OPTIMIZERS[config.train.optimizer](model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay)


def build_scheduler(config: ExperimentConfig, optimizer: Optimizer, steps_per_epoch: int) -> LRScheduler:
    """
    Linear warmup -> cos decay to 0
    Once per batch.
    """
    warmup, total = config.train.warmup_epochs * steps_per_epoch, config.train.epochs * steps_per_epoch
    decay = max(total - warmup, 1)
    if warmup == 0:
        return CosineAnnealingLR(optimizer, T_max=decay)
    return SequentialLR(
        optimizer,
        [LinearLR(optimizer, start_factor=1 / warmup, total_iters=warmup), CosineAnnealingLR(optimizer, T_max=decay)],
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
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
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
) -> list[dict[str, float | bool | None]]:
    """
    Train loop with checkpointing. Each epoch is appended to out_dir/history.csv as it finishes.

    :param config:
    :param model:
    :param train_loader:
    :param val_loader:
    :param criterion:
    :param device:
    :param out_dir: run directory from lvg.run.create_run_dir
    :return: one dict per epoch
    """
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer, len(train_loader))
    scaler = torch.amp.GradScaler(device.type, enabled=config.train.amp and device.type == "cuda")
    patience = config.train.early_stopping_patience

    history = []
    best_score = float("-inf")
    stale = 0
    for epoch in range(config.train.epochs):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, config.train.grad_clip)
        val_loss, proba, y_true = evaluate(model, val_loader, criterion, device)
        metrics = classification_metrics(y_true, proba)
        torch.save(model.state_dict(), out_dir / "last.pt")

        score = metrics[SELECTION_METRIC]
        improved = score is not None and score > best_score
        if improved:
            best_score, stale = score, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            stale += 1
        end = time.perf_counter()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_macro_auc": metrics["macro_auc"],
            "best": improved,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": end - start,
        }
        append_history(out_dir, row)
        history.append(row)

        if patience and stale >= patience and epoch + 1 >= config.train.min_epochs:
            break
    return history


def predict(
    model: nn.Module, loader: HAM10kLoader, criterion: nn.Module, device: torch.device, path: Path
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate an unshuffled loader and write per-image predictions to path.

    :return: (ML per image, softmax probs, labels) in load ord.
    """
    loss, proba, y_true = evaluate(model, loader, criterion, device)
    save_predictions(path, loader.frame, proba, y_true)
    return loss, proba, y_true
