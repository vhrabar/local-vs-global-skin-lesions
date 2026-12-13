"""
Computational cost of a model, measured with one protocol.

Run every model on the same machine, otherwise the numbers are not comparable.
All measurements use random inputs, so they exclude data loading and augmentation.
The model is built fresh (no checkpoint, no download), because cost does not depend on the weights.

Protocol:
    parameters      total and trainable
    FLOPs           forward pass, 1 image, 224x224 (FLOPs = 2 x MACs)
    training        peak VRAM of one step + median step time, at config.train.batch_size
    inference       peak VRAM + throughput, at the shared inference batch size (fp32, like lvg.train.evaluate)
    latency         batch size 1, median and p95, on GPU and on CPU
    training time   per epoch and total, read from the run's history.csv
"""

import copy
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from lvg.config import ExperimentConfig
from lvg.models import build_model
from lvg.run import HISTORY_FILE
from lvg.train import build_optimizer

IMAGE_SIZE = 224
NUM_CLASSES = 7
MIB = 1024**2

WARMUP_ITERS = 20
THROUGHPUT_ITERS = 50
LATENCY_ITERS_GPU = 200
LATENCY_ITERS_CPU = 50
TRAIN_WARMUP_ITERS = 3
TRAIN_TIMED_ITERS = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def synchronize(device: torch.device) -> None:
    """
    CUDA kernels run asynchronously, so wait for them before reading a clock or a memory counter.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def random_batch(batch_size: int, in_channels: int, device: torch.device) -> torch.Tensor:
    return torch.randn(batch_size, in_channels, IMAGE_SIZE, IMAGE_SIZE, device=device)


def time_calls(fn: Callable[[], Any], device: torch.device, warmup: int, iters: int) -> np.ndarray:
    """
    Call fn `warmup` times (not measured), then time `iters` calls one by one.

    :return: seconds per call
    """
    for _ in range(warmup):
        fn()
    seconds = []
    for _ in range(iters):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        seconds.append(time.perf_counter() - start)
    return np.array(seconds)


def peak_memory_mib(fn: Callable[[], Any], device: torch.device) -> float | None:
    """
    Peak allocated GPU memory (weights included) while fn runs once. None without CUDA.
    """
    if device.type != "cuda":
        return None
    synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    synchronize(device)
    return torch.cuda.max_memory_allocated(device) / MIB


def processor() -> str:
    """
    Override ``platform.processor()`` shenanigans for Linux
    """
    if platform.system() == "Linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def machine_info(device: torch.device) -> dict[str, Any]:
    info = {
        "device": str(device),
        "torch": torch.__version__,
        "cpu": processor() or platform.machine(),
        "cpu_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> dict[str, int]:
    return {
        "params_total": sum(p.numel() for p in model.parameters()),
        "params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def count_flops(model: nn.Module, in_channels: int, device: torch.device) -> float:
    """
    FLOPs of one forward pass of one 224x224 image
    (convolutions and matmuls, FLOPs = 2 x MACs).
    """
    model.eval()

    with FlopCounterMode(display=False) as counter:
        model(random_batch(1, in_channels, device))

    return float(counter.get_total_flops())


def measure_inference(model: nn.Module, in_channels: int, device: torch.device, batch_size: int) -> dict[str, Any]:
    """
    Peak VRAM and throughput of a forward pass at the shared inference batch size.
    """
    model.eval()
    images = random_batch(batch_size, in_channels, device)
    with torch.no_grad():
        model(images)  # warm-up first, so cudnn autotuning workspaces do not inflate the peak
        peak = peak_memory_mib(lambda: model(images), device)
        seconds = time_calls(lambda: model(images), device, WARMUP_ITERS, THROUGHPUT_ITERS)
    return {"infer_peak_vram_mib": peak, "throughput_img_s": float(batch_size / seconds.mean())}


def measure_latency(model: nn.Module, in_channels: int, device: torch.device, iters: int, prefix: str) -> dict[str, float]:
    """
    Latency at batch size 1: median and p95 in milliseconds.
    """
    model.eval()
    image = random_batch(1, in_channels, device)
    with torch.no_grad():
        milliseconds = time_calls(lambda: model(image), device, WARMUP_ITERS, iters) * 1000
    return {
        f"latency_{prefix}_median_ms": float(np.median(milliseconds)),
        f"latency_{prefix}_p95_ms": float(np.percentile(milliseconds, 95)),
    }


def measure_training_step(model: nn.Module, config: ExperimentConfig, in_channels: int, device: torch.device) -> dict[str, Any]:
    """
    Peak VRAM of one training step and median step time at config.train.batch_size.

    The step mirrors lvg.train.train_one_epoch (AMP only on CUDA, grad clipping, same optimizer).
    """
    batch_size = config.train.batch_size
    model.train()
    optimizer = build_optimizer(config, model)
    scaler = torch.amp.GradScaler(device.type, enabled=config.train.amp and device.type == "cuda")
    criterion = nn.CrossEntropyLoss()
    images = random_batch(batch_size, in_channels, device)
    labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)

    def step() -> None:
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss = criterion(model(images), labels)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
        scaler.step(optimizer)
        scaler.update()

    step()  # warm-up: allocates optimizer state, cudnn autotuning
    peak = peak_memory_mib(step, device)
    seconds = time_calls(step, device, TRAIN_WARMUP_ITERS, TRAIN_TIMED_ITERS)
    return {"train_peak_vram_mib": peak, "train_step_median_ms": float(np.median(seconds) * 1000)}


def training_time(run_dir: Path) -> dict[str, float]:
    """
    Wall-clock training time of a finished run, from its history.csv.

    Includes data loading, augmentation and the validation pass of every epoch.
    """
    seconds = pl.read_csv(run_dir / HISTORY_FILE)["seconds"]
    return {
        "epochs": len(seconds),
        "train_seconds_per_epoch": float(seconds.to_numpy().mean()),
        "train_seconds_total": float(seconds.sum()),
    }


# ---------------------------------------------------------------------------
# Whole benchmark
# ---------------------------------------------------------------------------


def run_benchmark(
    config: ExperimentConfig, device: torch.device, inference_batch_size: int = 64, cpu_threads: int | None = None
) -> dict[str, Any]:
    """
    Run the full protocol for the model in `config`.

    Training is measured last: it changes the weights, and the other measurements should not depend on that.
    """
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    in_channels = 4 if config.data.use_mask else 3
    model = build_model(config.model.name, False, NUM_CLASSES, in_channels, config.model.drop_path).to(device)

    results: dict[str, Any] = {
        "model": config.model.name,
        "in_channels": in_channels,
        "image_size": IMAGE_SIZE,
        "train_batch_size": config.train.batch_size,
        "inference_batch_size": inference_batch_size,
        **machine_info(device),
        **count_parameters(model),
        "gflops": count_flops(model, in_channels, device) / 1e9,
        **measure_inference(model, in_channels, device, inference_batch_size),
        **measure_latency(model, in_channels, device, LATENCY_ITERS_GPU, "device"),
    }

    cpu_model = copy.deepcopy(model).cpu()
    results |= measure_latency(cpu_model, in_channels, torch.device("cpu"), LATENCY_ITERS_CPU, "cpu")
    del cpu_model

    results |= measure_training_step(model, config, in_channels, device)
    return results


def save_benchmark(results: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(results, indent=2))


def format_benchmark(results: dict[str, Any]) -> str:
    def fmt(key: str, unit: str = "", digits: int = 2) -> str:
        value = results.get(key)
        return "n/a" if value is None else f"{value:,.{digits}f} {unit}".strip()

    lines = [
        f"model: {results['model']}  device: {results['device']}  {results.get('gpu', '')}",
        f"parameters (total / trainable): {results['params_total']:,} / {results['params_trainable']:,}",
        f"FLOPs @224x224, 1 image:        {fmt('gflops', 'GFLOPs')}",
        f"train step peak VRAM:           {fmt('train_peak_vram_mib', 'MiB', 0)}  (batch {results['train_batch_size']})",
        f"train step time (median):       {fmt('train_step_median_ms', 'ms')}",
        f"inference peak VRAM:            {fmt('infer_peak_vram_mib', 'MiB', 0)}  (batch {results['inference_batch_size']})",
        f"throughput:                     {fmt('throughput_img_s', 'img/s', 1)}",
        f"latency bs=1 device:            {fmt('latency_device_median_ms', 'ms')} median, {fmt('latency_device_p95_ms', 'ms')} p95",
        f"latency bs=1 CPU:               {fmt('latency_cpu_median_ms', 'ms')} median, {fmt('latency_cpu_p95_ms', 'ms')} p95"
        f"  ({results['cpu_threads']} threads)",
    ]
    if "train_seconds_total" in results:
        lines.append(
            f"training time:                  {fmt('train_seconds_per_epoch', 's')} / epoch, "
            f"{fmt('train_seconds_total', 's', 0)} total ({results['epochs']} epochs)"
        )
    return "\n".join(lines)
