import os
import time
from argparse import ArgumentParser, Namespace, RawDescriptionHelpFormatter
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import torch
from PIL import Image

from lvg.config import ExperimentConfig, load_config
from lvg.data.augmentations import get_eval_transform, get_train_transform
from lvg.data.dataset import MASK_DIR, HAM10kDataset, HAM10kLoader, seed_worker
from lvg.data.split import select_fold


def parse_args() -> Namespace:
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/base.toml"))
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4, 8], help="num_workers values to compare")
    parser.add_argument("--batch-size", type=int, default=None, help="default: train.batch_size from the config")
    parser.add_argument("--batches", type=int, default=30, help="measured batches per run")
    parser.add_argument("--warmup", type=int, default=5, help="batches ignored at the start (worker start-up, caches)")
    parser.add_argument("--modes", nargs="+", choices=["train", "eval"], default=["train", "eval"])
    parser.add_argument("--with-mask", action="store_true", help="also measure RGB+M for every mode")
    parser.add_argument("--profile-images", type=int, default=100, help="images used for the per-transform profile (0 = skip)")
    parser.add_argument("--step-ms", type=float, default=None, help="time of one GPU training step, to judge the loader")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None, help="also write the report to this markdown file")
    return parser.parse_args()


def build_dataset(config: ExperimentConfig, frame: pl.DataFrame, *, train: bool, use_mask: bool) -> HAM10kDataset:
    transform = get_train_transform(config) if train else get_eval_transform(config)
    return HAM10kDataset(frame, Path(config.data.root), transform, use_mask)


def measure_loader(
    dataset: HAM10kDataset, batch_size: int, num_workers: int, warmup: int, batches: int, seed: int
) -> tuple[float, float]:
    """
    Returns : Number of seconds until the first batch arrived, images per second after warmup
    """
    loader = HAM10kLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    total = warmup + batches
    start = time.perf_counter()
    window_start = start if warmup == 0 else None
    last = start
    first_batch = 0.0
    images = 0

    for i, (batch, _) in enumerate(loader):
        last = time.perf_counter()
        if i == 0:
            first_batch = last - start
        if i + 1 == warmup:
            window_start = last
        if i >= warmup:
            images += batch.shape[0]
        if i + 1 >= total:
            break

    del loader  # shuts persistent workers down
    assert window_start is not None
    return first_batch, images / (last - window_start)


def profile_transforms(config: ExperimentConfig, frame: pl.DataFrame, count: int, *, use_mask: bool, seed: int) -> list[str]:
    """
    Time JPEG decoding and then every transform of the train pipeline on the same images, one after the other.
    Numbers are the expected cost per image.
    """

    dataset = build_dataset(config, frame, train=True, use_mask=use_mask)  # ID -> path to file
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=min(count, len(dataset)), replace=False)

    root = Path(config.data.root)

    decoded: list[dict[str, np.ndarray]] = []
    decode_seconds = 0.0

    for index in indices:
        image_id = dataset.image_ids[int(index)]
        start = time.perf_counter()
        data = {"image": np.array(Image.open(dataset.image_paths[image_id]).convert("RGB"))}
        if use_mask:
            data["mask"] = np.array(Image.open(root / MASK_DIR / f"{image_id}_segmentation.png").convert("L"))

        decode_seconds += time.perf_counter() - start
        decoded.append(data)

    transforms = list(get_train_transform(config).transforms)

    seconds = [0.0] * len(transforms)

    for data in decoded:
        current = dict(data)

        for i, transform in enumerate(transforms):
            start = time.perf_counter()
            current = cast(Any, transform)(**current)
            seconds[i] += time.perf_counter() - start

    n = len(decoded)

    total = decode_seconds + sum(seconds)
    rows = [("JPEG decode (+ mask PNG)" if use_mask else "JPEG decode", decode_seconds)]
    rows += [(type(t).__name__, s) for t, s in zip(transforms, seconds, strict=True)]

    lines = ["| step | ms/image | share |", "|---|---:|---:|"]
    lines += [f"| {name} | {1000 * s / n:.2f} | {100 * s / total:.0f}% |" for name, s in rows]
    lines.append(f"| **total (single core)** | **{1000 * total / n:.2f}** | 100% |")

    return lines


def main() -> None:
    args = parse_args()
    config = load_config(args.config)  # base.toml

    batch_size = args.batch_size or config.train.batch_size

    train_frame = select_fold(pl.read_csv(config.data.split_file), config.data.fold)  # (train, val, test)
    train_frame = train_frame[0]

    probe = build_dataset(config, train_frame, train=False, use_mask=False)

    if not probe.image_paths:
        raise SystemExit(
            f"no images under {config.data.root}; download them with scripts/download_ham10k.py --with-segmentations"
        )
    if args.with_mask and not (Path(config.data.root) / MASK_DIR).exists():
        raise SystemExit(f"--with-mask needs {Path(config.data.root) / MASK_DIR}; download with --with-segmentations")

    batches = min(args.batches, len(probe) // batch_size - args.warmup)
    if batches < 1:
        raise SystemExit("Not enough images for this batch size and warm-up.")

    report: list[str] = [
        "# DataLoader throughput",
        "",
        f"- cpu cores: {os.cpu_count()}, torch {torch.__version__}, cuda: {torch.cuda.is_available()}",
        f"- train images: {len(probe)}, batch size: {batch_size}, image size: {config.data.image_size}",
        f"- {batches} measured batches after {args.warmup} warm-up batches, seed {args.seed}",
        "",
        "| pipeline | workers | first batch (s) | images/s | ms/image (wall) |",
        "|---|---:|---:|---:|---:|",
    ]
    print("\n".join(report))

    variants = [(mode, mask) for mode in args.modes for mask in ([False, True] if args.with_mask else [False])]

    results: dict[tuple[str, int], float] = {}  # save all results as (train/eval, noOfWorkers)

    for mode, use_mask in variants:
        label = f"{mode}{'+mask' if use_mask else ''}"  # "train" / "eval" / "train+mask"

        dataset = build_dataset(config, train_frame, train=mode == "train", use_mask=use_mask)  # make once per training/eval

        for workers in args.workers:
            first, rate = measure_loader(dataset, batch_size, workers, args.warmup, batches, args.seed)
            results[(label, workers)] = rate

            row = f"| {label} | {workers} | {first:.2f} | {rate:.1f} | {1000 / rate:.2f} |"
            report.append(row)

            print(row, flush=True)

    tail_start = len(report)  # number of lines for later

    report += ["", "## Cost of augmentation", ""]

    if ("train", args.workers[0]) in results and ("eval", args.workers[0]) in results:
        report += ["| workers | eval images/s | train images/s | train / eval |", "|---:|---:|---:|---:|"]

        for workers in args.workers:
            eval_rate, train_rate = results[("eval", workers)], results[("train", workers)]
            report.append(f"| {workers} | {eval_rate:.1f} | {train_rate:.1f} | {train_rate / eval_rate:.2f} |")

        report += ["", "train / eval close to 1 means decode and resize dominate and the augmentations are almost free."]
    else:
        report.append("Run both modes (default) to compare train and eval.")

    if args.step_ms is not None:  # find out how many pictures GPU finishes per second
        needed = batch_size / (args.step_ms / 1000)

        report += [
            "",
            "Does loader keep up with the GPU?",
            "",
            f"One step of {args.step_ms:.0f} ms needs {needed:.1f} images/s.",
            "",
        ]
        report += ["| pipeline | workers | images/s | verdict |", "|---|---|---|---|"]

        for (label, workers), rate in results.items():
            if label.startswith("train"):
                verdict = "ok" if rate >= needed else f"BOTTLENECK ({rate / needed:.0%} of needed)"
                report.append(f"| {label} | {workers} | {rate:.1f} | {verdict} |")

    if args.profile_images > 0:
        for use_mask in [False, True] if args.with_mask else [False]:
            title = "RGB+M" if use_mask else "RGB"
            report += ["", f"## Per-transform cost ({title}, {args.profile_images} images, one core)", ""]
            report += profile_transforms(config, train_frame, args.profile_images, use_mask=use_mask, seed=args.seed)

    text = "\n".join(report)
    print("\n" + "\n".join(report[tail_start:]))
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"\nreport written to {args.output}")


if __name__ == "__main__":
    main()
