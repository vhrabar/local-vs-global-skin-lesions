import os
import random
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lvg.benchmark import format_benchmark, run_benchmark, save_benchmark
from lvg.config import ExperimentConfig, load_config
from lvg.data.dataset import HAM10kLoader, build_dataloaders
from lvg.metrics import classification_metrics
from lvg.models import build_model
from lvg.run import CONFIG_FILE, RUNS_ROOT, create_run_dir
from lvg.train import build_criterion, evaluate, fit, predict

DEFAULT_CONFIG = Path("configs/base.toml")


def set_seeds(seed: int, deterministic: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def resolve_device(device: str | None) -> torch.device:
    if device:
        return torch.device(device)
    else:
        return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def setup(config: ExperimentConfig, device: torch.device) -> tuple[dict[str, HAM10kLoader], nn.Module, nn.Module]:
    """
    Seed & build loaders, model and criterion for a config.

    :return: (loaders, model on device, criterion)
    """
    set_seeds(config.train.seed, config.train.deterministic)
    loaders = build_dataloaders(config)
    in_channels = 4 if config.data.use_mask else 3
    model = build_model(config.model.name, config.model.pretrained, in_channels=in_channels).to(device)
    criterion = build_criterion(config, loaders["train"].frame, device)
    return loaders, model, criterion


def load_run(
    run_dir: Path, checkpoint: str, overrides: list[str], device: torch.device
) -> tuple[ExperimentConfig, dict[str, HAM10kLoader], nn.Module, nn.Module]:
    """
    Rebuild a trained run from its config.toml and checkpoint.

    :return: (config, loaders, model with weights loaded, criterion)
    """
    config = load_config(run_dir / CONFIG_FILE, overrides)
    loaders, model, criterion = setup(config, device)
    model.load_state_dict(torch.load(run_dir / f"{checkpoint}.pt", map_location=device, weights_only=True))
    return config, loaders, model, criterion


def train(args: Namespace) -> None:
    config = load_config(args.config, args.overrides)
    device = resolve_device(args.device)
    loaders, model, criterion = setup(config, device)
    run_dir = create_run_dir(config, args.runs_root, args.force)
    print(f"run: {run_dir}  device: {device}")

    fit(config, model, loaders["train"], loaders["val"], criterion, device, run_dir)
    results = run_benchmark(config=config, device=device, inference_batch_size=64)
    save_benchmark(results, run_dir / "benchmark.json")

    print(format_benchmark(results))
    # TODO: reload best.pt after metrics and CV are implemented
    loss, _, _ = predict(model, loaders["test"], criterion, device, run_dir / "predictions_test.csv")
    print(f"test loss: {loss:.4f}")


def validate(args: Namespace) -> None:
    device = resolve_device(args.device)
    _, loaders, model, criterion = load_run(args.run, args.checkpoint, args.overrides, device)

    loss, proba, y_true = evaluate(model, loaders["val"], criterion, device)

    metrics = classification_metrics(y_true, proba)

    print(f"val loss: {loss:.4f}")
    print(f"val macro-F1: {metrics['macro_f1']:.4f}")
    print(f"val balanced accuracy: {metrics['balanced_accuracy']:.4f}")


def predict_cmd(args: Namespace) -> None:
    device = resolve_device(args.device)
    _, loaders, model, criterion = load_run(args.run, args.checkpoint, args.overrides, device)
    loader = loaders[args.split]
    predict(model, loader, criterion, device, args.output or args.run / f"predictions_{args.split}.csv")


def parse_args() -> Namespace:
    parser = ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    shared_p = ArgumentParser(add_help=False)
    shared_p.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto detected)")
    shared_p.add_argument("overrides", nargs="*", default=[], help="config overrides as section.key=value")

    run_p = ArgumentParser(add_help=False)
    run_p.add_argument("--run", type=Path, required=True, help="run directory")
    run_p.add_argument("--checkpoint", choices=("best", "last"), default="last", help="weights to load")

    train_p = subparsers.add_parser("train", parents=[shared_p], help="train one run")
    train_p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="base config")
    train_p.add_argument("--runs-root", type=Path, default=RUNS_ROOT, help="parent directory of runs")
    train_p.add_argument("--force", action="store_true", help="rerun exp")
    train_p.set_defaults(func=train)

    val_p = subparsers.add_parser("validate", parents=[shared_p, run_p], help="score a run on its val split")
    val_p.set_defaults(func=validate)

    predict_p = subparsers.add_parser("predict", parents=[shared_p, run_p], help="write per-image predictions of a run")
    predict_p.add_argument("--split", choices=("val", "test"), default="test")
    predict_p.add_argument("--output", type=Path, default=None, help="default: <run>/predictions_<split>.csv")
    predict_p.set_defaults(func=predict_cmd)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
