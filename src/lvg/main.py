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
from lvg.evaluation import compare_predictions, evaluate_run, export_results_table, save_evaluation
from lvg.metrics import METRIC_NAMES, classification_metrics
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
    model = build_model(config.model.name, config.model.pretrained, in_channels=in_channels, drop_path=config.model.drop_path).to(
        device
    )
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

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    for split in ("val", "test"):
        loss, _, _ = predict(model, loaders[split], criterion, device, run_dir / f"predictions_{split}.csv")
        evaluation = evaluate_run(run_dir, split, args.n_boot)
        print(f"{split} loss: {loss:.4f}")
        print(format_evaluation(split, evaluation))

    # refresh resulrs
    for split in ("val", "test"):
        output = args.runs_root / f"results_{split}.csv"
        frame = export_results_table(args.runs_root, output, split)
        print(f"{frame.height} runs -> {output}")


def format_evaluation(split: str, evaluation: dict) -> str:
    """
    Evaluation table

    :param split:
    :param evaluation:
    :return:
    """
    lines = [f"{split}: {evaluation['n_images']} images, {evaluation['n_lesions']} lesions"]
    for name in METRIC_NAMES:
        value = evaluation["metrics"][name]
        ci = evaluation["confidence_intervals"][name]
        if value is None:
            lines.append(f"  {name}: n/a")
        elif ci["lower"] is None:
            lines.append(f"  {name}: {value:.4f}")
        else:
            lines.append(f"  {name}: {value:.4f}  [{ci['lower']:.4f}, {ci['upper']:.4f}]")
    return "\n".join(lines)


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


def evaluate_cmd(args: Namespace) -> None:
    print(format_evaluation(args.split, evaluate_run(args.run, args.split, args.n_boot, args.bootstrap_seed)))


def export_cmd(args: Namespace) -> None:
    export_results_table(args.runs_root, args.output or args.runs_root / f"results_{args.split}.csv", args.split)


def compare_cmd(args: Namespace) -> None:
    results = compare_predictions(
        args.run_a / f"predictions_{args.split}.csv",
        args.run_b / f"predictions_{args.split}.csv",
        args.split_file or Path(load_config(args.run_a / CONFIG_FILE).data.split_file),
        args.n_boot,
        args.bootstrap_seed,
    )
    for name, diff in results["comparison"].items():
        if diff["difference"] is None or diff["lower"] is None:
            print(f"{name}: n/a")
        else:
            print(f"{name}: b - a = {diff['difference']:+.4f}  [{diff['lower']:+.4f}, {diff['upper']:+.4f}]")
    if args.output:
        save_evaluation(results, args.output)
        print(f"saved: {args.output}")


def parse_args() -> Namespace:
    parser = ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    shared_p = ArgumentParser(add_help=False)
    shared_p.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto detected)")
    shared_p.add_argument("overrides", nargs="*", default=[], help="config overrides as section.key=value")

    run_p = ArgumentParser(add_help=False)
    run_p.add_argument("--run", type=Path, required=True, help="run directory")
    run_p.add_argument("--checkpoint", choices=("best", "last"), default="best", help="weights to load")

    boot_p = ArgumentParser(add_help=False)
    boot_p.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    boot_p.add_argument("--bootstrap-seed", type=int, default=42, help="bootstrap RNG seed")

    train_p = subparsers.add_parser("train", parents=[shared_p], help="train one run")
    train_p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="base config")
    train_p.add_argument("--runs-root", type=Path, default=RUNS_ROOT, help="parent directory of runs")
    train_p.add_argument("--force", action="store_true", help="rerun exp")
    train_p.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    train_p.set_defaults(func=train)

    val_p = subparsers.add_parser("validate", parents=[shared_p, run_p], help="score a run on its val split")
    val_p.set_defaults(func=validate)

    predict_p = subparsers.add_parser("predict", parents=[shared_p, run_p], help="write per-image predictions of a run")
    predict_p.add_argument("--split", choices=("val", "test"), default="test")
    predict_p.add_argument("--output", type=Path, default=None, help="default: <run>/predictions_<split>.csv")
    predict_p.set_defaults(func=predict_cmd)

    eval_p = subparsers.add_parser("evaluate", parents=[boot_p], help="metrics + bootstrap CIs from saved predictions")
    eval_p.add_argument("--run", type=Path, required=True, help="run directory")
    eval_p.add_argument("--split", choices=("val", "test"), default="test")
    eval_p.set_defaults(func=evaluate_cmd)

    export_p = subparsers.add_parser("export", help="table of evaluated runs with mean/std across folds and seeds")
    export_p.add_argument("--runs-root", type=Path, default=RUNS_ROOT, help="parent directory of runs")
    export_p.add_argument("--split", choices=("val", "test"), default="test")
    export_p.add_argument("--output", type=Path, default=None, help="default: <runs-root>/results_<split>.csv")
    export_p.set_defaults(func=export_cmd)

    compare_p = subparsers.add_parser("compare", parents=[boot_p], help="paired bootstrap")
    compare_p.add_argument("--run-a", type=Path, required=True, help="baseline run directory")
    compare_p.add_argument("--run-b", type=Path, required=True, help="compared run directory")
    compare_p.add_argument("--split", choices=("val", "test"), default="test")
    compare_p.add_argument("--split-file", type=Path, default=None, help="default: data.split_file")
    compare_p.add_argument("--output", type=Path, default=None, help="optional JSON output")
    compare_p.set_defaults(func=compare_cmd)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
