"""
Confusion matrices from saved predictions
"""

from collections import defaultdict
from pathlib import Path

import kx
import numpy as np
import polars as pl

from lvg.data.split import CLASSES

RUNS = Path("runs")
SPLIT = "test"
SETUPS = [f"{model}/{init}_rgb" for init in ("pt", "scratch") for model in ("resnet18", "resnet34", "resnet50", "unet", "vit")]
COUNTS = False
COLS = 5
THEME = "paper"
CMAP = "blues"
OUTPUT = Path(f"out/confusion_{SPLIT}.pdf")

MODEL_NAMES = {"vit": "ViT-S/16", "unet": "U-Net", "resnet18": "ResNet-18", "resnet34": "ResNet-34", "resnet50": "ResNet-50"}
INIT_NAMES = {"pt": "ImageNet", "scratch": "scratch"}


def find_setups(runs: Path, split: str) -> dict[str, list[Path]]:
    setups = defaultdict(list)
    for path in sorted(runs.glob(f"*/*/predictions_{split}.csv")):
        setups[f"{path.parent.parent.name}/{path.parent.name.rsplit('_fold', 1)[0]}"].append(path)
    return dict(setups)


def title(setup: str, n_runs: int) -> str:
    model, rest = setup.split("/")
    init, channels = rest.split("_")
    return (
        f"{MODEL_NAMES.get(model, model)} ({INIT_NAMES.get(init, init)}{', +mask' if channels == 'mask' else ''}), "
        f"{n_runs} folds pooled"
    )


def labels(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    frame = pl.concat([pl.read_csv(p) for p in paths])
    names = np.array(CLASSES)
    return names[frame["y_true"].to_numpy()], names[frame.select(f"p_{c}" for c in CLASSES).to_numpy().argmax(axis=1)]


def main() -> None:
    found = find_setups(RUNS, SPLIT)
    setups = SETUPS or list(found)

    with kx.context(THEME, cmap=CMAP):
        cols = min(COLS, len(setups))
        rows = -(-len(setups) // cols)
        axes = kx.grid(len(setups), cols=cols, figsize=(4.6 * cols, 4.2 * rows))
        for ax, setup in zip(axes, setups, strict=False):
            y_true, y_pred = labels(found[setup])
            kx.plot(y_true, y_pred, "cm-ann-nocb" if COUNTS else "cm-norm-ann-nocb", ax=ax, title=title(setup, len(found[setup])))
        for ax in axes[len(setups) :]:
            ax.set_visible(False)

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        print(kx.save(str(OUTPUT.resolve())))


if __name__ == "__main__":
    main()
