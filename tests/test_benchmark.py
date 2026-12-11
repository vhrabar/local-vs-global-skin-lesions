"""temp -> till models are present
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from lvg.benchmark import format_benchmark, run_benchmark, save_benchmark  # noqa: E402
from lvg.config import load_config  # noqa: E402

config = load_config(Path("configs/base.toml"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Testing on: {device}")

results = run_benchmark(
    config=config,
    device=device,
    inference_batch_size=8,
)

save_benchmark(results, Path("benchmark_test.json"))

print(format_benchmark(results))
"""
