"""
Write the lesion-level test split and cross-validation folds of HAM10000 to a CSV file.
"""

from argparse import ArgumentParser, Namespace
from pathlib import Path

import polars as pl

from lvg.data.split import make_split


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Write the lesion-level HAM10k split")
    parser.add_argument("--metadata", type=Path, default=Path("data/HAM10000_metadata.csv"), help="HAM10000 metadata CSV")
    parser.add_argument(
        "--output", type=Path, default=None, help="split CSV (default: splits/ham10k_lesion_<folds>fold_seed<seed>.csv)"
    )
    parser.add_argument("--seed", type=int, default=42, help="split seed (EDA uses 42)")
    parser.add_argument("--folds", type=int, default=5, help="number of CV folds")
    parser.add_argument("--force", action="store_true", help="Overwite existing split")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output or Path(f"splits/ham10k_lesion_{args.folds}fold_seed{args.seed}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    make_split(pl.read_csv(args.metadata), seed=args.seed, n_folds=args.folds).write_csv(output)


if __name__ == "__main__":
    main()
