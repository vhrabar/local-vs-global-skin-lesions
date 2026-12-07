"""
Lesion-level test split and cross-validation folds of HAM10000
"""

import numpy as np
import polars as pl

CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
SPLITS = ("train", "test")
SPLIT_COLUMNS = ("image_id", "lesion_id", "dx", "dataset", "split", "fold")

EDA_TRAIN_RATIO, EDA_VAL_RATIO = 0.70, 0.15


def make_split(metadata: pl.DataFrame, seed: int = 1, n_folds: int = 5) -> pl.DataFrame:
    """
    Hold out a test split and divide the remaining lesions into stratified CV folds.

    :param metadata: HAM10000 metadata with lesion_id, image_id, dx and dataset
    :param seed: random seed (EDA used 42)
    :param n_folds: number of cross-validation folds
    :return: one row per image with its split and fold (fold is null for test images)
    """

    lesions = metadata.group_by("lesion_id").agg(
        pl.col("dx").n_unique().alias("n_diagnoses"),
        pl.col("dx").first(),
    )
    conflicting = lesions.filter(pl.col("n_diagnoses") > 1)["lesion_id"].sort().to_list()
    if conflicting:
        raise ValueError(f"lesions with more than one diagnosis: {conflicting}")

    rng = np.random.default_rng(seed)
    assignments = []
    offset = 0
    for dx in sorted(lesions["dx"].unique().to_list()):
        lesion_ids = lesions.filter(pl.col("dx") == dx).sort("lesion_id")["lesion_id"].to_list()
        rng.shuffle(lesion_ids)

        n_cv = round(len(lesion_ids) * EDA_TRAIN_RATIO) + round(len(lesion_ids) * EDA_VAL_RATIO)
        assignments += [(lesion_id, "train", (offset + i) % n_folds) for i, lesion_id in enumerate(lesion_ids[:n_cv])]
        assignments += [(lesion_id, "test", None) for lesion_id in lesion_ids[n_cv:]]

        offset += n_cv

    return (
        metadata.join(
            pl.DataFrame(assignments, schema={"lesion_id": pl.String, "split": pl.String, "fold": pl.Int8}, orient="row"),
            on="lesion_id",
            how="inner",
        )
        .select(list(SPLIT_COLUMNS))
        .sort("image_id")
    )


def select_fold(split: pl.DataFrame, fold: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Return the train, val and test images for one CV fold.
    :param split: output of make_split
    :param fold: fold used for validation
    :return: train, val and test images
    """

    train = split.filter((pl.col("split") == "train") & (pl.col("fold") != fold))
    val = split.filter(pl.col("fold") == fold)
    test = split.filter(pl.col("split") == "test")
    return train, val, test
