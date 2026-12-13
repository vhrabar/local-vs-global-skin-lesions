"""
Class weights, ported from EDA 2
"""

from collections import Counter

import numpy as np
import polars as pl
import torch

from lvg.data.split import CLASSES


def class_weights(frame: pl.DataFrame, scheme: str, beta: float = 0.999) -> torch.Tensor:
    """
    :param frame: training images
    :param scheme: none | inverse | sqrt_inverse | effective_number
    :param beta: beta for effective_number
    :return: one weight per class in CLASSES order
    """
    n = np.array([Counter(frame["dx"].to_list())[dx] for dx in CLASSES], dtype=np.float64)
    weights = {
        "none": np.ones_like(n),
        "inverse": 1 / n,
        "sqrt_inverse": 1 / np.sqrt(n),
        "effective_number": (1 - beta) / (1 - beta**n),
    }[scheme]
    return torch.tensor(weights * n.sum() / (weights * n).sum(), dtype=torch.float32)
