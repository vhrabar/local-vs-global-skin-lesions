"""
Stub model for tests and smoke runs.
"""

import torch
from torch import nn

from lvg.models.registry import register_model


class Stub(nn.Module):
    """
    Faux stub, ignores input, returns learnable bias per class (to test optimizer)
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bias.expand(x.shape[0], -1)


@register_model("stub")
def stub(pretrained: bool, num_classes: int, in_channels: int) -> nn.Module:
    return Stub(num_classes)
