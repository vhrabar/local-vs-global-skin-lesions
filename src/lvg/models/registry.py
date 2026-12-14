"""
Model registry
"""

from collections.abc import Callable

from torch import nn

# builder(pretrained, num_classes, in_channels) -> model
ModelBuilder = Callable[[bool, int, int], nn.Module]

MODELS: dict[str, ModelBuilder] = {}


def register_model(name: str) -> Callable[[ModelBuilder], ModelBuilder]:
    def decorator(builder: ModelBuilder) -> ModelBuilder:
        MODELS[name] = builder
        return builder

    return decorator


def build_model(name: str, pretrained: bool, num_classes: int = 7, in_channels: int = 3, drop_path: float = 0.0) -> nn.Module:
    """
    :param name: registered model name, e.g. config.model.name
    :param pretrained: load ImageNet weights
    :param num_classes: output classes
    :param in_channels: 3 for RGB, 4 with the lesion mask
    :param drop_path: stochastic depth
    :return: model returning logits of shape (B, num_classes)
    """
    return MODELS[name](pretrained, num_classes, in_channels, **({"drop_path": drop_path} if drop_path else {}))
