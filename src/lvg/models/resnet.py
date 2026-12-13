import torch
from torch import nn
from torchvision import models

from lvg.models.registry import register_model


def _adapt_resnet(model: models.ResNet, num_classes: int, in_channels: int) -> nn.Module:
    if in_channels == 4:
        old_conv = model.conv1
        model.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)

        with torch.no_grad():
            model.conv1.weight[:, :3] = old_conv.weight
            model.conv1.weight[:, 3:4] = old_conv.weight.mean(dim=1, keepdim=True)

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@register_model("resnet18")
def resnet18(pretrained: bool, num_classes: int, in_channels: int) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    return _adapt_resnet(model, num_classes, in_channels)


@register_model("resnet34")
def resnet34(pretrained: bool, num_classes: int, in_channels: int) -> nn.Module:
    weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet34(weights=weights)
    return _adapt_resnet(model, num_classes, in_channels)


@register_model("resnet50")
def resnet50(pretrained: bool, num_classes: int, in_channels: int) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet50(weights=weights)
    return _adapt_resnet(model, num_classes, in_channels)
