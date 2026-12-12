import timm
from torch import nn

from lvg.models.registry import register_model


@register_model("vit")
def vit(pretrained: bool, num_classes: int, in_channels: int) -> nn.Module:
    if in_channels != 3:
        raise ValueError("ViT currently supports only RGB images.")

    return timm.create_model(
        "vit_small_patch16_224.augreg_in1k",
        pretrained=pretrained,
        num_classes=num_classes,
    )
