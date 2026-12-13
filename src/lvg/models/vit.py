import timm
from torch import nn

from lvg.models.registry import register_model


@register_model("vit")
def vit(pretrained: bool, num_classes: int, in_channels: int, drop_path: float = 0.0) -> nn.Module:
    return timm.create_model(
        "vit_small_patch16_224.augreg_in1k",
        pretrained=pretrained,
        num_classes=num_classes,
        in_chans=in_channels,
        dynamic_img_size=True,
        drop_path_rate=drop_path,
    )
