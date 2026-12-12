"""
U-Net with a ResNet-34 encoder and a classification head (experiment 1).
"""

import segmentation_models_pytorch as smp
import torch
from torch import nn

from lvg.models.registry import register_model

ENCODER_NAME = "resnet34"
DROPOUT = 0.2


class UNetClassifier(nn.Module):
    """
    smp.Unet whose forward returns the classification logits of shape (B, num_classes).

    The segmentation output (B, 1, H, W) is computed too, available through `segment`.
    """

    def __init__(self, pretrained: bool, num_classes: int, in_channels: int) -> None:
        super().__init__()
        self.unet = smp.Unet(
            ENCODER_NAME,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=in_channels,
            classes=1,
            aux_params={"classes": num_classes, "dropout": DROPOUT},
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, class_logits = self.unet(x)
        return class_logits

    def segment(self, x: torch.Tensor) -> torch.Tensor:
        """
        Mask logits (B, 1, H, W), for a future segmentation loss.
        """
        mask_logits, _ = self.unet(x)
        return mask_logits


@register_model("unet")
def unet(pretrained: bool, num_classes: int, in_channels: int) -> nn.Module:
    return UNetClassifier(pretrained, num_classes, in_channels)
