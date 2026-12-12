import pytest
import torch

from lvg.models import MODELS, build_model
from lvg.models.unet import UNetClassifier


def test_unet_is_registered() -> None:
    assert "unet" in MODELS


@pytest.mark.parametrize("in_channels", [3, 4])
def test_unet_output_shape(in_channels: int) -> None:
    model = build_model("unet", pretrained=False, num_classes=7, in_channels=in_channels).eval()
    assert isinstance(model, UNetClassifier)
    images = torch.randn(2, in_channels, 224, 224)
    with torch.no_grad():
        assert model(images).shape == (2, 7)
        assert model.segment(images).shape == (2, 1, 224, 224)


def test_unet_has_decoder() -> None:
    model = build_model("unet", pretrained=False)
    assert isinstance(model, UNetClassifier)
    assert len(model.unet.decoder.blocks) == 5
