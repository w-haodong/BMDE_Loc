"""HRNet-W18-Small-v2 encoder for BMDE-Loc."""

import timm
from torch import Tensor, nn


class HighResolutionEncoder(nn.Module):
    """Return native HRNet features at input strides 4, 8, 16, and 32."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "hrnet_w18_small_v2.ms_in1k",
            pretrained=False,
            features_only=True,
            feature_location="",
            out_indices=(1, 2, 3, 4),
        )
        if tuple(self.backbone.feature_info.reduction()) != (4, 8, 16, 32):
            raise ValueError("Native HRNet feature strides must be 4, 8, 16, and 32")
        self.channels = tuple(self.backbone.feature_info.channels())

    def forward(self, images: Tensor) -> list[Tensor]:
        return self.backbone(images)
