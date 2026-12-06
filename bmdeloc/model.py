"""End-to-end image encoding and landmark prediction."""

from torch import Tensor, nn

from .decoder import IdentitySpatialDecoder, LandmarkPrediction
from .encoder import HighResolutionEncoder


class BMDELoc(nn.Module):
    """Run BMDE-Loc on preprocessed image tensors of shape (B, 3, H, W)."""

    def __init__(
        self,
        num_landmarks: int,
        input_size: tuple[int, int],
        *,
        state_steps: int = 4,
        update_bound: float = 2.0,
    ) -> None:
        super().__init__()
        self.encoder = HighResolutionEncoder()
        self.predictor = IdentitySpatialDecoder(
            self.encoder.channels,
            num_landmarks,
            input_size,
            state_steps=state_steps,
            update_bound=update_bound,
        )
        self.input_size = self.predictor.input_size

    def forward(self, images: Tensor, *, return_states: bool = False) -> LandmarkPrediction:
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, *self.input_size):
            raise ValueError(f"Expected images with shape (B, 3, {self.input_size[0]}, {self.input_size[1]})")
        if not images.is_floating_point():
            raise TypeError("Expected preprocessed floating-point images")
        return self.predictor(self.encoder(images), return_states=return_states)
