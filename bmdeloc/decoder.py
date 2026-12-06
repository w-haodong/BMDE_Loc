"""Shared bounded multiplicative transitions on a fine spatial grid."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .features import MultiResolutionContext, position_encoding


@dataclass
class LandmarkPrediction:
    """Coordinates in input pixels and distributions on the stride-four grid."""

    coordinates: Tensor
    probability: Tensor
    state_probabilities: tuple[Tensor, ...] | None = None


@dataclass
class SpatialState:
    """Landmark tokens, coarse image tokens, fine features, and log probabilities."""

    query: Tensor
    image: Tensor
    fine: Tensor
    log_probability: Tensor


class IdentitySpatialDecoder(nn.Module):
    """Initialize, refine, and decode one spatial distribution per landmark."""

    def __init__(
        self,
        channels: tuple[int, ...],
        num_landmarks: int,
        input_size: tuple[int, int],
        *,
        state_steps: int = 4,
        update_bound: float = 2.0,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("The decoder expects four feature scales")
        if len(input_size) != 2 or any(
            type(size) is not int or size <= 0 or size % 32 for size in input_size
        ):
            raise ValueError("Input height and width must be positive multiples of 32")
        if type(num_landmarks) is not int or num_landmarks < 1:
            raise ValueError("num_landmarks must be a positive integer")
        if type(state_steps) is not int or state_steps < 1:
            raise ValueError("state_steps must be a positive integer")
        if not math.isfinite(update_bound) or update_bound <= 0:
            raise ValueError("update_bound must be finite and positive")

        self.input_size = tuple(input_size)
        self.count = num_landmarks
        self.dimension = 32
        self.state_steps = state_steps
        self.update_bound = update_bound
        query_dim = 512
        self.context = MultiResolutionContext(channels, self.dimension, query_dim)
        self.landmark_queries = nn.Parameter(torch.randn(num_landmarks, query_dim))
        self.token_type = nn.Embedding(2, query_dim)
        self.joint_layer = nn.TransformerEncoderLayer(
            query_dim, nhead=8, dim_feedforward=2048, dropout=0.1, batch_first=True
        )
        self.coarse_feedback = nn.Linear(query_dim, query_dim, bias=False)
        self.fine_feedback = nn.Linear(self.dimension, query_dim, bias=False)
        self.query_norm = nn.LayerNorm(query_dim)
        self.prior_query = nn.Linear(query_dim, self.dimension, bias=False)
        self.update_query = nn.Linear(query_dim, self.dimension, bias=False)

        height, width = self.input_size
        self.deep_size = (height // 32, width // 32)
        self.fine_size = (height // 4, width // 4)
        self.register_buffer("deep_position", position_encoding(query_dim, *self.deep_size))
        self.register_buffer("fine_position", position_encoding(self.dimension, *self.fine_size))
        yy, xx = torch.meshgrid(
            torch.linspace(0, height - 1, self.fine_size[0]),
            torch.linspace(0, width - 1, self.fine_size[1]),
            indexing="ij",
        )
        self.register_buffer("coordinate_grid", torch.stack((xx, yy), -1).flatten(0, 1))

    def coarse_mass(self, probability: Tensor) -> Tensor:
        """Sum the mass of the 8 x 8 fine locations in each coarse cell."""
        batch_size, landmarks = probability.shape[:2]
        height, width = self.deep_size
        return probability.reshape(batch_size, landmarks, height, 8, width, 8).sum(
            (3, 5)
        ).flatten(2)

    def fine_from_spatial(self, spatial: Tensor, image: Tensor) -> Tensor:
        context = image.transpose(1, 2).reshape(len(image), -1, *self.deep_size)
        return self.context.add_image_context(spatial, context) + self.fine_position.to(
            context.dtype
        )

    def initialize_state(self, semantic: Tensor, spatial: Tensor) -> SpatialState:
        image = (semantic + self.deep_position.to(semantic.dtype)).flatten(2).transpose(1, 2)
        image = image + self.token_type.weight[1]
        query = self.landmark_queries[None].expand(len(image), -1, -1) + self.token_type.weight[0]
        fine = self.fine_from_spatial(spatial, image)
        prior_query = self.prior_query(self.query_norm(query))
        with torch.autocast(device_type=fine.device.type, enabled=False):
            logits = prior_query.float() @ fine.float().flatten(2) / math.sqrt(self.dimension)
            log_probability = logits.log_softmax(-1).reshape(
                len(image), self.count, *self.fine_size
            )
        return SpatialState(query, image, fine, log_probability)

    def read_state(self, state: SpatialState) -> Tensor:
        """Gather coarse and fine image features under the current distribution."""
        probability = state.log_probability.float().exp()
        coarse = self.coarse_mass(probability)
        summary_coarse = coarse.to(state.image.dtype) @ state.image
        summary_fine = probability.flatten(2).to(state.fine.dtype) @ state.fine.flatten(
            2
        ).transpose(1, 2)
        return self.coarse_feedback(summary_coarse) + self.fine_feedback(summary_fine)

    def transition(self, state: SpatialState, spatial: Tensor) -> SpatialState:
        """Reuse one token interaction layer and apply a bounded log-score increment."""
        query = state.query + self.read_state(state)
        tokens = self.joint_layer(torch.cat((query, state.image), 1))
        query, image = tokens[:, :self.count], tokens[:, self.count:]
        fine = self.fine_from_spatial(spatial, image)
        projected = self.update_query(self.query_norm(query))
        with torch.autocast(device_type=fine.device.type, enabled=False):
            scores = projected.float() @ fine.float().flatten(2) / math.sqrt(self.dimension)
            delta = self.update_bound * scores.tanh()
            log_probability = (state.log_probability.flatten(2) + delta).log_softmax(-1)
            log_probability = log_probability.reshape(len(image), self.count, *self.fine_size)
        return SpatialState(query, image, fine, log_probability)

    def decode_coordinates(self, log_probability: Tensor) -> Tensor:
        """Take the final spatial expectation on an (x, y) pixel grid."""
        with torch.autocast(device_type=log_probability.device.type, enabled=False):
            return log_probability.float().exp().flatten(2) @ self.coordinate_grid.float()

    def forward(
        self, features: list[Tensor] | tuple[Tensor, ...], *, return_states: bool = False
    ) -> LandmarkPrediction:
        native = self.context.prepare(features)
        # The native spatial term is fixed. The contextual term evolves with the tokens.
        spatial = self.context.spatial_field(native)
        state = self.initialize_state(self.context.semantic_field(native), spatial)
        states = [state.log_probability] if return_states else None
        for _ in range(self.state_steps):
            state = self.transition(state, spatial)
            if states is not None:
                states.append(state.log_probability)
        probability = state.log_probability.exp()
        trajectory = (
            tuple(log_p.exp() for log_p in states[:-1]) + (probability,)
            if states is not None
            else None
        )
        return LandmarkPrediction(
            self.decode_coordinates(state.log_probability), probability, trajectory
        )
