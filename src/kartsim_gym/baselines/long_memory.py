"""Causal camera policy with a recurrent correction to a frozen single-frame student."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from kartsim_gym.baselines.student import Student, greedy

FRAME_SHAPE = (27, 48, 3)


class LongMemoryStudent(nn.Module):
    """Consume one race at a time; pass the returned GRU state to the next chunk."""

    def __init__(self, camera: Student):
        super().__init__()
        if (camera.mode, camera.history) != ("camera_rgb", 1):
            raise ValueError("expected a single-frame camera student")
        camera.requires_grad_(False)
        self.encoder = camera.net[:-1]
        projection = camera.net[-1]
        if not isinstance(projection, nn.Linear):
            raise TypeError("expected a linear camera action head")
        self.projection = projection
        width = projection.in_features
        self.norm = nn.LayerNorm(width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.correction = nn.Linear(width, projection.out_features)
        # PyTorch packs reset, update, new gates. Start half the units on a slow
        # timescale (sigmoid(4.5) ** 96 ~ 0.35); the other half can react quickly.
        with torch.no_grad():
            bias = self.gru.bias_ih_l0
            if not isinstance(bias, Tensor):
                raise TypeError("expected a GRU input bias tensor")
            bias[width : width + width // 2].fill_(4.5)

    def encode(self, frames: Tensor) -> Tensor:
        """Map uint8 [T, 27, 48, 3] to frozen, per-frame features without temporal mixing."""
        if frames.ndim != 4 or frames.shape[1:] != FRAME_SHAPE or frames.dtype != torch.uint8:
            raise ValueError("expected uint8 [T, 27, 48, 3]")
        return self.encoder(frames.movedim(-1, 1).float().div_(255))

    def from_features(
        self, features: Tensor, hidden: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return all causal logits and the last state for an unbatched [T, D] sequence."""
        memory, state = self.gru(self.norm(features), hidden)
        return self.projection(features) + self.correction(memory), state

    def forward(self, frames: Tensor, hidden: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return self.from_features(self.encode(frames), hidden)


class MemoryPolicy:
    """Online greedy policy. Reset at every episode boundary, never at TBPTT boundaries."""

    def __init__(self, model: LongMemoryStudent, *, scrub: bool = False):
        self.model = model.eval()
        self.scrub = scrub
        self.reset()

    def reset(self) -> None:
        self.hidden: Tensor | None = None

    @torch.inference_mode()
    def __call__(self, frame: np.ndarray) -> np.ndarray:
        logits, state = self.model(torch.from_numpy(frame)[None], self.hidden)
        self.hidden = None if self.scrub else state
        return greedy(logits)[0].numpy()
