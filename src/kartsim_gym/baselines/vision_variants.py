"""Camera students and a camera + signed forward speed hybrid for distillation."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from kartsim_gym.baselines.student import Student


class VisionVariant(nn.Module):
    """Predict action logits from an oldest-to-newest window within one episode.

    ``camera`` preserves the camera_rgb Student's network and checkpoint keys.
    ``speed`` is a hybrid: supply only the simulator's normalised forward_speed
    for each frame, retaining its sign. ``gru`` uses only camera frames.
    """

    def __init__(self, variant: str, history: int = 4):
        super().__init__()
        if variant not in ("camera", "speed", "gru"):
            raise ValueError(f"unknown vision variant: {variant!r}")
        if history < 1:
            raise ValueError("history must be positive")
        self.variant = variant
        self.history = history
        self.net = Student("camera_rgb", 1 if variant == "gru" else history).net
        if variant == "camera":
            return

        # Keep the Student encoder up to its final action projection.
        projection = self.net[-1]
        assert isinstance(projection, nn.Linear)
        width = projection.in_features
        self.net = self.net[:-1]
        if variant == "speed":
            # Start from the exact camera projection without drawing new random weights.
            projection.weight = nn.Parameter(nn.functional.pad(projection.weight, (0, history)))
            projection.in_features = width + history
        else:
            self.gru = nn.GRU(width, width, batch_first=True)
        self.head = projection

    def forward(self, frames: Tensor, speed: Tensor | None = None) -> Tensor:
        """Map uint8 [B, T, H, W, 3] and optional float32 [B, T] to [B, 13]."""
        if (
            frames.ndim != 5
            or frames.shape[1] != self.history
            or frames.shape[-1] != 3
            or frames.dtype != torch.uint8
        ):
            raise ValueError(f"expected uint8 [B, {self.history}, H, W, 3]")
        if self.variant == "speed":
            if (
                not isinstance(speed, Tensor)
                or speed.dtype != torch.float32
                or speed.shape != frames.shape[:2]
            ):
                raise ValueError(f"expected signed forward speed as float32 [B, {self.history}]")
        elif speed is not None:
            raise ValueError("only the speed hybrid accepts speed")

        # Stack time into channels for the CNN, or into the batch for a shared frame encoder.
        rgb = frames.movedim(-1, 2)
        pixels = rgb.flatten(0, 1) if self.variant == "gru" else rgb.flatten(1, 2)
        features = self.net(pixels.float().div_(255))
        if self.variant == "gru":
            # Omitting h0 starts each example at zero; never carry state across calls.
            _, hidden = self.gru(features.unflatten(0, frames.shape[:2]))
            return self.head(hidden[-1])
        if speed is not None:
            return self.head(torch.cat((features, speed), dim=1))
        return features
