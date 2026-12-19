"""Small policies for distilling a teacher's factorised action logits."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from kartsim_gym.actions import HEADS
from kartsim_gym.protocol import OBS_DIM


class Student(nn.Module):
    """Map a fixed history of normalised states or raw RGB frames to action logits."""

    def __init__(self, mode: str, history: int = 4):
        super().__init__()
        if history < 1:
            raise ValueError("history must be positive")
        self.mode = mode
        self.history = history
        if mode == "state":
            self.net = nn.Sequential(
                nn.Linear(history * OBS_DIM, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, sum(HEADS)),
            )
        elif mode in ("sensor_rgb", "camera_rgb"):
            self.net = nn.Sequential(
                nn.Conv2d(3 * history, 16, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.ReLU(),
                # Keep spatial locations distinguishable across input resolutions.
                nn.AdaptiveAvgPool2d((4, 6)),
                nn.Flatten(),
                nn.Linear(32 * 4 * 6, 64),
                nn.ReLU(),
                nn.Linear(64, sum(HEADS)),
            )
        else:
            raise ValueError(f"unknown student mode: {mode!r}")

    def forward(self, x: Tensor) -> Tensor:
        """Return [B, 13] logits from float32 [B, T, 82] or uint8 [B, T, H, W, 3]."""
        if self.mode == "state":
            if x.shape[1:] != (self.history, OBS_DIM) or x.dtype != torch.float32:
                raise ValueError(f"expected float32 [B, {self.history}, {OBS_DIM}]")
            return self.net(x.flatten(1))

        if x.ndim != 5 or x.shape[1] != self.history or x.shape[-1] != 3 or x.dtype != torch.uint8:
            raise ValueError(f"expected uint8 [B, {self.history}, H, W, 3]")
        # Stack frames in time order, with each frame's RGB channels adjacent.
        frames = x.permute(0, 1, 4, 2, 3).flatten(1, 2)
        return self.net(frames.float().div_(255))


def distillation_loss(student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
    """Mean KL(teacher || student) over examples and equally weighted action heads."""
    if student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have matching [B, 13] shapes")
    students = student_logits.split(HEADS, dim=-1)
    teachers = teacher_logits.detach().split(HEADS, dim=-1)
    losses = [
        F.kl_div(s.log_softmax(-1), t.log_softmax(-1), reduction="batchmean", log_target=True)
        for s, t in zip(students, teachers, strict=True)
    ]
    return torch.stack(losses).mean()


def greedy(logits: Tensor) -> Tensor:
    """Return the [B, 5] integer choices in action-head order."""
    return torch.stack([head.argmax(-1) for head in logits.split(HEADS, dim=-1)], dim=-1)
