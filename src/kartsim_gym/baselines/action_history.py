"""Causal action features and a linear residual on a frozen camera student."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.functional import one_hot

from kartsim_gym.actions import HEADS

PAST = 4


def encode_actions(executed: Tensor) -> Tensor:
    """One hot per head, so even all-neutral commands differ from zero padding."""
    if executed.ndim != 2 or executed.shape[1] != len(HEADS) or executed.dtype != torch.long:
        raise ValueError("expected int64 [decisions, heads] executed actions")
    return torch.cat([one_hot(executed[:, i], n) for i, n in enumerate(HEADS)], dim=1).float()


def past_actions(executed: Tensor) -> Tensor:
    """For a single race, return [N, PAST, 13] covering t-4 through t-1 only."""
    commands = encode_actions(executed)
    padded = torch.cat((commands.new_zeros(PAST, sum(HEADS)), commands))
    return padded[:-1].unfold(0, PAST, 1).transpose(1, 2)


class ActionResidual(nn.Module):
    """Add only the auxiliary terms of a widened final projection to camera logits."""

    def __init__(self, history: int, use_actions: bool):
        super().__init__()
        self.history = history
        self.use_actions = use_actions
        self.projection = nn.Linear(
            history + (PAST * sum(HEADS) if use_actions else 0), sum(HEADS), bias=False
        )
        nn.init.zeros_(self.projection.weight)

    def forward(self, logits: Tensor, speed: Tensor, past: Tensor | None = None) -> Tensor:
        if speed.shape != (len(logits), self.history) or logits.shape != (len(speed), sum(HEADS)):
            raise ValueError("misaligned speed or camera logits")
        if self.use_actions:
            if past is None or past.shape != (len(speed), PAST, sum(HEADS)):
                raise ValueError("missing or misaligned action history")
            speed = torch.cat((speed, past.flatten(1)), dim=1)
        elif past is not None:
            raise ValueError("speed-only residual does not take past actions")
        return logits + self.projection(speed)
