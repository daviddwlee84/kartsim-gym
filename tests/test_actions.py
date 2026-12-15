from __future__ import annotations

import itertools

import numpy as np
import pytest

from kartsim_gym import actions


def test_roundtrip_every_id() -> None:
    for action in range(actions.N_ACTIONS):
        assert int(actions.encode(actions.decode(action))) == action


def test_every_head_combination_is_a_distinct_id() -> None:
    combos = list(itertools.product(*(range(h) for h in actions.HEADS)))
    ids = actions.encode(np.array(combos))
    assert len(combos) == actions.N_ACTIONS == len(set(ids.tolist()))


def test_upstream_numbering() -> None:
    # KartSim action_space.py: legacy ids 0..71 keep their layout; left+right chords are 72..95.
    assert int(actions.encode([1, 1, 0, 0, 0])) == 1 + 3
    assert int(actions.encode([0, 1, 1, 1, 1])) == 3 + 9 + 18 + 36
    assert int(actions.encode([3, 0, 0, 0, 0])) == 72
    assert int(actions.encode([3, 2, 1, 1, 1])) == 95
    assert actions.FORWARD == 3


def test_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        actions.encode([4, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        actions.decode(96)
    with pytest.raises(ValueError):
        actions.encode([0, 0, 0])


def test_decode_many_shape() -> None:
    assert actions.decode_many([[0, 95]]).shape == (1, 2, 5)
