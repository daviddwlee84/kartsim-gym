"""Small deterministic search contracts, no simulator or game files."""

import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def tree(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import tape_tree

    return tape_tree


def test_only_one_boundary_per_edit(tree):
    tape = np.tile(np.array([3, 4, 13, 10], dtype=np.uint8), 48)
    options = tree.menu(tape)
    assert len(options) == 6
    for block, variants in enumerate(options):
        assert len(variants) == 7
        assert np.array_equal(variants[0], tape[32 * block : 32 * (block + 1)])
        for changed in variants[1:]:
            assert (
                tree.actions.decode_many(variants[0]) != tree.actions.decode_many(changed)
            ).sum() == 1
    with pytest.raises(ValueError, match="192"):
        tree.menu(tape[:-1])


def test_explore_all_then_prefer_high_return(tree):
    rng = random.Random(1)
    root = tree.Node()
    for _ in range(40):
        edits, path = tree.choose(root, (3, 2), rng)
        assert len(edits) == 2
        for node in path:
            node.visits += 1
            node.total += int(edits[0] == 2)
    assert set(root.children) == {0, 1, 2}
    assert root.children[2].visits > root.children[0].visits > 0
    assert len(root.children[2].children) == 2


def test_failure_cannot_beat_finish(tree):
    assert tree.utility(None, 10000, 1000, 0, True) < tree.utility(1000, -10000, 1000, 0, True)
    assert tree.utility(984, 0, 1000, 0, False) > tree.utility(1000, 1000, 1000, 0, False)
    assert tree.utility(1000, 1, 1000, 0, True) > tree.utility(1000, -1, 1000, 0, True)


def test_suffix_excludes_prefix_and_autoreset(tree):
    class Proc:
        def reset(self):
            self.i = 0

        def step(self, action):
            self.i += 1
            return SimpleNamespace(reward=[self.i], done=[self.i == 3], outcome=[1], race_ms=[80])

    tape = np.ones(6, dtype=np.uint8)
    assert tree.rollout(Proc(), tape, 1) == (80, 5.0, 3, "finished")
    assert tree.rollout(Proc(), tape[:2], 1) == (None, 2.0, 2, "budget_cut")


def test_subsets_keep_or_omit_one_selected_edit(tree):
    assert list(tree.subset_choices((2, 0, 1), (3, 2, 2))) == [
        (0, 0, 0),
        (0, 0, 1),
        (2, 0, 0),
        (2, 0, 1),
    ]
    with pytest.raises(ValueError, match="valid choice"):
        list(tree.subset_choices((3, 0, 1), (3, 2, 2)))
