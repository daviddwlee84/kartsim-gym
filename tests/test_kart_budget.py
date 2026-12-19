"""The worker budget must cover the full track-by-kart design."""

import pytest

from kartsim_gym.baselines.args import PpoArgs


def test_balanced_kart_workers():
    args = PpoArgs(extra_tracks=("forest_R02",), home_weight=2, extra_karts=(83, 1398))
    assert [args.workers(n) for n in (1, 12, 32)] == [9, 9, 9]
    args.num_workers = 18
    assert args.workers(8) == 18
    args.num_workers = 12
    with pytest.raises(ValueError, match="track-kart"):
        args.workers(8)


@pytest.mark.parametrize("extras", [(0,), (83, 83), (-1,)])
def test_invalid_kart_workers(extras):
    with pytest.raises(ValueError, match="kart IDs"):
        PpoArgs(extra_karts=extras).workers(4)


def test_primary_kart_cannot_be_ambiguous():
    with pytest.raises(ValueError, match="kart IDs"):
        PpoArgs(kart=83, extra_karts=(83,)).workers(4)
    with pytest.raises(ValueError, match="kart IDs"):
        PpoArgs(config_overrides={"kart": 83}, extra_karts=(1398,)).workers(4)
