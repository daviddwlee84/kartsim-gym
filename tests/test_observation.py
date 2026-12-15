from kartsim_gym import observation
from kartsim_gym.protocol import OBS_DIM


def test_names_cover_every_feature() -> None:
    assert len(observation.NAMES) == OBS_DIM == len(set(observation.NAMES))
    assert observation.index("km_to_finish") == 81
    assert observation.index("gate0_forward") == 33
    assert observation.index("ray-90_distance") == 58
