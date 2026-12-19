"""Demonstration fingerprints distinguish different arrays, not archive metadata."""

from pathlib import Path

import numpy as np
import pytest


def test_array_identity(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from collect_teacher import array_sha256

    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    digest = array_sha256(values)
    assert digest == array_sha256(np.asfortranarray(values))
    assert digest != array_sha256(values.reshape(4, 2))
    assert digest != array_sha256(values.view(np.uint32))
    values[0, 1] += 1
    assert digest != array_sha256(values)
    with pytest.raises(ValueError, match="object"):
        array_sha256(np.array([object()]))
