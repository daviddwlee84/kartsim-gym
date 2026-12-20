"""Verify original worker bytes before comparing esbuild entry comments."""

from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def rebuild(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import incentive_rebuild

    return incentive_rebuild


def test_only_entry_label_changes(rebuild):
    def check(label, code):
        blob = b"// " + label.encode() + b"\n" + code
        return rebuild.check_build(blob, sha256(blob).hexdigest(), label)

    a = check("a.ts", b"const cost = 1;\n")
    b = check("b.ts", b"const cost = 1;\n")
    assert a["raw"] != b["raw"] and a["normalized"] == b["normalized"]
    assert check("b.ts", b"const cost = 2;\n")["normalized"] != a["normalized"]
    with pytest.raises(ValueError, match="raw worker"):
        rebuild.check_build(b"// b.ts\nconst cost = 1;\n", a["raw"], "b.ts")


@pytest.mark.parametrize("blob", [b"// other.ts\n", b"// a.ts\n// a.ts\n", b"x(); // a.ts\n"])
def test_require_unique_standalone_marker(rebuild, blob):
    with pytest.raises(ValueError, match="entry comment"):
        rebuild.check_build(blob, sha256(blob).hexdigest(), "a.ts")
