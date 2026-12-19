"""Knowledge links must be deterministic and preserve authored prose."""

from pathlib import Path

import pytest


@pytest.fixture
def links(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import lesson_links

    return lesson_links


def test_generated_region_is_idempotent(links):
    content = "An original claim.\n"
    updated = links.update(content, ["- A"])
    assert updated.startswith(content)
    assert links.update(updated, ["- A"]) == updated
    assert links.update(updated + "Postscript", ["- B"]).endswith(links.END + "\nPostscript")
    with pytest.raises(ValueError, match="malformed"):
        links.update(links.END + links.BEGIN, ["- B"])


def test_missing_evidence_or_stale_links(tmp_path, links):
    (tmp_path / "zensical.toml").write_text(
        '[project]\nnav=[{Home="index.md"},{Map="learn/index.md"},{A="learn/a.md"},{B="learn/b.md"}]'
    )
    docs = tmp_path / "docs"
    (docs / "learn").mkdir(parents=True)
    (docs / "index.md").write_text("# Results\n")
    (docs / "learn/index.md").write_text("# Map\n")
    for page, other in [("a", "b"), ("b", "a")]:
        (docs / f"learn/{page}.md").write_text(
            f"[map](index.md) [next]({other}.md) [result](../index.md)"
        )
    assert not links.sync(tmp_path)
    assert links.sync(tmp_path, write=True) and links.sync(tmp_path)
    (docs / "learn/a.md").write_text(
        "[map](index.md) [next](b.md)\n```text\n[not evidence](../index.md)\n```"
    )
    with pytest.raises(ValueError, match="link an experiment"):
        links.sync(tmp_path)
