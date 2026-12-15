from __future__ import annotations

from pathlib import Path

from kartsim_gym import assets


def test_missing_pack_parses_enoent() -> None:
    message = (
        "Error: ENOENT: no such file or directory, open '/x/webclone/site/p3553/track_common.rho'"
    )
    assert assets.missing_pack(message) == "track_common.rho"
    assert assets.missing_pack("RESULT ok") is None


def test_store_presence_and_sources(tmp_path: Path) -> None:
    store = assets.PackStore(tmp_path, {"a.rho": assets.Pack("a.rho", 3, "x")}, "abc")
    assert not store.present("a.rho")
    (tmp_path / "a.rho").write_bytes(b"abc")
    assert store.present("a.rho")
    assert store.urls[0] == "https://kartweb.app/p3553/"
    assert store.urls[1].endswith("/abc/mirror/p3553/")


def test_download_verifies_hash(tmp_path: Path, monkeypatch) -> None:
    data = b"pack bytes"
    pack = assets.Pack("p.rho", len(data), assets.hashlib.sha256(data).hexdigest())
    source = tmp_path / "src"
    source.mkdir()
    (source / "p.rho").write_bytes(data)
    store = assets.PackStore(tmp_path / "dst", {"p.rho": pack}, "abc")
    store.urls = [source.as_uri() + "/"]
    assert store.fetch("p.rho").read_bytes() == data
    bad = assets.PackStore(
        tmp_path / "bad", {"p.rho": assets.Pack("p.rho", len(data), "0" * 64)}, "abc"
    )
    bad.urls = [source.as_uri() + "/"]
    monkeypatch.setattr(assets.time, "sleep", lambda _: None)
    try:
        bad.fetch("p.rho")
    except assets.AssetError as error:
        assert "sha256" in str(error)
    else:
        raise AssertionError("a corrupt download must fail")
    assert not (tmp_path / "bad" / "p.rho").exists()
