"""Offline display labels from an installed KartSim checkout. Never change a race ID."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from kartsim_gym import _upstream
from kartsim_gym.settings import Settings

LOCALES = ("zh-TW", "zh-CN", "ko", "en")
REVERSE = {"zh-CN": "[反]", "ko": "[역방향] ", "en": "[Reverse] "}


def _table(path: Path, symbol: str) -> dict:
    """Read only a JSON-compatible literal, never execute client code."""
    text = path.read_text("utf-8")
    match = re.search(rf"^export const {symbol}\b[^\n]*? = (\{{.*?\n\}});", text, re.M | re.S)
    if not match:
        raise ValueError(f"unsupported catalogue format: {symbol}")
    return json.loads(re.sub(r",\s*\}$", "}", match[1]))


@dataclass(frozen=True)
class Entry:
    kind: str
    id: str
    labels: dict[str, str]
    aliases: tuple[str, ...] = ()
    internal: str | None = None
    tw_source_id: str | None = None
    cn_variant_of: int | None = None

    def display(self, locale: str) -> str:
        """Fall back to the original ID, never to an unmarked translation."""
        if locale not in LOCALES:
            raise ValueError(f"unsupported locale: {locale}")
        name = self.labels.get(locale)
        return f"{name} ({self.id})" if name else self.id


class Catalogue:
    def __init__(self, entries):
        self.entries = tuple(entries)
        self.index = {}
        for row in self.entries:
            for code in (row.id, *row.aliases):
                key = (row.kind, code.casefold())
                if key in self.index:
                    raise ValueError(f"ambiguous {row.kind} ID: {code}")
                self.index[key] = row

    def lookup(self, kind: str, code: str | int) -> Entry | None:
        return self.index.get((kind, str(code).casefold()))

    def taiwan_karts(self, source_id: int) -> list[Entry]:
        """Return only explicit import links, never derive a KartSim ID arithmetically."""
        return [e for e in self.entries if e.kind == "kart" and e.tw_source_id == str(source_id)]

    def search(self, query: str) -> list[Entry]:
        """Keep all candidates; name collisions are not identity evidence."""

        def norm(text):
            return "".join(text.casefold().split())

        key = norm(query)
        if not key:
            raise ValueError("empty search")
        return [
            row
            for row in self.entries
            if any(
                key in norm(s)
                for s in (row.id, *row.aliases, row.internal or "", *row.labels.values())
            )
        ]

    @classmethod
    def load(cls, upstream: Path | None = None) -> Catalogue:
        settings = Settings()
        checkout = _upstream.locate(
            settings.home, upstream or settings.kartsim_root, allow_clone=False, strict=True
        )
        src = checkout.client / "src"
        tables = src / "i18n/catalogs"
        resources = src / "resources"
        directory = checkout.root / "server-go/internal/data/economy"

        def read(path):
            return json.loads(path.read_text("utf-8"))

        def catalogue(filename):
            # These blobs may be outside a sparse working tree but present locally.
            path = (directory / filename).relative_to(checkout.root).as_posix()
            try:
                raw = subprocess.check_output(
                    [
                        "git",
                        "--no-lazy-fetch",
                        "-C",
                        str(checkout.root),
                        "show",
                        f"{_upstream.KARTSIM_COMMIT}:{path}",
                    ],
                    stderr=subprocess.DEVNULL,
                )
            except subprocess.CalledProcessError as exc:
                raise FileNotFoundError(
                    "missing local directory metadata; use --upstream with a full pinned checkout"
                ) from exc
            return json.loads(raw)

        return cls.from_tables(
            catalogue("track-directory.json")["tracks"],
            catalogue("vehicle-directory.json")["vehicles"],
            _table(tables / "tracks.ts", "trackNames"),
            _table(tables / "item-names.ts", "itemNameTranslations"),
            _table(tables / "item-names.ts", "itemChineseNameOverrides"),
            read(tables / "item-name-sources.json"),
            read(resources / "taiwan-tracks.json")["tracks"],
            read(resources / "taiwan-vehicles.json")["vehicles"],
            read(resources / "taiwan-vehicle-variants.json")["variants"],
        )

    @classmethod
    def from_tables(
        cls,
        tracks,
        vehicles,
        titles,
        translations,
        overrides,
        sources,
        tw_tracks,
        imports,
        variants,
    ):
        names = {key.casefold(): v for key, v in titles.items()}
        tw = {t["id"].casefold(): t for t in tw_tracks}
        entries = []
        for track in tracks:
            code = track["id"]
            aliases = tuple(track["aliases"])
            keys = [name.casefold() for name in (code, *aliases)]
            reverse = track["reverse"]
            match = next((names[k] for k in keys if k in names), None)
            if match is None and reverse:
                match = next(
                    (names[k[:-4]] for k in keys if k.endswith("_rvs") and k[:-4] in names), None
                )
            labels = {}
            if match:
                for locale, value in zip(("zh-CN", "en", "ko"), match, strict=True):
                    if value:
                        prefix = REVERSE[locale] if reverse else ""
                        labels[locale] = prefix + value.removeprefix(prefix)
            local = next((tw[k] for k in keys if k in tw and tw[k]["reverse"] == reverse), None)
            if local:
                labels["zh-TW"] = local["title"]
            elif not match and track.get("title"):
                labels["zh-CN"] = track["title"]
            entries.append(
                Entry("track", code, labels, aliases, tw_source_id=local["id"] if local else None)
            )

        imported = {t["definition"]["itemId"]: t for t in imports if t["source"] == "taiwan"}
        regional = {t["itemId"]: t for t in variants}
        for row in vehicles:
            item = row["itemId"]
            if item == 0 and row.get("systemKey") != "practiceKart":
                continue
            internal = row["internalId"]
            label = row["title"]
            labels = {}
            tw_id = cn_id = None
            if item in imported:
                data = imported[item]
                labels["zh-TW"] = data["definition"]["title"]
                if data["sourceTwItemId"] is not None:
                    tw_id = str(data["sourceTwItemId"])
            elif item in regional:
                variant = regional[item]
                labels["zh-TW"] = variant["title"]
                cn_id = variant["cnItemId"]
            else:
                source = sources.get(f"3:{item}", label)
                if source and source not in (internal, f"{internal} ({item})", str(item)):
                    labels["zh-CN"] = overrides.get(source, source)
                    if source in translations:
                        en, ko = translations[source]
                        labels.update({k: v for k, v in (("en", en), ("ko", ko)) if v})
            entries.append(
                Entry(
                    "kart",
                    str(item),
                    labels,
                    internal=internal,
                    tw_source_id=tw_id,
                    cn_variant_of=cn_id,
                )
            )
        return cls(entries)
