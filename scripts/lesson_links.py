"""Keep authored lesson citations and generated reverse links in sync."""

from __future__ import annotations

import argparse
import os
import re
import tomllib
from collections import defaultdict
from pathlib import Path

BEGIN = "<!-- related-lessons:begin -->"
END = "<!-- related-lessons:end -->"


def navigation(items):
    for item in items:
        for label, value in item.items():
            if isinstance(value, list):
                yield from navigation(value)
            else:
                yield value, label


def update(text: str, links: list[str]) -> str:
    if (
        text.count(BEGIN) != text.count(END)
        or text.count(BEGIN) > 1
        or text.find(BEGIN) > text.find(END)
    ):
        raise ValueError("malformed related-lessons markers")
    block = "\n".join([BEGIN, "## Related lessons", "", *links, END]) if links else ""
    if BEGIN in text:
        before, _, rest = text.partition(BEGIN)
        return before + block + rest.partition(END)[2]
    return text.rstrip() + "\n\n" + block + "\n" if block else text


def sync(root: Path, *, write=False):
    docs = (root / "docs").resolve()
    nav = tomllib.loads((root / "zensical.toml").read_text())["project"]["nav"]
    entries = list(navigation(nav))
    names = {docs / path: label for path, label in entries}
    files = set(docs.rglob("*.md"))
    if set(names) != files or len(entries) != len(files):
        raise ValueError(f"check navigation (each page exactly once): {set(names) ^ files}")
    learn = docs / "learn"
    hub = learn / "index.md"
    lessons = {p for p in files if p.parent == learn and p != hub}
    incoming = defaultdict(list)
    for page in names:
        if page not in lessons:
            continue
        text = re.sub(r"(?ms)^```.*?^```[^\n]*", "", page.read_text())
        targets = {
            (page.parent / path).resolve()
            for path in re.findall(r"\]\(([^\s#:)]+\.md)(?:#[^)]*)?\)", text)
        }
        if not targets <= files:
            raise ValueError(f"{page.name}: missing page {targets - files}")
        if hub not in targets or not (targets & lessons - {page}):
            raise ValueError(f"{page.name}: link the learning map and another lesson")
        evidence = {
            t
            for t in targets
            if t.parent == docs / "research" or t in (docs / "index.md", docs / "vision.md")
        }
        if not evidence:
            raise ValueError(f"{page.name}: link an experiment")
        for target in targets - lessons - {hub}:
            relative = Path(os.path.relpath(page, target.parent)).as_posix()
            incoming[target].append(f"- [{names[page]}]({relative})")
    changes = {}
    for page in sorted(files - lessons - {hub}):
        text = page.read_text()
        result = update(text, incoming[page])
        if text != result:
            changes[page] = result
    for page, text in changes.items():
        print(("updated" if write else "stale"), page.relative_to(root))
        if write:
            page.write_text(text)
    print(f"{len(lessons)} lessons, {sum(map(len, incoming.values()))} backlinks")
    return not changes or write


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Update only marked regions or append a new one"
    )
    raise SystemExit(0 if sync(Path.cwd(), write=parser.parse_args().write) else 1)
