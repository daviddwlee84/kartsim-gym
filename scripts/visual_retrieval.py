"""Camera 1-NN memory diagnostic, not a neural policy or a held-out test.

Try both lexicographic action tie breaks: different demonstrations share the
start view. Exact RGB histories take priority over pooled visual neighbours.
Only hashes and scalar metrics leave the process.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
import tyro
from distill import rollout

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256

HISTORY = 4
SHAPE = (27, 48, 3)
FORCED_WINDOW = (100, 108)  # zero-based, half-open; see distill.rollout
# The prior all-train max/clean action stream matched race-1, not the greedy demo.
MATCHED_RGB = "da8bf64c88f644f13fa942464e93b14ea7f3367b54f4252aae904a36fc8a32e5"
MATCHED_ACTIONS = "d66a5d00d60a10464d12b709a4c0a628b545bdac73e1263b09e107f4092a0dd1"


class History:
    """Oldest to newest, repeating the first image for missing context."""

    def __init__(self):
        self.frames = deque(maxlen=HISTORY)

    def push(self, rgb):
        if rgb.shape != SHAPE or rgb.dtype != np.uint8:
            raise ValueError("expected 48x27 RGB bytes")
        # Mean intensity over 3x8 RGB blocks, quantized to six bits. The
        # squared-L2 expansion stays integer-exact in float32 (216 features).
        pooled = rgb.reshape(9, 3, 6, 8, 3).sum(axis=(1, 3, 4), dtype=np.int32) // 288
        frame = hashlib.sha256(rgb.tobytes()).digest(), pooled.ravel()
        self.frames.extend([frame] * (1 if self.frames else HISTORY))
        keys, features = zip(*self.frames, strict=True)
        return keys, np.concatenate(features).astype(np.float32)


def read_demo(data, row):
    path = data / row["file"]
    if (
        path.name != row["file"]
        or path.resolve().parent != data.resolve()
        or file_sha256(path) != row["sha256"]
    ):
        raise ValueError(f"invalid dataset file: {path.name}")
    with np.load(path, allow_pickle=False) as race:
        images, chosen = race["camera_rgb"], race["actions"]
    if (
        images.shape != (row["decisions"], *SHAPE)
        or images.dtype != np.uint8
        or chosen.shape != (len(images), 5)
    ):
        raise ValueError("unaligned race")
    if not np.issubdtype(chosen.dtype, np.integer) or np.any(
        (chosen < 0) | (chosen >= actions.HEADS)
    ):
        raise ValueError("invalid action")
    return images, chosen.astype(np.uint8, copy=False)


def split_matched(data, rows):
    """Audit whole streams before indexing. Reject even a repacked partial duplicate."""
    selected, excluded = [], []
    for row in rows:
        if row["split"] != "train":
            continue
        images, chosen = read_demo(data, row)
        rgb = hashlib.sha256(images.tobytes()).hexdigest()
        labels = hashlib.sha256(chosen.tobytes()).hexdigest()
        if (rgb == MATCHED_RGB) != (labels == MATCHED_ACTIONS):
            raise ValueError("partial match to excluded training demonstration")
        if labels == MATCHED_ACTIONS:
            excluded.append(row)
        else:
            selected.append(row)
    if len(excluded) != 1 or excluded[0]["teacher_greedy"] or not selected:
        raise ValueError("need exactly one matched non-greedy training demonstration and controls")
    return selected, excluded[0]


def examples(data, rows, omit_greedy):
    for row in rows:
        if row["split"] != "train" or (omit_greedy and row["teacher_greedy"]):
            continue
        images, chosen = read_demo(data, row)
        history = History()
        for image, action in zip(images, chosen, strict=True):
            yield (*history.push(image), tuple(action.tolist()), row["file"])


class Memory:
    """Order by whole action, not episode or row, before resolving any ties."""

    def __init__(self, samples, prefer_max):
        ordered = sorted(samples, key=lambda item: item[2], reverse=prefer_max)
        if not ordered:
            raise ValueError("empty training memory")
        keys, features, labels, self.sources = zip(*ordered, strict=True)
        self.labels = np.array(labels, dtype=np.uint8)
        self.exact = {}
        for i, key in enumerate(keys):
            self.exact.setdefault(key, i)
        self.features = np.stack(features)
        self.norms = np.einsum("ij,ij->i", self.features, self.features)

    def nearest(self, key, query):
        i = self.exact.get(key)
        if i is not None:
            return self.labels[i], self.sources[i]
        # The query norm is constant across examples. argmin takes the first tie.
        distance = self.norms - 2 * (self.features @ query)
        return self.labels[distance.argmin()], None


def evaluate(memory, steer):
    history = History()
    proposed = hashlib.sha256()
    # Use the same boundaries in clean controls. Never pass timing into retrieval.
    start, end = FORCED_WINDOW
    phases = {name: Counter() for name in ("before", "during", "after")}
    n = 0

    def act(rgb):
        nonlocal n
        action, source = memory.nearest(*history.push(rgb))
        if source is not None:
            phase = "before" if n < start else "during" if n < end else "after"
            phases[phase][source] += 1
        n += 1
        proposed.update(action.tobytes())
        return action

    result = rollout("village_R01", "camera_rgb", act, steer)
    hits = sum(counts.total() for counts in phases.values())
    return {
        **result,
        "exact_windows": hits,
        "exact_fraction": hits / result["decisions"],
        "exact_by_demo": phases,
        "post_window_decisions": max(0, n - end),
        "proposed_actions_sha256": proposed.hexdigest(),
    }


def compare(data: Path, out: Path, leave_out_matched: bool = False):
    """Run clean and forced-steer dev races from a local aligned-teacher-v1 dataset.

    Args:
        leave_out_matched: Only run the six controls excluding the prior race-1 match.
    """
    torch.set_num_threads(1)
    manifest = data / "dataset.json"
    dataset = json.loads(manifest.read_text())
    if (
        dataset["schema"] != "aligned-teacher-v1"
        or dataset["track"] != "village_R01"
        or dataset["pin"] != KARTSIM_COMMIT
        or dataset["checkout"] != KARTSIM_COMMIT
    ):
        raise ValueError("wrong data format, track or simulator version")
    rows = dataset["races"]
    train = [r for r in rows if r["split"] == "train"]
    if (
        len({r["sha256"] for r in rows}) != len(rows)
        or sum(r["teacher_greedy"] for r in train) != 1
    ):
        raise ValueError("need distinct races with one greedy training demonstration")
    excluded = None
    if leave_out_matched:
        train, matched = split_matched(data, train)
        excluded = {
            "file": matched["file"],
            "sha256": matched["sha256"],
            "rgb_sha256": MATCHED_RGB,
            "actions_sha256": MATCHED_ACTIONS,
            "decisions": matched["decisions"],
        }
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "dataset_sha256": file_sha256(manifest),
        "script_sha256": file_sha256(Path(__file__)),
        "teacher_sha256": dataset["teacher_sha256"],
        "pin": KARTSIM_COMMIT,
        "track": dataset["track"],
        "seed": 999,
        "history": HISTORY,
        "descriptor": "RGB SHA-256 first, then 9x6 six-bit mean intensity squared L2",
        "forced_window": FORCED_WINDOW,
        "excluded_match": excluded,
        "runs": [],
    }
    omit_options = (False,) if leave_out_matched else (False, True)
    for prefer_max in (True, False):
        for omit in omit_options:
            memory = Memory(examples(data, train, omit), prefer_max)
            for steer, condition in enumerate(("clean", "left", "right")):
                row = {
                    "tie": "max" if prefer_max else "min",
                    "omit_greedy": omit,
                    "leave_out_matched": leave_out_matched,
                    "examples_by_demo": Counter(memory.sources),
                    "examples": len(memory.labels),
                    "unique_histories": len(memory.exact),
                    "condition": condition,
                    **evaluate(memory, steer),
                }
                report["runs"].append(row)
                print(json.dumps(row), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(compare)
