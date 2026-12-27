"""Group one verified 16-decision pulse by complete sent-command sequence.

    echo '{"cut":20,"decisions":40,"changes":[20,28,35]}' | just pulse-lengths 8 16

The inclusive length intervals are [0,0], [1,8], [9,15], [16,16]. With 0 and
16 already represented, use 1 and 9. The first differing command is 28.
Null in the output means identical commands through termination.

Use absolute zero-based indices. decisions is the full recorded command count,
including the last command even if it ran for only one tick. Supply all direct
edits against same-state proposals. Use [] for no edits and cut="miss" only
for a verified non-trigger. Never substitute a short log for early termination.

Assume a common initial state, clock, trigger and random stream, deterministic
execution, the same live policy, no retrigger and side-effect-free queries and
release. Zero means no override. This arithmetic neither authenticates records
nor runs simulations. A difference cannot predict the suffix or outcome.
"""

import argparse
import json
import sys

LIMIT = 16


def compare(record: dict, left: int, right: int) -> dict:
    """Reject missing evidence; compare either ordering of two lengths."""
    if not isinstance(record, dict) or record.keys() != {"cut", "decisions", "changes"}:
        raise ValueError("expected exactly cut, decisions and changes")
    if any(type(n) is not int or not 0 <= n <= LIMIT for n in (left, right)):
        raise ValueError("lengths must be integers in 0..16")
    cut, stop, changes = record["cut"], record["decisions"], record["changes"]
    if type(stop) is not int or stop <= 0 or not isinstance(changes, list):
        raise ValueError("expected a positive command count and a complete edit list")
    if cut == "miss":
        if changes:
            raise ValueError("a missed trigger cannot have edits")
        return {"status": "miss", "intervals": [[0, LIMIT]], "representatives": [], "first": None}
    if type(cut) is not int or not 0 <= cut < stop:
        raise ValueError("expected a recorded cut or explicit miss")
    if any(type(i) is not int or not cut <= i < min(stop, cut + LIMIT) for i in changes):
        raise ValueError("edit outside the executed pulse")
    if changes != sorted(set(changes)):
        raise ValueError("edits must be strictly increasing")

    # An edit at offset d separates lengths d and d+1. Only the first
    # such boundary between the requested lengths uses their shared state.
    starts = [0, *(i - cut + 1 for i in changes)]
    ends = [*(i - cut for i in changes), LIMIT]
    lo, hi = sorted((left, right))
    return {
        "status": "changed" if changes else "no-op",
        "intervals": [[a, b] for a, b in zip(starts, ends, strict=True)],
        "representatives": starts[1:-1],
        "first": next((i for i in changes if lo <= i - cut < hi), None),
    }


def unique_fields(items: list[tuple[str, object]]) -> dict:
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON key")
    return dict(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("left", type=int)
    parser.add_argument("right", type=int)
    args = parser.parse_args()
    try:
        data = json.load(sys.stdin, object_pairs_hook=unique_fields)
        print(json.dumps(compare(data, args.left, args.right)))
    except ValueError as exc:
        parser.exit(4, f"invalid record or length: {exc}\n")
