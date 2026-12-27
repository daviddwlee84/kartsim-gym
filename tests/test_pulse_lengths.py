"""Synthetic pulse records only. No engine, policy or archive imports."""

import json
import runpy
import unittest
from itertools import combinations_with_replacement
from pathlib import Path

tools = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/pulse_lengths.py"))
compare = tools["compare"]
unique_fields = tools["unique_fields"]


class PulseLengths(unittest.TestCase):
    def test_miss_and_noop(self):
        for cut, status in [("miss", "miss"), (0, "no-op")]:
            result = compare({"cut": cut, "decisions": 5, "changes": []}, 0, 16)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["intervals"], [[0, 16]])
            self.assertEqual(result["representatives"], [])
            self.assertIsNone(result["first"])

    def test_terminal_command_counts(self):
        data = {"cut": 5, "decisions": 8, "changes": [7]}
        result = compare(data, 3, 2)
        self.assertEqual(result["intervals"], [[0, 2], [3, 16]])
        self.assertEqual(result["representatives"], [])
        self.assertEqual(result["first"], 7)
        self.assertIsNone(compare(data, 3, 16)["first"])
        last = {"cut": 9, "decisions": 10, "changes": [9]}
        self.assertEqual(compare(last, 0, 1)["first"], 9)
        self.assertIsNone(compare(last, 1, 16)["first"])

    def test_sparse(self):
        data = {"cut": 20, "decisions": 40, "changes": [20, 28, 35]}
        result = compare(data, 8, 16)
        self.assertEqual(result["intervals"], [[0, 0], [1, 8], [9, 15], [16, 16]])
        self.assertEqual(result["representatives"], [1, 9])
        self.assertEqual(result["first"], 28)
        self.assertIsNone(compare(data, 1, 8)["first"])

    def test_all_lengths_against_direct_synthetic_sequences(self):
        for edits in ([0, 7, 8, 15], list(range(16)), [2, 6], []):
            data = {"cut": 0, "decisions": 16, "changes": edits}
            tapes = [[i in edits and i >= n for i in range(16)] for n in range(17)]
            groups = compare(data, 0, 16)
            reps = []
            for start, end in groups["intervals"]:
                self.assertEqual(
                    [i for i, t in enumerate(tapes) if t == tapes[start]],
                    list(range(start, end + 1)),
                )
                if start and end < 16:
                    reps.append(start)
            self.assertEqual(len(groups["intervals"]), len(edits) + 1)
            self.assertEqual(groups["representatives"], reps)
            self.assertEqual(len(reps), max(0, len(edits) - 1))
            for a, b in combinations_with_replacement(range(17), 2):
                first = next((i for i in range(16) if tapes[a][i] != tapes[b][i]), None)
                self.assertEqual(compare(data, a, b)["first"], first)
                self.assertEqual(compare(data, b, a)["first"], first)

    def test_bad_evidence(self):
        data = {"cut": 1, "decisions": 18, "changes": [1]}
        for key in data:
            with self.assertRaises(ValueError):
                compare({k: v for k, v in data.items() if k != key}, 0, 16)
        for field, values in {
            "cut": [None, True, -1, 18, "miss", 1.0],
            "decisions": [False, None, 0, 1, 2.0],
            "changes": [None, False, [True], [1.0], [0], [17], [1, 1], [2, 1], "1"],
        }.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    compare({**data, field: value}, 0, 16)
        with self.assertRaises(ValueError):
            compare({"cut": 0, "decisions": 2, "changes": [2]}, 0, 16)
        with self.assertRaises(ValueError):
            json.loads('{"cut":0,"cut":1}', object_pairs_hook=unique_fields)
        for n in (-1, 17, True):
            with self.assertRaises(ValueError):
                compare(data, n, 16)


if __name__ == "__main__":
    unittest.main()
