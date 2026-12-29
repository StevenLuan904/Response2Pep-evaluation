"""Synthetic checks for the CSV examples and command-line reports."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from evaluate import tied_rank


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-B", "-S", "evaluate.py", *args],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
    )


class ExampleTests(unittest.TestCase):
    def test_paired_families(self):
        result = run_cli("paired", "example_pairs.csv", "--draws", "128", "--seed", "7")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["draws"], report["seed"]), (128, 7))
        x, y, other = report["comparisons"]
        self.assertEqual(
            [(r["family"], r["contrast"], r["family_size"]) for r in (x, y, other)],
            [("A", "X", 2), ("A", "Y", 2), ("B", "X", 1)],
        )
        self.assertEqual((y["units"], y["positive"], y["negative"], y["tied"]), (5, 2, 2, 1))
        self.assertAlmostEqual(x["mean_delta"], 0.2)
        self.assertEqual(other["ci95"], [-0.1, -0.1])
        # Five same-sign differences give p = 2/32 in each X contrast.
        self.assertEqual((x["p"], x["q"]), (1 / 16, 1 / 8))
        self.assertEqual((y["p"], y["q"]), (1, 1))
        self.assertEqual((other["p"], other["q"]), (1 / 16, 1 / 16))

    def test_retrieval_groups(self):
        result = run_cli("retrieval", "example_ranks.csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        a, b = json.loads(result.stdout)
        self.assertEqual((a["group"], a["queries"]), ("A", 3))
        self.assertEqual((b["group"], b["queries"]), ("B", 2))
        self.assertAlmostEqual(a["top1"], 1 / 6)
        self.assertAlmostEqual(a["top3"], 4 / 9)
        self.assertAlmostEqual(a["top5"], 2 / 3)
        self.assertAlmostEqual(a["mrr"], 53 / 135)
        self.assertAlmostEqual(b["top5"], 3 / 4)
        self.assertAlmostEqual(b["mrr"], 71 / 120)

    def test_duplicate_identifiers(self):
        cases = [
            ("paired", "family,contrast,unit,estimate,reference\nA,X,u1,2,1\nA,X,u1,3,1\n",
             "unit u1 repeated"),
            ("retrieval", "group,query,first,last\nA,q1,1,2\nA,q1,3,3\n",
             "duplicate query q1"),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "duplicate.csv"
            for command, data, message in cases:
                with self.subTest(command=command):
                    path.write_text(data, encoding="utf-8")
                    result = run_cli(command, path)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(message, result.stderr)
                    self.assertEqual(result.stdout, "")


class RankTests(unittest.TestCase):
    def test_tie_crossing_cutoffs(self):
        ranks = tied_rank(3, 6)
        self.assertEqual((ranks["top1"], ranks["top3"], ranks["top5"]), (0, 1 / 4, 3 / 4))
        self.assertAlmostEqual(ranks["mrr"], (1 / 3 + 1 / 4 + 1 / 5 + 1 / 6) / 4)

    def test_invalid_bounds(self):
        for bounds in [(0, 2), (3, 2), (True, 1), (1, 2.5)]:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                tied_rank(*bounds)


if __name__ == "__main__":
    unittest.main()
