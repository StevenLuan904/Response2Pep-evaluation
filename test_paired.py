"""Synthetic checks for paired.py. Run with python -m unittest -v test_paired."""

import itertools
import math
import random
import sys
import unittest

from paired import benjamini_hochberg, bootstrap_ci, exact_wilcoxon, paired_differences


def _enumerated_p(sample):
    """Independent small-sample reference using absolute signed sums."""
    nonzero = [x for x in sample if x]
    ranks = []
    for x in nonzero:
        below = sum(abs(y) < abs(x) for y in nonzero)
        tied = sum(abs(y) == abs(x) for y in nonzero)
        ranks.append(below + (1 + tied) / 2)
    observed = abs(sum(math.copysign(r, x) for r, x in zip(ranks, nonzero)))
    extreme = 0
    for signs in itertools.product((-1, 1), repeat=len(nonzero)):
        signed_sum = sum(s * r for s, r in zip(signs, ranks))
        extreme += abs(signed_sum) >= observed
    return extreme / 2 ** len(nonzero)


class SignedRankTests(unittest.TestCase):
    def test_all_positive_differences(self):
        self.assertEqual(exact_wilcoxon(range(1, 7)), 1 / 32)

    def test_zeros_and_ties(self):
        self.assertEqual(exact_wilcoxon([0, -0.0]), 1)
        self.assertEqual(exact_wilcoxon([0, 2, 0]), 1)
        self.assertEqual(exact_wilcoxon([-1, 1]), 1)
        self.assertEqual(exact_wilcoxon([1, 1, -1, 2, 0]), 0.5)
        self.assertEqual(exact_wilcoxon([-1, 1, 2, 3]), 0.375)

    def test_matches_exhaustive_enumeration(self):
        for magnitudes in ([0, 1, 2, 3], [2, 1, 1, 4, 4], [1, 1, 2, 1, 2, 2]):
            for signs in itertools.product((-1, 1), repeat=len(magnitudes)):
                sample = [x * s for x, s in zip(magnitudes, signs)]
                with self.subTest(sample=sample):
                    self.assertEqual(exact_wilcoxon(sample), _enumerated_p(sample))

    def test_large_sign_space(self):
        # Exactly two sign assignments of 2**50 put every rank on one side.
        self.assertEqual(exact_wilcoxon([-2] * 50), 2 ** -49)


class BootstrapTests(unittest.TestCase):
    def test_interpolated_percentiles(self):
        # Sorted resampled means are -2, -2, -2, -1, 1, 1, 3, 3.
        result = bootstrap_ci([-3, 0, 6], draws=8, seed=42, level=0.5)
        self.assertEqual(result, (-2.0, 1.5))

    def test_constant_and_singleton(self):
        for sample in ([4, 4, 4], [4], [sys.float_info.max]):
            self.assertEqual(bootstrap_ci(sample, draws=20), (sample[0], sample[0]))

    def test_local_reproducible_generator(self):
        sample = [-2.5, 1.75, 3, 4]
        state = random.getstate()
        result = bootstrap_ci(sample, draws=100)
        self.assertEqual(result, bootstrap_ci(iter(sample), draws=100, seed=2027))
        self.assertEqual(random.getstate(), state)

    def test_invalid_options(self):
        for options in (
            {"draws": True},
            {"draws": 2.5},
            {"seed": False},
            {"seed": None},
            {"level": True},
        ):
            with self.subTest(options=options), self.assertRaises(TypeError):
                bootstrap_ci([1, 2], **options)
        for options in (
            {"draws": 1},
            {"draws": 0},
            {"level": 0},
            {"level": 1},
            {"level": math.nan},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                bootstrap_ci([1, 2], **options)


class AdjustmentTests(unittest.TestCase):
    def test_input_order_and_reverse_cumulative_minimum(self):
        values = [0.04, 0.01, 0.2, 0.03]
        result = benjamini_hochberg(values)
        self.assertEqual(result, [0.16 / 3, 0.04, 0.2, 0.16 / 3])
        self.assertEqual(values, [0.04, 0.01, 0.2, 0.03])

    def test_ties_and_boundaries(self):
        self.assertEqual(benjamini_hochberg([1, 0.375, 0, 0.375]), [1, 0.5, 0, 0.5])
        self.assertEqual(benjamini_hochberg([0.7]), [0.7])
        for p in [-0.01, 1.01]:
            with self.assertRaisesRegex(ValueError, r"p_values\[1\]"):
                benjamini_hochberg([0.2, p])


class InputTests(unittest.TestCase):
    def test_paired_subtraction_and_length(self):
        self.assertEqual(paired_differences([1, 4], iter([2, 3])), [-1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "lengths"):
            paired_differences([1, 2], [1])
        with self.assertRaisesRegex(ValueError, "difference"):
            paired_differences([1e308], [-1e308])

    def test_empty_and_nonfinite(self):
        for function in (exact_wilcoxon, bootstrap_ci, benjamini_hochberg):
            for sample in ([], [math.inf], [-math.inf], [0.1, math.nan]):
                with self.subTest(function=function, sample=sample):
                    with self.assertRaises(ValueError):
                        function(sample)

    def test_invalid_types(self):
        for function in (exact_wilcoxon, bootstrap_ci, benjamini_hochberg):
            for sample in (None, 1, b"1", {1, 2}, [False], ["0.1"], [0.2, True]):
                with self.subTest(function=function, sample=sample):
                    with self.assertRaises(TypeError):
                        function(sample)


if __name__ == "__main__":
    unittest.main()
