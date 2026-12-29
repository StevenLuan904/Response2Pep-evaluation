"""Paired comparisons and multiple testing using only the standard library.

Supply one difference per independent paired unit. Repeated observations
within one unit should be aggregated before using these routines. Inputs are
converted to Python floats. Zeros and ties use equality at that precision.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Set
from itertools import groupby
from numbers import Real
from statistics import mean

__all__ = [
    "paired_differences",
    "exact_wilcoxon",
    "bootstrap_ci",
    "benjamini_hochberg",
]


def _number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, excluding booleans")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the finite float range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _sample(values: Iterable[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes, bytearray, Mapping, Set)):
        raise TypeError(f"{name} must be an ordered iterable of numbers")
    try:
        items = iter(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be an ordered iterable of numbers") from exc
    result = [_number(x, f"{name}[{i}]") for i, x in enumerate(items)]
    if not result:
        raise ValueError(f"{name} must contain at least one value")
    return result


def paired_differences(left: Iterable[float], right: Iterable[float]) -> list[float]:
    """Return left minus right for equally long, positionally aligned samples."""
    x = _sample(left, "left")
    y = _sample(right, "right")
    if len(x) != len(y):
        raise ValueError(
            f"paired samples have different lengths ({len(x)} and {len(y)})"
        )
    return [_number(a - b, f"difference[{i}]") for i, (a, b) in enumerate(zip(x, y))]


def exact_wilcoxon(differences: Iterable[float]) -> float:
    """Return the two-sided exact Wilcoxon signed-rank p-value.

    Under the null, conditional on the magnitudes, nonzero signs are assumed
    independent and equiprobable. Drop zeros, assign tied magnitudes their
    midrank, and count both inclusive tails. An all-zero sample returns 1.
    The dynamic program is intended for small paired samples.
    """
    values = _sample(differences, "differences")
    ordered = sorted((x for x in values if x != 0), key=abs)

    # Double the ranks so even a half-integer midrank is exact.
    ranks = []
    positive = 0
    for _, group in groupby(ordered, key=abs):
        ties = list(group)
        rank = 2 * len(ranks) + len(ties) + 1
        ranks.extend([rank] * len(ties))
        positive += rank * sum(x > 0 for x in ties)

    negative = sum(ranks) - positive
    if positive == negative:
        return 1.0
    tail = min(positive, negative)

    # counts[s] counts subsets of the processed ranks with sum s. Descending
    # updates use each observation once, including each member of a tie.
    counts = [1] + [0] * tail
    reachable = 0
    for rank in ranks:
        reachable = min(tail, reachable + rank)
        for s in range(reachable, rank - 1, -1):
            counts[s] += counts[s - rank]
    return 2 * sum(counts) / (1 << len(ranks))


def _quantile(ordered: list[float], probability: float) -> float:
    index = (len(ordered) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    weight = index - lower
    a, b = ordered[lower], ordered[upper]
    if a == b:
        return a
    # The difference b - a can overflow for opposite signs.
    if a < 0 < b:
        return (1 - weight) * a + weight * b
    return a + weight * (b - a)


def bootstrap_ci(
    differences: Iterable[float],
    *,
    draws: int = 10_000,
    seed: int = 2027,
    level: float = 0.95,
) -> tuple[float, float]:
    """Return an equal-tailed percentile interval for the mean difference.

    Resample n paired differences with replacement in each of the draws.
    Use a local random.Random(seed) and linearly interpolate the sorted means
    at zero-based indices (draws - 1) * p. A constant sample, including a
    singleton, gives a point interval that conveys no sampling variability.
    """
    values = _sample(differences, "differences")
    for name, value in (("draws", draws), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer, excluding booleans")
    if draws < 2:
        raise ValueError("draws must be at least 2")
    level = _number(level, "level")
    if not 0 < level < 1:
        raise ValueError("level must lie strictly between 0 and 1")

    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
    tail = (1 - level) / 2
    return _quantile(means, tail), _quantile(means, 1 - tail)


def benjamini_hochberg(p_values: Iterable[float]) -> list[float]:
    """Adjust a nonempty family of p-values, returning the original test order."""
    values = _sample(p_values, "p_values")
    for i, p in enumerate(values):
        if not 0 <= p <= 1:
            raise ValueError(f"p_values[{i}] must lie in [0, 1]")
    m = len(values)
    order = sorted(range(m), key=values.__getitem__)
    adjusted = [0.0] * m
    minimum = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        minimum = min(minimum, m * values[i] / rank)
        adjusted[i] = minimum
    return adjusted
