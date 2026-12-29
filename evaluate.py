"""Report paired contrasts or retrieval summaries from aggregate CSV records."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean

from paired import benjamini_hochberg, bootstrap_ci, exact_wilcoxon


def read_rows(path, columns):
    """Load a strict CSV. Preserve identifiers, including leading zeros."""
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        table = csv.DictReader(source)
        if sorted(table.fieldnames or []) != sorted(columns):
            raise ValueError(f"expected headers {columns}")
        rows = []
        for row in table:
            if None in row or any(v is None or not v.strip() for v in row.values()):
                raise ValueError(f"incomplete row or extra column at line {table.line_num}")
            rows.append({k: v.strip() for k, v in row.items()})
    if not rows:
        raise ValueError("no data rows")
    return rows


def paired_summary(path, *, draws=10000, seed=2027):
    """Use one row per independent unit and contrast. Positive means larger."""
    rows = read_rows(path, ["family", "contrast", "unit", "estimate", "reference"])
    groups = defaultdict(dict)
    for row in rows:
        key = row["family"], row["contrast"]
        unit = row["unit"]
        if unit in groups[key]:
            raise ValueError(f"unit {unit} repeated in {key}")
        # Subtract at input precision to preserve ties in decimal source data.
        a, b = Decimal(row["estimate"]), Decimal(row["reference"])
        if not (a.is_finite() and b.is_finite()):
            raise ValueError("measurements must be finite")
        groups[key][unit] = float(a - b)

    reports = []
    families = defaultdict(list)
    for (family, contrast), table in sorted(groups.items()):
        differences = [table[u] for u in sorted(table)]
        lower, upper = bootstrap_ci(differences, draws=draws, seed=seed)
        report = dict(family=family, contrast=contrast, units=len(table),
                      positive=sum(x > 0 for x in differences),
                      negative=sum(x < 0 for x in differences),
                      tied=differences.count(0), mean_delta=mean(differences),
                      ci95=[lower, upper], p=exact_wilcoxon(differences))
        reports.append(report)
        families[family].append(report)
    for group in families.values():
        adjusted = benjamini_hochberg(row["p"] for row in group)
        for row, q in zip(group, adjusted):
            row["q"] = q
            row["family_size"] = len(group)
    return dict(draws=draws, seed=seed, comparisons=reports)


def tied_rank(first, last):
    """Return expected top-k credit and reciprocal rank for inclusive tie bounds."""
    if type(first) is not int or type(last) is not int or not 1 <= first <= last:
        raise ValueError("rank bounds must be integers with 1 <= first <= last")
    size = last - first + 1
    result = {f"top{k}": max(0, min(k, last) - first + 1) / size for k in (1, 3, 5)}
    result["mrr"] = math.fsum(1.0 / r for r in range(first, last + 1)) / size
    return result


def retrieval_summary(path):
    """A query contributes once. Normalize by the number of queries in its group."""
    rows = read_rows(path, ["group", "query", "first", "last"])
    groups = defaultdict(dict)
    for row in rows:
        subset, query = row["group"], row["query"]
        if query in groups[subset]:
            raise ValueError(f"duplicate query {query} in {subset}")
        groups[subset][query] = tied_rank(int(row["first"]), int(row["last"]))
    reports = []
    for subset, table in sorted(groups.items()):
        values = {k: mean(d[k] for d in table.values()) for k in ("top1", "top3", "top5", "mrr")}
        reports.append(dict(group=subset, queries=len(table), **values))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    paired = commands.add_parser("paired", help="paired estimates grouped by testing family")
    paired.add_argument("file", type=Path)
    paired.add_argument("--seed", type=int, default=2027)
    paired.add_argument("--draws", type=int, default=10000)
    retrieval = commands.add_parser("retrieval", help="top-k and reciprocal rank from known ranks")
    retrieval.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "paired":
            report = paired_summary(args.file, seed=args.seed, draws=args.draws)
        else:
            report = retrieval_summary(args.file)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, InvalidOperation, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
