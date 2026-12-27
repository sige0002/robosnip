"""Exploratory check of dependence on the target step and allowed error."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from multiclock import MS, sources
from reproduce import ROOT
from sensitivity import intervals

from robosnip.windows import plan_clips

STEPS = [125, 167, 200, 250, 267, 333, 500]
LIMITS = range(30, 61)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    metrics = defaultdict(list)
    for g in json.loads((ROOT / "multiview.json").read_text()):
        streams, valid, _ = sources(args.cache, g, False)
        for step in STEPS:
            data = list(intervals(streams, valid, step=step * MS))
            metrics[step].extend(v for _, v, _, _ in data)
            plan = plan_clips(
                streams, count=8, step_ns=step * MS, tolerance_ns=max(LIMITS) * MS, valid=valid
            )
            assert {w.rows[0]: w.peak_ns for w in plan.windows} == {
                i: v["joint"] for i, v, _, _ in data if v["joint"] <= max(LIMITS) * MS
            }
    writer = None
    for step in STEPS:
        a = metrics[step]
        columns = {k: np.array([v[k] for v in a]) for k in a[0]}
        for limit in LIMITS:
            row = dict(
                step_ms=step,
                limit_ms=limit,
                eligible=len(a),
                **{k: int((v <= limit * MS).sum()) for k, v in columns.items()},
            )
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
