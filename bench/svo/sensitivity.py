"""Score individual starts as the cadence tolerance changes. All times are ns."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from multiclock import COUNT, MS, STEP, sources
from reproduce import ROOT


def simple(times, targets):
    delta = np.abs(times[None, :, :] - targets[:, None, None])
    distances = delta.max(axis=2)
    x = np.arange(len(targets))
    nearest = np.argmin(delta, axis=1)
    single = distances[x[:, None], nearest]
    joint = np.argmin(distances, axis=1)
    total = np.argmin(delta.sum(axis=2), axis=1)
    return (
        dict(
            camera=int(single[:, 0].max()),
            policy=int(single[:, -1].max()),
            single_best=int(single.max(axis=0).min()),
            sum_abs=int(distances[x, total].max()),
            nearest_union=int(single.min(axis=1).max()),
            joint=int(distances[x, joint].max()),
        ),
        nearest[:, -1],
        joint,
    )


def intervals(streams, valid, step=STEP, count=COUNT):
    targets = np.arange(count) * step
    q = np.column_stack(list(streams.values()))
    for i in range(len(q)):
        if not valid[i]:
            continue
        end = i + 1
        while end < len(q) and valid[end] and np.all(q[end] > q[end - 1]):
            end += 1
        y = q[i:end] - q[i]
        if len(y) < count or y[-1].min() < targets[-1]:
            continue
        values, policy, joint = simple(y, targets)
        # Floor each absolute camera stamp to the resolution used by
        # frame_received, then recompute the choices. Score both clocks.
        ms = (q[i:end] // MS - q[i] // MS) * MS
        rough, pol_ms, best_ms = simple(ms, targets)
        assert np.array_equal(policy, pol_ms)
        values.update(
            policy_ms=rough["policy"],
            joint_ms=rough["joint"],
            ms_on_raw=int(abs(y[best_ms] - targets[:, None]).max()),
        )
        yield i, values, i + policy, i + joint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    writer = None
    for g in json.loads((ROOT / "multiview.json").read_text()):
        streams, valid, _ = sources(args.cache, g, False)
        for start, scores, _, _ in intervals(streams, valid):
            row = dict(id=g["id"], start=start, **scores)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
