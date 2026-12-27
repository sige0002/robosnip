"""Plan shared action/video clips and compare to independent enumeration."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from independent import timeline, unique_pairs
from reproduce import ROOT, cache

from robosnip.windows import plan_clips

MS = 1_000_000
STEP = 250 * MS
COUNT = 8
TARGETS = np.arange(COUNT) * STEP


def sources(root, pins, download):
    row = root / pins["id"]
    traj = cache(row, pins["trajectory"], download)
    streams = {}
    pairs = {}
    with h5py.File(traj) as f:
        times = f["observation/timestamp"]
        valid = ~times["skip_action"][:]
        policy = times["control/policy_start"][:].astype(np.int64) * MS
        for pin in pins["cameras"]:
            path = cache(row, pin, download)
            serial = path.stem
            ns, _, _, _ = timeline(path.read_bytes(), serial)
            received = times["cameras/" + serial + "_frame_received"][:].tolist()
            mapping = unique_pairs(received, [v // MS for v in ns])
            pairs[serial] = mapping
            valid &= np.array([i in mapping for i in range(len(policy))])
            streams[serial] = np.array(
                [ns[mapping[i]] if i in mapping else 0 for i in range(len(policy))]
            )
    assert len(streams) == 3
    return dict(**streams, policy=policy), valid, pairs


def evaluate(streams, valid, tol):
    q = np.column_stack(list(streams.values()))
    totals = Counter(
        dict.fromkeys(
            (
                "eligible",
                "stride15",
                "stride4",
                "rounded15",
                "camera0",
                "camera1",
                "camera2",
                "policy",
                "single_best",
                "sum_abs",
                "midrange",
                "nearest_union",
                "joint",
            ),
            0,
        )
    )
    expected = {}
    for i in range(len(q)):
        if not valid[i]:
            continue
        end = i + 1
        while end < len(q) and valid[end] and np.all(q[end] > q[end - 1]):
            end += 1
        y = q[i:end] - q[i]
        if len(y) < COUNT or y[-1].min() < TARGETS[-1]:
            continue
        totals["eligible"] += 1
        # Try every row independently for each target. Within these
        # tolerances, step > 2 * tol, so valid intervals never overlap.
        assert STEP > 2 * tol
        dist = abs(y[None, :, :] - TARGETS[:, None, None])
        worst = dist.max(axis=2)
        picks = np.argmin(dist, axis=1)
        x = np.arange(COUNT)
        by_clock = worst[x[:, None], picks]
        for j, key in enumerate(("camera0", "camera1", "camera2", "policy")):
            totals[key] += int(by_clock[:, j].max() <= tol)
        totals["single_best"] += int(by_clock.max(axis=0).min() <= tol)
        totals["nearest_union"] += int(by_clock.min(axis=1).max() <= tol)
        for label, indices in {
            "stride15": x * 15,
            "stride4": x * 4,
            "rounded15": np.rint(x * 3.75).astype(int),
            "sum_abs": np.argmin(dist.sum(axis=2), axis=1),
            "midrange": np.argmin(
                abs((y.min(axis=1) + y.max(axis=1))[None, :] - 2 * TARGETS[:, None]), axis=1
            ),
        }.items():
            totals[label] += int(indices.max() < len(y) and worst[x, indices].max() <= tol)
        chosen = np.argmin(worst, axis=1)
        peak = int(worst[x, chosen].max())
        if peak <= tol:
            assert np.all(np.diff(chosen) > 0)
            totals["joint"] += 1
            expected[i] = (tuple(int(v) + i for v in chosen), peak)
    plan = plan_clips(streams, count=COUNT, step_ns=STEP, tolerance_ns=tol, valid=valid)
    assert {w.rows[0]: (w.rows, w.peak_ns) for w in plan.windows} == expected
    assert totals["eligible"] == len(plan.windows) + sum(
        v in ("timing", "distinct") for v in plan.excluded.values()
    )
    return totals, plan


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    writer = None
    for pins in json.loads((ROOT / "multiview.json").read_text()):
        streams, valid, _ = sources(args.cache, pins, args.download)
        for ms in [40, 50, 60]:
            count, _ = evaluate(streams, valid, ms * MS)
            row = dict(
                id=pins["id"],
                rows=len(valid),
                active_joined=int(valid.sum()),
                tolerance_ms=ms,
                **count,
            )
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
