"""Measure decode reuse on a small pinned DROID episode, after indexing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from reproduce import ROOT, cache

from robosnip.svo import DroidClips
from robosnip.svo.snapshots import decode_selected


def buffered(clips):
    """Control that decodes and retains every frame before returning any clips."""
    bank = {}
    for name, recording in clips._sources.items():
        frames = decode_selected(recording, range(len(recording.frames)))
        bank[name] = {i: clips._rgb(frame) for i, frame in frames}
    for w in clips.plan.windows:
        result = clips._result(w)
        for serial, ids in result["sample_ids"].items():
            result["rgb"][serial] = np.stack([bank[serial][i] for i in ids])
        yield result


def batches(clips, ids):
    for start in range(0, len(ids), 8):
        yield from clips.__getitems__(ids[start : start + 8])


def signature(rows):
    sha = hashlib.sha256()
    for r in rows:
        sha.update(r["rows"].tobytes())
        for key in sorted(r["rgb"]):
            sha.update(r["rgb"][key])
        for key in ("action", "observation/robot_state"):
            for v in sorted(r[key]):
                sha.update(r[key][v])
    return sha.hexdigest()


def usage(clips, mode):
    """Count decoder inputs implied by restart spans and selected RGB conversions."""
    counts = Counter()
    n = len(clips)
    for key, recording in clips._sources.items():
        groups = []
        for f in recording.frames:
            if f.restart:
                begin = f.index
            groups.append(begin)
        ids = [[int(i) for i in clips.sample_ids(j)[key]] for j in range(n)]
        if mode == "buffered":
            counts["decodes"] += len(groups)
            counts["conversions"] += len(groups)
            continue
        size = {"stream": n, "batches": 8, "single": 1}[mode]
        for start in range(0, n, size):
            end = {}
            selected = {i for one in ids[start : start + size] for i in one}
            for i in selected:
                end[groups[i]] = max(end.get(groups[i], i), i)
            counts["decodes"] += sum(v - k + 1 for k, v in end.items())
            counts["conversions"] += len(selected)
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--id", default="001")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    pins = next(
        row for row in json.loads((ROOT / "multiview.json").read_text()) if row["id"] == args.id
    )
    folder = args.cache / args.id
    for pin in [pins["trajectory"], *pins["cameras"]]:
        cache(folder, pin, args.download)
    started = perf_counter()
    clips = DroidClips(folder)
    elapsed = perf_counter() - started
    print(f"{len(clips)} starts, index {elapsed:.6f} s", file=sys.stderr)
    if not len(clips):
        raise ValueError("no eligible clips")
    if not args.repeats:
        return
    ids = range(len(clips))
    methods = dict(
        single=lambda: (clips[i] for i in ids),
        batches=lambda: batches(clips, ids),
        stream=lambda: iter(clips),
        buffered=lambda: buffered(clips),
    )
    witness = signature(methods["stream"]())
    writer = None
    rng = random.Random(11229)
    for repeat in range(args.repeats):
        for key in rng.sample(list(methods), len(methods)):
            start = perf_counter()
            sha = signature(methods[key]())
            seconds = perf_counter() - start
            if sha != witness:
                raise ValueError("RGB or robot data mismatch")
            row = dict(
                id=args.id,
                repeat=repeat,
                method=key,
                clips=len(clips),
                seconds=round(seconds, 6),
                **usage(clips, key),
                sha256=sha,
            )
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
