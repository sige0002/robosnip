"""Check batched RGB samples and robot columns against independent sequential reads."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from multiclock import MS, evaluate, sources
from pixels import SIZE
from reproduce import ROOT

from robosnip.svo import DroidClips


def check(job):
    root, pins, hashes, stream = job
    streams, valid, pairs = sources(root, pins, False)
    _, plan = evaluate(streams, valid, 50 * MS)
    directory = root / pins["id"]
    clips = DroidClips(directory, size=SIZE)
    assert not clips.omitted_cameras
    assert clips.plan == plan
    frames = {s: json.loads((hashes / f"{pins['id']}-{s}.json").read_text()) for s in clips.cameras}
    seen = set()
    total = 0
    commands = 0
    with h5py.File(directory / "trajectory.h5") as f:
        data = {
            g: {
                k: col[:]
                for k, col in f[g].items()
                if isinstance(col, h5py.Dataset) and col.dtype.kind in "biuf"
            }
            for g in ("action", "observation/robot_state")
        }
    step = max(len(clips), 1) if stream else 32
    for first in range(0, len(clips), step):
        indices = range(first, min(first + step, len(clips)))
        items = iter(clips) if stream else clips.__getitems__(indices)
        for i, clip in zip(indices, items, strict=True):
            window = plan.windows[i]
            rows = clip["rows"]
            assert tuple(rows) == window.rows and clip["peak_ns"] == window.peak_ns
            dense = clips.between(i)
            assert valid[dense["rows"]].all()
            commands += len(dense["rows"])
            np.testing.assert_array_equal(dense["rows"][dense["sample_offsets"]], rows)
            for key, values in data.items():
                assert set(clip[key]) == set(values)
                for name, table in values.items():
                    np.testing.assert_array_equal(clip[key][name], table[rows])
                    np.testing.assert_array_equal(dense[key][name], table[dense["rows"]])
            for key, clock in streams.items():
                np.testing.assert_array_equal(clip["clocks_ns"][key], clock[rows])
            for serial, images in clip["rgb"].items():
                assert images.shape == (8, SIZE[1], SIZE[0], 3) and images.dtype == np.uint8
                for step, (row, image) in enumerate(zip(rows, images, strict=True)):
                    sample = pairs[serial][int(row)]
                    assert clip["sample_ids"][serial][step] == sample
                    assert hashlib.sha256(image.tobytes()).hexdigest() == frames[serial][sample]
                    seen.add((serial, sample))
                    total += 1
    return dict(
        id=pins["id"],
        clips=len(clips),
        rgb_reads=total,
        distinct_images=len(seen),
        frame_rows=len(clips) * 8,
        command_rows=commands,
        source_frames=sum(len(t) for t in frames.values()),
    )


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("hashes", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stream", action="store_true")
    args = p.parse_args()
    pins = json.loads((ROOT / "multiview.json").read_text())
    writer = None
    jobs = [(args.cache, g, args.hashes, args.stream) for g in pins]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(check, jobs):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
