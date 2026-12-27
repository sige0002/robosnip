"""Compare one late snapshot per camera to an independent sequential decode."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import h5py
import numpy as np
from independent import compact
from PIL import Image
from reproduce import ROOT, check

from robosnip.svo import take


def decode(packets):
    ctx = av.CodecContext.create("hevc", "r")
    ctx.thread_count = 1
    for packet in packets:
        yield from ctx.decode(av.Packet(packet))
    yield from ctx.decode(None)


def run(job):
    root, pin, h5pin = job
    src = root / "svo" / pin["file"]
    h5 = root / pin["cohort"] / pin["trajectory"]
    check(src, pin["sha256"])
    check(h5, h5pin["sha256"])
    serial = src.stem.split("-")[-1]
    times, packets = compact(src.read_bytes())
    ms = [t // 1_000_000 for t in times]
    with h5py.File(h5, "r") as f:
        base = f["observation/timestamp"]
        t = base["control/policy_start"][:].tolist()
        skip = base["skip_action"][:].tolist()
        stamps = base["cameras/" + serial + "_frame_received"][:].tolist()
        by_video, by_h5 = Counter(ms), Counter(stamps)
        active = [i for i, flag in enumerate(skip) if not flag]
        valid = [i for i in active if by_video[stamps[i]] == by_h5[stamps[i]] == 1]
        result = dict(
            file=pin["file"],
            frames=len(ms),
            active=len(active),
            valid=len(valid),
            row="",
            sample="",
            left_equal=0,
            right_equal=0,
            state_equal=0,
            action_equal=0,
            refused=0,
        )
        if valid:
            last = valid[-1]
            wanted = ms.index(stamps[last])
            state = f["observation/robot_state/joint_positions"][last]
            action = f["action/joint_position"][last]
    with tempfile.TemporaryDirectory(dir=root) as temp:
        dest = Path(temp) / "sample"
        # If a later active row lacks a match, demand an explicit refusal.
        bad = [i for i in active if i not in valid]
        if bad or not active:
            try:
                take(src, dest, trajectory=h5, rows=[bad[-1] if bad else 0])
            except ValueError as err:
                assert any(x in str(err) for x in ("is missing", "is ambiguous", "skip_action"))
                assert not dest.exists()
                result["refused"] = 1
            else:
                raise AssertionError("accepted a skipped or unmatched row")
        if not valid:
            return result
        take(src, dest, trajectory=h5, offsets_ms=[t[last] - t[0]])
        (row,) = json.loads((dest / "rows.json").read_text())["rows"]
        assert row["frame_index"] == last and row["request_minus_start_ms"] == 0
        assert np.array_equal(row["observation/robot_state"]["joint_positions"], state)
        assert np.array_equal(row["action"]["joint_position"], action)
        camera = row["cameras"][serial]
        assert int(camera["sample_id"]) == wanted and camera["svo_ns"] == times[wanted]
        pixels = None
        count = 0
        for i, decoded in enumerate(decode(packets)):
            if i == wanted:
                pixels = np.asarray(decoded.to_image())
            count += 1
        assert count == len(ms) and pixels is not None
        for eye, x in (("left", 0), ("right", 1280)):
            with Image.open(dest / camera[eye]) as img:
                assert np.array_equal(np.asarray(img), pixels[:, x : x + 1280]), (src.name, eye)
        result.update(
            row=last, sample=wanted, left_equal=1, right_equal=1, state_equal=1, action_equal=1
        )
        return result


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    pins = json.loads((ROOT / "pins.json").read_text())
    h5 = {
        pin["file"]: pin
        for group in ["droid", "holdout"]
        for pin in json.loads((ROOT.parent / "timing" / f"{group}.json").read_text())
    }
    jobs = [(args.cache, pin, h5[pin["trajectory"]]) for pin in pins]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, jobs))
    with args.out.open("x") as f:
        out = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(results)
    print(
        {
            k: sum(r[k] for r in results)
            for k in ("left_equal", "right_equal", "state_equal", "action_equal", "refused")
        }
    )


if __name__ == "__main__":
    main()
