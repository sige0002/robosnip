"""Replay logged and synthetic timestamps against ROS 2 and RoboSnip. See ROS.md."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from robosnip.timing import Observation, Selection, audit_timing
from robosnip.timing.inputs import read_trace
from robosnip.timing.mcap import read_mcap

HERE = Path(__file__).resolve().parent
IMAGE = "ros@sha256:87607f86c5b50042f4f0c966554e0e0b8ebf31b95834b7fd37855a81995be363"
MS = 1_000_000
CAMERAS = [
    f"/camera_{c}/color/image_raw/compressed" for c in ("high", "left_wrist", "low", "right_wrist")
]
STATE = "io_teleop/joint_states"
COUNTS = (
    "rows latest hold_latest ros joint unique_joint extra_repeat changed_valid "
    "hold_same_ids same_ids same_camera_ids newer_oldest narrower wider state_older state_newer"
).split()


def worker(args):
    script = HERE / "ros_filter.py"
    if args.ros_python:
        return [args.ros_python, str(script)]
    return [
        "docker",
        "run",
        "--pull",
        "never",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "--tmpfs",
        "/tmp:rw,nosuid,size=64m",
        "-i",
        args.image,
        "python3",
        "-c",
        script.read_text(encoding="utf-8"),
    ]


def recorded(root, pins):
    with (pins / "comparison.csv").open(newline="") as f:
        eligible = {r["file"] for r in csv.DictReader(f) if r["state"] == "checked"}
    for group in ("droid", "holdout", "dual"):
        for pin in json.loads((pins / f"{group}.json").read_text()):
            path = root / group / pin["file"]
            if path.name not in eligible:
                continue
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != pin["sha256"]:
                raise ValueError(f"Unexpected input bytes for {path}")
            if group == "dual":
                rows, samples, _ = read_mcap(
                    path, "io_teleop/joint_cmd", CAMERAS + [STATE], "nearest"
                )
            else:
                rows, samples, _ = read_trace(path)
            yield group, path.name, rows, samples


def synthetic():
    # Two 20 Hz cameras. Only B has a phase offset and occasional gaps.
    # A third 100 Hz stream optionally competes with delayed images.
    for mode, phase, gap in product(("pair", "arm", "buffered"), (0, 20), (0, 1, 3)):
        delay = 55 if mode == "buffered" else 5
        samples = []
        names = ["a", "b"]
        for i in range(200):
            for name, shift in (("a", 0), ("b", phase)):
                if name == "b" and 4 <= i % 10 < 4 + gap:
                    continue
                t = (50 * i + shift) * MS
                samples.append(Observation(0, name, str(i), t, t + delay * MS))
        if mode != "pair":
            names.append(STATE)
            for i in range(1000):
                t = 10 * i * MS
                samples.append(Observation(0, STATE, str(i), t, t + 5 * MS))
        rows = [
            Selection(0, j, (5 + 10 * j) * MS, name, None) for j in range(1000) for name in names
        ]
        yield "synthetic", f"{mode}_phase{phase}_gap{gap}", rows, samples


def emissions(proc, width, names, samples, reverse_ties):
    # All events at the same receive time have been pushed before we query a tick.
    order = {name: i for i, name in enumerate(sorted(names, reverse=reverse_ties))}
    events = sorted(samples, key=lambda s: (s.available_ns, order[s.stream], s.sample_id))
    payload = [(names.index(s.stream), s.capture_ns) for s in events]
    print(json.dumps([width, len(names), payload]), file=proc.stdin, flush=True)
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("The ROS filter exited without a result")
    for index, chosen in json.loads(line):
        group = [events[i] for i in chosen]
        assert [s.stream for s in group] == names
        assert max(chosen) == index
        assert max(s.capture_ns for s in group) - min(s.capture_ns for s in group) <= width
        yield events[index].available_ns, group


def accumulate(proc, width, rows, samples, totals, reverse_ties):
    # Age is applied after selection. An older bundle cannot fix an age rejection.
    # A complete joint proposal maximizes the oldest capture at the requested span.
    report = audit_timing(rows, samples, max_skew_ns=width)
    names = sorted({s.stream for s in samples})
    n = len(names)
    callbacks = iter(emissions(proc, width, names, samples, reverse_ties))
    pending = next(callbacks, None)
    current = None
    last_ok = last_ids = None
    previous = None
    seen = set()
    for i, row in enumerate(report.rows):
        t = row["decision_ns"]
        while pending and pending[0] <= t:
            current = pending[1]
            pending = next(callbacks, None)
        block = report.choices[i * n : (i + 1) * n]
        if row["latest_fits"]:
            last_ok = t - row["latest_age_ns"]
            last_ids = tuple(s["latest_id"] for s in block)
        joint = None
        if row["proposal"] == "complete":
            joint = tuple(s["suggested_id"] for s in block)
            assert [s["stream"] for s in block] == names
        if current:
            stamps = [s.capture_ns for s in current]
            ros_age = t - min(stamps)
            ros_width = max(stamps) - min(stamps)
        for age, count in totals.items():
            count["rows"] += 1
            latest = row["latest_fits"] and row["latest_age_ns"] <= age
            count["latest"] += latest
            held = last_ok is not None and t - last_ok <= age
            count["hold_latest"] += held
            count["hold_same_ids"] += held and last_ids == joint
            accepted = joint is not None and row["suggested_age_ns"] <= age
            assert not held or accepted
            if accepted:
                count["joint"] += 1
                count["unique_joint"] += joint not in seen
                count["extra_repeat"] += not latest and joint == previous
                count["changed_valid"] += latest and any(
                    s["latest_id"] != s["suggested_id"] for s in block
                )
            if current and ros_age <= age:
                assert accepted and ros_age >= row["suggested_age_ns"]
                count["ros"] += 1
                count["same_ids"] += tuple(s.sample_id for s in current) == joint
                count["same_camera_ids"] += all(
                    s.sample_id == key
                    for s, key in zip(current, joint, strict=True)
                    if s.stream != STATE
                )
                delta = ros_age - row["suggested_age_ns"]
                count["newer_oldest"] += delta > 0
                count["oldest_ns"] += delta
                count["max_oldest_ns"] = max(count["max_oldest_ns"], delta)
                count["narrower"] += ros_width > row["suggested_skew_ns"]
                count["wider"] += ros_width < row["suggested_skew_ns"]
                count["span_ns"] += ros_width - row["suggested_skew_ns"]
                for s, choice in zip(current, block, strict=True):
                    key = "state" if s.stream == STATE else "camera"
                    # Positive delta means the joint rule used an older reading.
                    cost = s.capture_ns - choice["suggested_capture_ns"]
                    if s.stream == STATE:
                        count["state_older"] += cost > 0
                        count["state_newer"] += cost < 0
                    count[key + "_ns"] += cost
                    count[key + "_n"] += 1
        previous = joint
        if joint:
            seen.add(joint)


def describe(group, setting, age, width, count):
    def mean(field, denominator="ros"):
        if count[denominator]:
            return round(count[field] / count[denominator] / MS, 6)
        return ""

    return {
        "group": group,
        "setting": setting,
        "age_ms": age // MS,
        "span_ms": width // MS,
        **{k: count[k] for k in COUNTS},
        "mean_oldest_gain_ms": mean("oldest_ns"),
        "max_oldest_gain_ms": count["max_oldest_ns"] / MS if count["ros"] else "",
        "mean_span_gain_ms": mean("span_ns"),
        "mean_camera_cost_ms": mean("camera_ns", "camera_n"),
        "mean_state_cost_ms": mean("state_ns", "state_n"),
    }


def run(args, proc):
    totals = defaultdict(Counter)
    if not args.synthetic_only:
        with (args.pins / "sensitivity.csv").open(newline="") as f:
            controls = {
                (r["file"], int(r["span"]), int(r["age"])): tuple(
                    int(r[k]) for k in ("n", "latest", "joint")
                )
                for r in csv.DictReader(f)
            }
        for group, filename, rows, samples in recorded(args.root, args.pins):
            primary = 40 if group == "dual" else 20
            for span in (10, 20, 40, 80) if args.sweep else (primary,):
                batch = {age * MS: Counter() for age in ((100, 160, 250) if args.sweep else (160,))}
                accumulate(proc, span * MS, rows, samples, batch, args.reverse_ties)
                for age, count in batch.items():
                    actual = tuple(count[k] for k in ("rows", "latest", "joint"))
                    if actual != controls[(filename, span, age // MS)]:
                        raise ValueError(f"Timing comparison differs on {filename}")
                    all_files = totals[group, "all", age, span * MS]
                    peak = max(all_files["max_oldest_ns"], count["max_oldest_ns"])
                    all_files.update(count)
                    all_files["max_oldest_ns"] = peak
                    if group == "dual":
                        totals[group, filename, age, span * MS].update(count)
    for group, name, rows, samples in synthetic():
        batch = {age * MS: Counter() for age in (100, 160, 250)}
        accumulate(proc, 40 * MS, rows, samples, batch, args.reverse_ties)
        for age, count in batch.items():
            totals[group, name, age, 40 * MS].update(count)
    return [describe(*key, value) for key, value in sorted(totals.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", help="Cache populated by compare.py")
    parser.add_argument("--out", type=Path, required=True, help="New CSV path")
    parser.add_argument("--pins", type=Path, default=HERE)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--sweep", action="store_true", help="Vary age and span on recorded traces")
    parser.add_argument(
        "--reverse-ties",
        action="store_true",
        help="Feed simultaneous streams in reverse name order",
    )
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--image", default=IMAGE, help="Local Docker image for ROS")
    backend.add_argument("--ros-python", help="Python executable in a sourced ROS 2 environment")
    args = parser.parse_args()
    if not args.synthetic_only and not args.root:
        parser.error("provide the cache root or --synthetic-only")
    if not __debug__:
        parser.error("run with Python assertions enabled")
    if args.out.exists():
        parser.error("choose a new CSV path")
    with subprocess.Popen(
        worker(args), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        stats = run(args, proc)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ROS filter failed")
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)


if __name__ == "__main__":
    main()
