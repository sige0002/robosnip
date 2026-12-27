"""Build the offline timing report from a small timestamp-only replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from robosnip.timing import audit_timing
from robosnip.timing.inputs import read_trace
from robosnip.timing.mcap import read_mcap
from robosnip.timing.view import write_view

SAMPLE = Path(__file__).parent / "dual_sample"


def generate(raw, dest):
    pins = json.loads((SAMPLE.parent / "dual.json").read_text())
    pin = next(p for p in pins if p["file"] == "251110_173213.mcap")
    if hashlib.sha256(raw.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError(f"Expected {pin['source']}")
    names = {
        f"/camera_{c}/color/image_raw/compressed": c
        for c in ("high", "low", "left_wrist", "right_wrist")
    }
    names["io_teleop/joint_states"] = "arm_state"
    decisions, obs, _ = read_mcap(raw, "io_teleop/joint_cmd", list(names), "latest")
    decisions = [r for r in decisions if r.frame_index < 200]
    last = max(r.decision_ns for r in decisions)
    obs = [s for s in obs if s.available_ns <= last]
    start = min([r.decision_ns for r in decisions] + [s.capture_ns for s in obs])
    selections = [
        replace(r, stream=names[r.stream], decision_ns=r.decision_ns - start) for r in decisions
    ]
    samples = [
        replace(
            s,
            stream=names[s.stream],
            capture_ns=s.capture_ns - start,
            available_ns=s.available_ns - start,
        )
        for s in obs
    ]
    dest.mkdir(parents=True, exist_ok=False)
    for name, items in [("selections", selections), ("observations", samples)]:
        with (dest / f"{name}.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(items[0])), lineterminator="\n")
            w.writeheader()
            w.writerows(asdict(s) for s in items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path, help="regenerate example CSVs from the specified MCAP")
    p.add_argument("out", type=Path, help="HTML path or a new directory with --extract")
    args = p.parse_args()
    if args.extract:
        generate(args.extract, args.out)
        return
    selections, obs, _ = read_trace(SAMPLE / "selections.csv", SAMPLE / "observations.csv")
    run = audit_timing(
        selections, obs, max_skew_ns=40_000_000, max_age_ns=160_000_000, keep_valid=True
    )
    run.summary["source"] = {"kind": "dual_example"}
    write_view(args.out, run)
    print(run.summary)


if __name__ == "__main__":
    main()
