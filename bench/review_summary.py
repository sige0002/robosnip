"""Produce a per-dataset evidence table from recovery.py review JSON files."""

import argparse
import csv
import json
import sys
from pathlib import Path

from boundaries import pins

COLUMNS = [
    "dataset",
    "v3",
    "v2_1",
    "episodes",
    "assignments",
    "original_findings",
    "verified",
    "frames",
    "matching_rgb",
    "remaining_findings",
    "review_bytes",
    "review_requests",
]


def measure(pin, result):
    for src, revision in [("source", "revision"), ("reference", "compare_v2")]:
        if (result[src]["dataset"], result[src]["revision"]) != (pin["repo"], pin[revision]):
            raise ValueError(f"Unexpected revision for {pin['repo']}")
    changes = result["verified_changes"]
    pairs = {(c["episode"], c["camera"]) for c in changes}
    if len(pairs) != len(changes):
        raise ValueError("Duplicate proposed change")
    frames = sum(c["comparison"]["compared"] for c in changes)
    if frames != result["compared_frames"]:
        raise ValueError("Frame totals disagree")
    matched = sum(c["comparison"]["equal_rgb"] for c in changes)
    return [
        pin["repo"],
        pin["revision"],
        pin["compare_v2"],
        result["total_episodes"],
        result["total_episodes"] * len(result["cameras"]),
        result["original_findings"],
        len(pairs),
        frames,
        matched,
        len(result["findings"]),
        sum(result[k]["received_bytes"] for k in ("source", "reference")),
        sum(result[k]["requests"] for k in ("source", "reference")),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="output directory from recovery.py --all-known")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    for pin in pins():
        if pin["suite"] == "known":
            path = args.reports / (pin["repo"].split("/")[1] + ".json")
            writer.writerow(measure(pin, json.loads(path.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
