"""Re-run the two header readers on fixed public revisions. No root dataset download."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from robosnip import audit

PINS = Path(__file__).with_name("pins.csv")


def pins():
    with PINS.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def source_metrics(report):
    source = report["source"]
    if any(path.startswith("data/") for path in source["files"]):
        raise ValueError("audit unexpectedly read training data")
    return {
        "bytes": source["received_bytes"],
        "mp4_bytes": sum(
            v["bytes"] for path, v in source["files"].items() if path.endswith(".mp4")
        ),
        "requests": source["requests"],
    }


def measure(pin, pyav, auto, lint=None):
    for report in (pyav, auto):
        source = report["source"]
        if (source["dataset"], source["revision"]) != (pin["repo"], pin["revision"]):
            raise ValueError("source pin mismatch")
    for key in ("total_episodes", "cameras", "findings", "excluded_episodes"):
        if pyav[key] != auto[key]:
            raise ValueError(f"{key} differs for {pin['repo']}")
    for left, right in zip(pyav["files"], auto["files"], strict=True):
        if {**right, "reader": "pyav"} != {**left, "reader": "pyav"}:
            raise ValueError(f"header disagreement in {left['path']}")
    episodes = auto["total_episodes"]
    spans = episodes * len(auto["cameras"])
    if lint and (episodes != lint["total_episodes"] or spans != lint["spans"]):
        raise ValueError("linter did not inspect the same episode-camera assignments")
    row = {
        "suite": pin["suite"],
        "repo": pin["repo"],
        "episodes": episodes,
        "spans": spans,
        "videos": len(auto["files"]),
        "sparse": sum(f["reader"] == "sparse" for f in auto["files"]),
        "flagged_episodes": len(auto["excluded_episodes"]),
        "findings": len(auto["findings"]),
        "candidates": sum("candidate" in f for f in auto["findings"]),
        "lint_v001_v002": len(lint["findings"]) if lint else "",
    }
    for name, report in (("pyav", pyav), ("auto", auto)):
        row.update({name + "_" + k: v for k, v in source_metrics(report).items()})
    return row


def check_lint(pin):
    from lerobot_lint.checks import check_video_alignment
    from lerobot_lint.findings import Report
    from lerobot_lint.loader import open_dataset

    # The V001 and V002 rules traverse all episodes. Skip unrelated row checks.
    view = open_dataset(pin["repo"], revision=pin["revision"], sample=0)
    report = Report(repo=pin["repo"])
    check_video_alignment(view, report)
    return {
        "total_episodes": len(view.episodes),
        "spans": sum(len(ep.video_spans) for ep in view.episodes),
        "findings": report.findings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "known", "community"], default="all")
    parser.add_argument("--repo", help="run only this owner/dataset")
    parser.add_argument("--lint", action="store_true", help="also run lerobot-dataset-lint")
    parser.add_argument("--out", type=Path, required=True, help="new CSV file")
    args = parser.parse_args()
    cohort = [
        p
        for p in pins()
        if (args.suite == "all" or p["suite"] == args.suite)
        and (args.repo is None or p["repo"] == args.repo)
    ]
    if not cohort:
        parser.error("no matching pin")
    with args.out.open("x", encoding="utf-8", newline="") as handle:
        for i, pin in enumerate(cohort):
            print(pin["repo"], file=sys.stderr, flush=True)
            pyav, auto = (
                audit(pin["repo"], revision=pin["revision"], headers=mode)
                for mode in ("pyav", "auto")
            )
            row = measure(pin, pyav, auto, check_lint(pin) if args.lint else None)
            if i == 0:
                writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            handle.flush()


if __name__ == "__main__":
    main()
