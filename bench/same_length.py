"""Try the nearest different trial of matching length for every verified rollover."""

import argparse
import csv
import json
import sys
from pathlib import Path

from boundaries import pins

from robosnip.source import Source
from robosnip.witness import V2, _digest


def controls(pin, result, max_bytes):
    """Choose negative examples before comparing pixels. Include unmatched cases."""
    repo = pin["repo"]
    for key, field in (("source", "revision"), ("reference", "compare_v2")):
        r = result[key]
        if (r["dataset"], r["revision"]) != (repo, pin[field]):
            raise ValueError(f"Unexpected {key} revision for {repo}")
    with (
        Source(repo, pin["revision"], max_bytes) as current,
        Source(repo, pin["compare_v2"], max_bytes) as old,
    ):
        with old.open("meta/info.json") as f:
            meta = json.load(f)
        with old.open("meta/episodes.jsonl") as f:
            trials = [json.loads(line) for line in f if line.strip()]
        lengths = {x["episode_index"]: x["length"] for x in trials}
        if len(lengths) != len(trials) or len(trials) != meta["total_episodes"]:
            raise ValueError("Unexpected v2.1 episode list")
        for item in result["verified_changes"]:
            ep, camera = item["episode"], item["camera"]
            n = item["comparison"]["compared"]
            if lengths[ep] != n or item["comparison"]["equal_rgb"] != n:
                raise ValueError("Expected a positive control for this episode")
            eligible = [i for i, count in lengths.items() if count == n and i != ep]
            row = [repo, ep, camera, n, len(eligible)]
            if not eligible:
                yield [*row, "", ""]
                continue
            trial = min(eligible, key=lambda i: (abs(i - ep), i))
            path = V2.format(
                episode_chunk=trial // meta["chunks_size"], video_key=camera, episode_index=trial
            )
            old.limit = max_bytes - current.received
            other = _digest(old, path, n, meta["fps"], entire=True)
            current.limit = max_bytes - old.received
            prefix = _digest(current, item["candidate"]["path"], n, meta["fps"], entire=False)
            same = sum(a == b for a, b in zip(other, prefix, strict=True))
            yield [*row, trial, same]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="review JSON files from recovery.py")
    parser.add_argument("--repo", help="restrict the test to a single pinned dataset")
    parser.add_argument("--max-mib", type=int, default=64, help="per-dataset response budget")
    args = parser.parse_args()
    selected = [
        p for p in pins() if p["suite"] == "known" and (args.repo is None or p["repo"] == args.repo)
    ]
    if not selected:
        parser.error("no applicable pinned dataset")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["dataset", "episode", "camera", "frames", "alternatives", "chosen", "equal_rgb"]
    )
    for pin in selected:
        path = args.reports / (pin["repo"].split("/")[1] + ".json")
        result = json.loads(path.read_text(encoding="utf-8"))
        writer.writerows(controls(pin, result, args.max_mib * 1024**2))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
