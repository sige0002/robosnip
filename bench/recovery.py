"""Export and independently recheck the five extra v2.1 comparisons in pins.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from boundaries import pins

from robosnip import audit, review
from robosnip.source import Source
from robosnip.witness import V2, _digest

WASH = "lerobot/aloha_mobile_wash_pan"


def negatives(pin, result):
    """The neighboring trials share the camera, rate and length of trial 48."""
    change = result["verified_changes"][0]
    if change["episode"] != 48:
        raise ValueError("unexpected target episode")
    key = change["camera"]
    n = change["comparison"]["compared"]
    with (
        Source(pin["repo"], pin["revision"]) as current,
        Source(pin["repo"], pin["compare_v2"]) as old,
    ):
        prefix = _digest(current, change["candidate"]["path"], n, 50, entire=False)
        for episode in (47, 49):
            path = V2.format(video_key=key, episode_chunk=0, episode_index=episode)
            other = _digest(old, path, n, 50, entire=True)
            equal = sum(a == b for a, b in zip(prefix, other, strict=True))
            print(f"control {episode}, RGB matches {equal}/{n}", flush=True)
            if equal == n:
                raise ValueError("negative control unexpectedly matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="restrict the check to one of the five repositories")
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--negatives", action="store_true", help="check ALOHA 47 and 49 as well")
    args = parser.parse_args()
    chosen = [
        p for p in pins() if p["compare_v2"] and (args.repo is None or p["repo"] == args.repo)
    ]
    if not chosen or (args.negatives and not any(p["repo"] == WASH for p in chosen)):
        parser.error("no applicable pin for the requested comparison")
    args.out.mkdir()
    for pin in chosen:
        repo = pin["repo"]
        dest = args.out / repo.split("/")[1]
        before = audit(repo, revision=pin["revision"], compare_v2=pin["compare_v2"], overlay=dest)
        after = review(repo, dest)
        dest.with_suffix(".json").write_text(json.dumps(after, indent=2) + "\n", encoding="utf-8")
        if after["findings"] or len(after["verified_changes"]) != len(before["findings"]):
            raise ValueError(f"unresolved findings in {repo}")
        print(repo, len(before["findings"]), after["compared_frames"], "frames", flush=True)
        if args.negatives and repo == WASH:
            negatives(pin, after)


if __name__ == "__main__":
    main()
