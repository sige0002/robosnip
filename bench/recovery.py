"""Export and independently recheck the pinned v2.1 comparisons in pins.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from boundaries import pins

from robosnip import audit, review
from robosnip.source import Source
from robosnip.witness import V2, _digest

WASH = "lerobot/aloha_mobile_wash_pan"
DEFAULT = {
    WASH,
    "lerobot/berkeley_rpt",
    "lerobot/stanford_robocook",
    "lerobot/taco_play",
    "lerobot/utaustin_mutex",
}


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
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repo", help="restrict to one pinned recording with v2.1 data")
    group.add_argument(
        "--all-known",
        action="store_true",
        help="check the entire known-issue cohort (default only the original five extra recordings)",
    )
    parser.add_argument("--max-mib", type=int, default=64, help="per dataset and pass")
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--negatives", action="store_true", help="check ALOHA 47 and 49 as well")
    args = parser.parse_args()
    names = {args.repo} if args.repo else DEFAULT
    chosen = [
        p
        for p in pins()
        if p["compare_v2"] and p["suite"] == "known" and (args.all_known or p["repo"] in names)
    ]
    if args.max_mib <= 0:
        parser.error("--max-mib must be positive")
    budget = args.max_mib * 1024**2
    if not chosen or (args.negatives and not any(p["repo"] == WASH for p in chosen)):
        parser.error("no applicable pin for the requested comparison")
    args.out.mkdir()
    for pin in chosen:
        repo = pin["repo"]
        dest = args.out / repo.split("/")[1]
        before = audit(
            repo,
            revision=pin["revision"],
            compare_v2=pin["compare_v2"],
            overlay=dest,
            max_bytes=budget,
        )
        after = review(repo, dest, max_bytes=budget)
        dest.with_suffix(".json").write_text(json.dumps(after, indent=2) + "\n", encoding="utf-8")
        if (
            after["findings"]
            or len(after["verified_changes"]) != len(before["findings"])
            or not all(x["comparison"]["identical"] for x in after["verified_changes"])
        ):
            raise ValueError(f"unresolved findings in {repo}")
        print(repo, len(before["findings"]), after["compared_frames"], "frames", flush=True)
        if args.negatives and repo == WASH:
            negatives(pin, after)


if __name__ == "__main__":
    main()
