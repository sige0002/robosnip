"""Second count by direct sibling lookup and fixed sampling of missing-sidecar paths."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

from census import ROOT, object_names

HERE = Path(__file__).resolve().parent
SEED = b"robosnip-json-study-v1\0"


def draw(cache):
    names = set(object_names(cache, False))
    plain = set()
    for name in names:
        if name.endswith(".mp4") and "/recordings/MP4/" in name:
            camera = name.rsplit("/", 1)[-1][:-4]
            if camera.isascii() and camera.isdigit():
                plain.add(name)
    missing = {n for n in plain if n[:-4] + "_timestamps.json" not in names}

    def trajectory(name):
        return name.rsplit("/recordings/", 1)[0] + "/trajectory.h5"

    def camera(name):
        return name[:-4].replace("/MP4/", "/SVO/") + ".svo"

    paired = {m for m in missing if trajectory(m) in names and camera(m) in names}
    extra = Counter()
    for obj in names:
        if obj.endswith("_timestamps.json"):
            extra[obj[len(ROOT) :].split("/", 4)[-1].rsplit("/", 1)[0]] += 1
    alternate = 0
    for m in missing:
        for name in ("recordings (1)/MP4", "recordings/MP4 (1)"):
            if m[:-4].replace("recordings/MP4", name) + "_timestamps.json" in names:
                alternate += 1
    previous = set()
    for p in ("droid", "holdout"):
        for row in json.loads((HERE.parent / "timing" / (p + ".json")).read_text()):
            previous.add(unquote(urlparse(row["source"]).path).removeprefix("/gresearch/"))
    unseen = {m for m in paired if trajectory(m) not in previous}
    ordered = sorted(unseen, key=lambda n: hashlib.sha256(SEED + n.encode()).digest())[:128]
    print(
        {
            "mp4": len(plain),
            "missing": len(missing),
            "paired": len(paired),
            "episodes": len({trajectory(m) for m in missing}),
            "timestamp_folders": dict(extra),
            "alternate": alternate,
            "remaining": len(unseen),
            "sample": len(ordered),
            "distinct_episodes": len({trajectory(m) for m in ordered}),
        }
    )
    return [
        dict(id=f"{i:03d}", svo=camera(name), trajectory=trajectory(name))
        for i, name in enumerate(ordered, 1)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.out.open("x") as f:
        json.dump(draw(args.cache), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
