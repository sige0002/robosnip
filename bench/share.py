"""Compare a two-second issue window and full-episode controls on SO-101.

Install Robot Reel in a separate environment. Pass the path to its executable
via --reel if it is outside PATH. Both tools read the same public revision.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from robosnip import capture, check_source, load, trim, write

REPO = "lerobot/svla_so101_pickplace"
REV = "f641879e22172be7e8161d5e6c1503c2d2feb657"


def size(path):
    files = [path] if path.is_file() else [f for f in path.rglob("*") if f.is_file()]
    print(
        path.name, len(files), "file(s)", sum(f.stat().st_size for f in files), "bytes", flush=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reel", default="robot-reel")
    p.add_argument(
        "--local", type=Path, help="optional self-contained local copy of the same five files"
    )
    args = p.parse_args()
    root = args.out
    root.mkdir(parents=True)
    clip = capture(REPO, 15, start=80, stop=140, focus=95, revision=REV)
    print(
        "RoboSnip window payload",
        clip["source"]["received_bytes"],
        "full touched files",
        sum(r["size"] for r in clip["source"]["files"].values()),
    )
    path = write(clip, root / "clip.html")
    size(path)
    short = trim(load(path), start=90, stop=101, focus=95, cameras=["up"], hide_tasks=True)
    assert short["rows"] == clip["rows"][10:21]
    assert (
        short["cameras"][0]["frames"]
        == next(c for c in clip["cameras"] if c["key"].endswith(".up"))["frames"][10:21]
    )
    size(write(short, root / "trim.html"))

    def reel(*cmd):
        subprocess.run([args.reel, "lerobot", *cmd], check=True)

    def full(label, source, crf, remote=False):
        folder = root / label
        reel(
            source,
            "--episode",
            "15",
            "--output",
            folder,
            "--crf",
            str(crf),
            *(["--revision", REV] if remote else []),
        )
        reel(
            folder,
            "--mark",
            "95",
            "--signal",
            "action/shoulder_pan.pos",
            "--signal",
            "observation.state/shoulder_pan.pos",
            "--note",
            "Review command and position at frame 95.",
        )
        reel(folder, "--verify", "--check-media")
        size(folder)

    full("reel", REPO, 23, remote=True)
    if args.local:
        check_source(clip, args.local)
        check_source(short, args.local)
        full("local-reel", args.local, 23)
        full("compression", args.local, 32)
        for width in (480, 640):
            data = capture(args.local, 15, start=0, stop=226, focus=95, width=width)
            size(write(data, root / f"full-{width}.html"))


if __name__ == "__main__":
    main()
