"""Decode contiguous Annex B as an independent RGB control for the batch reader."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
from independent import compact
from PIL import Image
from reproduce import ROOT, cache

SIZE = (224, 126)


def expected(job):
    root, identifier, pin, output = job
    path = cache(root / identifier, pin, False)
    stamps, data = compact(path.read_bytes())
    hashes = []
    with av.open(io.BytesIO(b"".join(data)), format="hevc") as container:
        st = container.streams.video[0]
        st.codec_context.thread_count = 2
        for f in container.decode(video=0):
            if f.is_corrupt:
                raise ValueError("corrupt frame")
            im = f.to_image().crop((0, 0, 1280, 720)).resize(SIZE, Image.Resampling.BILINEAR)
            hashes.append(hashlib.sha256(im.tobytes()).hexdigest())
    if len(stamps) != len(hashes):
        raise ValueError("count mismatch")
    (output / f"{identifier}-{path.stem}.json").write_text(json.dumps(hashes) + "\n")
    return len(hashes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    pins = json.loads((ROOT / "multiview.json").read_text())
    jobs = [(args.cache, g["id"], v, args.out) for g in pins for v in g["cameras"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        print(sum(pool.map(expected, jobs)), "sequential RGB frames")


if __name__ == "__main__":
    main()
