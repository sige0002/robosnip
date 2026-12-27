"""Extract two documented 4 Hz examples for the standalone clip viewer."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

from multiclock import MS, TARGETS, sources
from PIL import Image
from reproduce import ROOT
from sensitivity import intervals

from robosnip.svo import scan
from robosnip.svo.snapshots import decode_selected


def extract(root, record, start, kind):
    pins = next(v for v in json.loads((ROOT / "multiview.json").read_text()) if v["id"] == record)
    streams, valid, pairs = sources(root, pins, False)
    _, errors, policy, joint = next(row for row in intervals(streams, valid) if row[0] == start)
    example = dict(id=record, start=start, kind=kind, cameras=list(pairs), rgb={}, methods={})
    for name, rows in (("policy", policy), ("joint", joint)):
        example["methods"][name] = dict(
            peak=errors[name],
            rows=rows.tolist(),
            offsets={k: (v[rows] - v[start] - TARGETS).tolist() for k, v in streams.items()},
        )
    selected = set(policy) | set(joint)
    for serial, mapping in pairs.items():
        images = {}
        frames = {mapping[i]: int(i) for i in selected}
        for sample, f in decode_selected(scan(root / record / (serial + ".svo")), frames):
            image = (
                f.to_image().crop((0, 0, 1280, 720)).resize((352, 198), Image.Resampling.BILINEAR)
            )
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=81, optimize=True)
            images[frames[sample]] = base64.b64encode(buf.getvalue()).decode("ascii")
        example["rgb"][serial] = images
    return example


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with (ROOT / "residuals.csv").open() as f:
        choices = sorted(
            (int(r["policy"]) - int(r["joint"]), r["id"], int(r["start"]))
            for r in csv.DictReader(f)
            if int(r["joint"]) <= 50 * MS < int(r["policy"])
        )
    examples = [
        extract(args.cache, g[1], g[2], name)
        for g, name in [(choices[len(choices) // 2], "Median gain"), (choices[-1], "Largest gain")]
    ]
    with args.out.open("x") as f:
        json.dump(examples, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
