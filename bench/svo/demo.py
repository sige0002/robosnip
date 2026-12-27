"""Build the public CC BY example or download only its two pinned inputs."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from reproduce import ROOT, cache

from robosnip.svo import export_svo

NAME = "CLVR-success-19-0-16787047.svo"
CREDIT = """<p id="origin">Images and times from <a href="https://droid-dataset.github.io/">DROID</a>,
Alexander Khazatsky et al. (RSS 2024), <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.
CLVR, camera 16787047. Left-eye previews extracted, resized and compressed. RoboSnip computed
the row comparisons. <a href="https://github.com/sige0002/robosnip/blob/main/docs/svo.md">Reproduce this example</a>.</p>"""


def example(root, download):
    cameras = json.loads((ROOT / "pins.json").read_text())
    pin = next(c for c in cameras if c["file"] == NAME)
    h5 = json.loads((ROOT.parent / "timing" / f"{pin['cohort']}.json").read_text())
    trajectory = next(p for p in h5 if p["file"] == pin["trajectory"])
    return cache(root / "svo", pin, download), cache(root / pin["cohort"], trajectory, download)


def build(source, trajectory, dest):
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "export"
        stats = export_svo(source, out, trajectory=trajectory, preview=True, pixels=True)
        data = stats["cameras"]["16787047"]
        if (data["frames"], data["active_shifted"], data["active_unresolved"]) != (193, 147, 1):
            raise ValueError("unexpected demo counts")
        html = (out / "index.html").read_text(encoding="utf-8")
    html, n = re.subn('<p id="origin">.*?</p>', CREDIT, html, count=1, flags=re.S)
    if n != 1:
        raise ValueError("no attribution slot")
    with dest.open("x", encoding="utf-8") as f:
        f.write(html)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--html", type=Path)
    args = p.parse_args()
    src, traj = example(args.cache, args.download)
    if args.html:
        build(src, traj, args.html)
    print(f"robosnip svo '{src}' --trajectory '{traj}' --pixels --preview --out camera")
    print(f"robosnip take '{src}' --trajectory '{traj}' --at-ms 10000 --within-ms 5 --out snapshot")


if __name__ == "__main__":
    main()
