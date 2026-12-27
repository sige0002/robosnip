"""Build the offline viewer from the archived sensitivity counts and thumbnails."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "rates.csv").open() as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    gallery = json.loads((ROOT / "gallery.json").read_text())
    payload = json.dumps(dict(rows=rows, gallery=gallery), separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = (ROOT / "viewer.html").read_text()
    if template.count("<!--DATA-->") != 1 or len(rows) != 217 or len(gallery) != 2:
        raise ValueError("incomplete viewer data")
    Path(sys.argv[1]).write_text(template.replace("<!--DATA-->", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
