"""Compare community-pin frame grids to LeRobot's standalone streaming/mp4.py.

See docs/headers.md for the source revision and Python 3.12 setup. Only MP4
requests are counted. All readers get the same file list, LeRobot also gets
the file sizes learned from the first scan.
"""

import csv
import sys
from unittest.mock import patch

import numpy as np
from boundaries import pins
from mp4 import fetch_mp4_index

from robosnip import audit
from robosnip.source import Source


def measure(repo, revision):
    requests = 0
    original = Source.fetch

    def counted(source, path, start, stop):
        nonlocal requests
        before = source.requests
        result = original(source, path, start, stop)
        if path.endswith(".mp4"):
            requests += source.requests - before
        return result

    with patch.object(Source, "fetch", counted):
        report = audit(repo, revision=revision, headers="sparse")
    files = report["files"]
    transfers = report["source"]["files"]
    frames = sum(f["frames"] for f in files)
    size = sum(transfers[f["path"]]["bytes"] for f in files)
    yield repo, "sparse", len(files), frames, size, requests

    for label, options in [("index", {}), ("index-1KiB", {"header_probe_bytes": 1024})]:
        with Source(repo, revision) as source:

            def read(path, offset, length):
                data, total = source.fetch(path, offset, offset + length)
                if total != transfers[path]["size"]:
                    raise ValueError(f"size changed for {path}")
                return data

            for file in files:
                path = file["path"]
                index = fetch_mp4_index(path, read, file_size=transfers[path]["size"], **options)
                # The upstream index stores floating-point seconds in decode order.
                got = np.sort(index.sample_pts) * report["fps"]
                np.testing.assert_allclose(
                    got, np.arange(file["frames"]), rtol=0, atol=1e-8, err_msg=path
                )
            yield repo, label, len(files), frames, source.received, source.requests


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["repo", "reader", "files", "frames", "mp4_bytes", "requests"])
    for pin in pins():
        if pin["suite"] == "community":
            writer.writerows(measure(pin["repo"], pin["revision"]))
