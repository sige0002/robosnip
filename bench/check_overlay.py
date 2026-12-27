"""Test a fresh overlay against its pinned public source without downloading the entire dataset."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq

from robosnip import audit, capture
from robosnip.source import Source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="public Hub ID")
    parser.add_argument("overlay", type=Path, help="directory written by --overlay")
    parser.add_argument("--episode", type=int, required=True)
    args = parser.parse_args()
    doc = json.loads((args.overlay / "changes.json").read_text())
    if args.dataset != doc["dataset"] or doc["unresolved"]:
        raise ValueError("this experiment expects a complete overlay for the named dataset")
    expected = {}
    for rec in doc["changes"]:
        key = "videos/" + rec["camera"] + "/"
        expected[(rec["episode"], key)] = rec["candidate"]
    seen = set()
    cells = 0
    updated = {}
    with Source(args.dataset, doc["revision"]) as src:
        for f in doc["files"]:
            name = f["path"]
            with src.open(name) as handle:
                original = handle.read()
            new = (args.overlay / name).read_bytes()
            assert hashlib.sha256(original).hexdigest() == f["original_sha256"]
            assert hashlib.sha256(new).hexdigest() == f["updated_sha256"]
            tables = [pq.read_table(io.BytesIO(data)) for data in (original, new)]
            assert tables[0].schema.equals(tables[1].schema, check_metadata=True)
            for a, b in zip(*(t.to_pylist() for t in tables), strict=True):
                ep = a["episode_index"]
                for col, value in a.items():
                    if b[col] == value:
                        continue
                    key, field = col.rsplit("/", 1)
                    assert field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
                    assert (ep, key + "/") in expected
                    seen.add((ep, key + "/"))
                    cells += 1
            updated[name] = new
    assert seen == set(expected)
    # Simulate a checkout containing exactly the changed files. All other
    # bytes, notably the actual videos and robot logs, still come from the pin.
    remote_open = Source.open

    def mirrored(self, path):
        if path in updated:
            return io.BytesIO(updated[path])
        return remote_open(self, path)

    with patch.object(Source, "open", mirrored):
        result = audit(args.dataset, revision=doc["revision"])
        print(
            "changed camera episodes",
            len(seen),
            "changed cells",
            cells,
            "header findings after",
            len(result["findings"]),
            flush=True,
        )
        assert result["findings"] == []
        window = capture(args.dataset, args.episode, start=0, stop=3, revision=doc["revision"])
        print(
            "read",
            len(window["rows"]),
            "rows from episode",
            args.episode,
            "with",
            len(window["cameras"]),
            "cameras",
            flush=True,
        )
        for track in window["cameras"]:
            key = (args.episode, "videos/" + track["key"] + "/")
            if key in expected:
                assert track["path"] == expected[key]["path"] and track["offset_s"] == 0
                print(track["path"], track["frames"][0]["rgb_sha256"])


if __name__ == "__main__":
    main()
