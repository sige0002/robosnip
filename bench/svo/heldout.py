"""Test independent cameras drawn from recordings with an MP4 and no matching JSON."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlparse

import h5py
from independent import timeline, unique_pairs
from reproduce import ROOT, cache

from robosnip.svo import export_svo


def object_name(pin):
    return unquote(urlparse(pin["source"]).path).removeprefix("/gresearch/")


def measure(job):
    root, pins, index_only = job
    path = root / pins["svo"]["file"]
    h5 = root / pins["trajectory"]["file"]
    serial = Path(object_name(pins["svo"])).stem
    result = dict(
        id=pins["id"],
        status="",
        frames="",
        rows="",
        active="",
        shifted="",
        missing="",
        ambiguous="",
        active_shifted="",
        active_unresolved="",
        h5_prefix_exact="",
        verified_pixels="",
    )
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / "new"
        try:
            report = export_svo(
                path, dest, trajectory=h5, pixels=not index_only, index_only=index_only
            )
        except (ValueError, OSError) as exc:
            assert not dest.exists()
            result["status"] = type(exc).__name__
            print(pins["id"], str(exc)[:120], flush=True)
            return result
        camera = report["cameras"][serial]
        ns, status, _, _ = timeline(path.read_bytes(), serial)
        ms = [t // 1_000_000 for t in ns]
        with h5py.File(h5, "r") as f:
            clock = f["observation/timestamp"]
            skip = clock["skip_action"][:].tolist()
            received = clock["cameras/" + serial + "_frame_received"][:].tolist()
        pairs = unique_pairs(received, ms)
        active = {i for i, s in enumerate(skip) if not s}
        shifted = {i for i, j in pairs.items() if i != j}
        known = set(ms)
        missing = {i for i, t in enumerate(received) if t not in known}
        assert len(ms) == camera["frames"] and len(received) == camera["h5_rows"]
        assert len(active) == camera["active_rows"]
        assert len(active & shifted) == camera["active_shifted"]
        assert len(active - pairs.keys()) == camera["active_unresolved"]
        with (dest / "alignment.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [r["sample_id"] for r in rows] == [
            str(pairs.get(i, "")) for i in range(len(received))
        ]
        if not index_only:
            assert report["verified"] == "packets_and_pixels"
            times = json.loads((dest / "raw" / (serial + "_timestamps.json")).read_text())
            assert times == ms
        result.update(
            status=status,
            frames=len(ns),
            rows=len(received),
            active=len(active),
            shifted=len(shifted),
            missing=len(missing),
            ambiguous=len(received) - len(missing) - len(pairs),
            active_shifted=len(active & shifted),
            active_unresolved=len(active - pairs.keys()),
            h5_prefix_exact=int(received[: len(ms)] == ms),
            verified_pixels=0 if index_only else len(ms),
        )
    return result


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--draw", type=Path, help="optional output of draw.py to verify sample selection"
    )
    p.add_argument("--download", action="store_true")
    p.add_argument("--index-only", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    inputs = json.loads((ROOT / "heldout.json").read_text())
    assert len(inputs) == len({object_name(p["trajectory"]) for p in inputs}) == 128
    if args.draw:
        sample = json.loads(args.draw.read_text())
        assert sample == [
            dict(id=p["id"], svo=object_name(p["svo"]), trajectory=object_name(p["trajectory"]))
            for p in inputs
        ]
    for pair in inputs:
        for k in ("svo", "trajectory"):
            cache(args.cache, pair[k], args.download)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(measure, [(args.cache, p, args.index_only) for p in inputs]))
    with args.out.open("x") as f:
        writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print({k: sum(r[k] or 0 for r in results) for k in list(results[0])[2:]})
    print("Verified", sum(bool(r["frames"]) for r in results), "of", len(results))


if __name__ == "__main__":
    main()
