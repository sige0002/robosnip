"""Check public DROID camera files. Only aggregate measurements leave the cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import requests

from robosnip.svo import export_svo
from robosnip.timing import audit_timing, read_trace

ROOT = Path(__file__).resolve().parent


def check(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != expected:
        raise ValueError(f"wrong SHA-256 for {path.name}")


def cache(root, pin, download):
    root.mkdir(exist_ok=True, parents=True)
    dest = root / pin["file"]
    if not dest.exists() and download:
        with tempfile.TemporaryDirectory(dir=root) as work:
            stage = Path(work) / "input"
            with requests.get(pin["source"], stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                with stage.open("xb") as out:
                    for block in response.iter_content(1 << 18):
                        out.write(block)
                        if out.tell() > 512 * 1024**2:
                            raise ValueError("unexpected source size")
            check(stage, pin["sha256"])
            stage.replace(dest)
    check(dest, pin["sha256"])
    return dest


def measure(job):
    root, pin, pixels = job
    h5 = root / pin["cohort"] / pin["trajectory"]
    with tempfile.TemporaryDirectory(dir=root) as temp:
        dest = Path(temp) / "camera"
        report = export_svo(root / "svo" / pin["file"], dest, trajectory=h5, pixels=pixels)
        assert len(report["cameras"]) == 1
        serial, data = next(iter(report["cameras"].items()))
        assert serial == Path(pin["file"]).stem.split("-")[-1]
        assert data["source_sha256"] == pin["sha256"]
        assert report["verified"] == ("packets_and_pixels" if pixels else "packets")
        with (dest / "frames.csv").open() as f:
            packets = list(csv.DictReader(f))
        with (dest / "alignment.csv").open() as f:
            align = list(csv.DictReader(f))
        raw = dest / "raw"
        video = raw / (serial + ".mp4")
        check(video, data["mp4_sha256"])
        sidecar = json.loads((raw / (serial + "_timestamps.json")).read_text())
        assert len(sidecar) == len(packets) == data["frames"]
        assert all(
            ts == int(row["svo_ns"]) // 1_000_000 for ts, row in zip(sidecar, packets, strict=True)
        )
        for row in align:
            if row["sample_id"]:
                assert sidecar[int(row["sample_id"])] == int(row["frame_received_ms"])
                assert row["svo_candidates"] == row["h5_candidates"] == "1"
            else:
                assert row["status"] in {"missing", "ambiguous"}
        if (ROOT / "errors.csv").exists():
            with (ROOT / "errors.csv").open() as f:
                shifts = [r for r in csv.DictReader(f) if r["file"] == pin["file"]]
            assert len(shifts) == data["active_shifted"]
            for shift in shifts:
                a = align[int(shift["h5_row"])]
                assert a["index_h5_row"] == shift["indexed_frame_h5_row"]
                assert a["index_minus_received_ms"] == shift["image_error_ms"]
                assert (
                    a["index_read_start_minus_policy_ms"]
                    == shift["indexed_read_start_minus_policy_ms"]
                )
                assert a["sample_id"] == shift["matched_frame"]
        if data["active_rows"]:
            sel, obs, _ = read_trace(dest / "training.csv")
            audit = audit_timing(sel, obs)
            assert audit.summary["rows"] == data["active_rows"]
            assert sum(r.sample_id is None for r in sel) == data["active_unresolved"]
        if (ROOT / "streams.csv").is_file():
            with (ROOT / "streams.csv").open() as f:
                expected = next(q for q in csv.DictReader(f) if q["file"] == pin["file"])
            for field, value in {
                "h5_rows": len(align),
                "frames": len(packets),
                "same_index_unique": data["status"].get("same_index", 0),
                "shifted": data["status"].get("shifted", 0),
                "shifted_active": data["active_shifted"],
                "unresolved_active": data["active_unresolved"],
            }.items():
                assert int(expected[field]) == value, (pin["file"], field)
        return dict(
            group=pin["group"],
            file=pin["file"],
            indexed=int(data["indexed"]),
            frames=data["frames"],
            h5_rows=data["h5_rows"],
            same=data["status"].get("same_index", 0),
            shifted=data["status"].get("shifted", 0),
            missing=data["status"].get("missing", 0),
            ambiguous=data["status"].get("ambiguous", 0),
            active=data["active_rows"],
            active_shifted=data["active_shifted"],
            active_unresolved=data["active_unresolved"],
            max_pts_error_ns=max(
                abs(1000 * int(p["pts_us"]) - int(p["svo_ns"]) + data["first_ns"]) for p in packets
            ),
            last_pts_us=packets[-1]["pts_us"],
            packets_verified=data["frames"],
            pixels_verified=data["frames"] if pixels else 0,
        )


def main():
    if not __debug__:
        raise RuntimeError("enable Python assertions when verifying the data")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--case", choices=["missing-index", "shift", "all"], default="all")
    parser.add_argument("--pixels", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True, help="new CSV")
    args = parser.parse_args()
    if args.out.exists() or args.workers < 1:
        parser.error("choose a new CSV and at least one worker")
    inputs = json.loads((ROOT / "pins.json").read_text())
    cases = {"missing-index": "CLVR-failure-9-0.h5", "shift": "CLVR-success-19-0.h5"}
    if args.case in cases:
        inputs = [p for p in inputs if p["trajectory"] == cases[args.case]]
    for cohort in ("droid", "holdout"):
        needed = {p["trajectory"] for p in inputs if p["cohort"] == cohort}
        for record in json.loads((ROOT.parent / "timing" / f"{cohort}.json").read_text()):
            if record["file"] in needed:
                cache(args.cache / cohort, record, args.download)
                needed.remove(record["file"])
        assert not needed
    for pin in inputs:
        cache(args.cache / "svo", pin, args.download)
    jobs = [(args.cache, p, args.pixels) for p in inputs]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(measure, jobs))
    with args.out.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for group in ("pilot", "check"):
        records = [r for r in rows if r["group"] == group]
        if records:
            print(
                group,
                len(records),
                "cameras",
                {
                    k: sum(r[k] for r in records)
                    for k in (
                        "frames",
                        "h5_rows",
                        "shifted",
                        "missing",
                        "ambiguous",
                        "active",
                        "active_shifted",
                        "active_unresolved",
                        "pixels_verified",
                    )
                },
            )


if __name__ == "__main__":
    main()
