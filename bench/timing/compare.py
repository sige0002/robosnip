"""Reproduce the pinned capture timing study. No training or control output."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

import requests
from reference import controls, embodied_sync, nearest_by_capture

from robosnip.timing import audit_timing
from robosnip.timing.inputs import read_trace
from robosnip.timing.mcap import read_mcap

BASE = Path(__file__).parent
MS = 1_000_000
TOPICS = [
    "io_teleop/joint_states",
    *[
        f"/camera_{c}/color/image_raw/compressed"
        for c in ("low", "high", "left_wrist", "right_wrist")
    ],
]
TICKS = "io_teleop/joint_cmd"


def check_file(path, sha):
    with path.open("rb") as f:
        sha256 = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            sha256.update(block)
    if sha256.hexdigest() != sha:
        raise ValueError(f"SHA-256 mismatch for {path}")


def get(root, pin, download):
    path = root / pin["file"]
    if not path.exists() and download:
        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=root, delete=False) as tmp:
            with requests.get(pin["source"], stream=True, timeout=60) as response:
                response.raise_for_status()
                for chunk in response.iter_content(1 << 20):
                    tmp.write(chunk)
        check_file(Path(tmp.name), pin["sha256"])
        Path(tmp.name).rename(path)
    check_file(path, pin["sha256"])
    return path


def compare(kind, path, with_library, all_limits):
    dual = kind == "dual"
    selections, obs, meta = read_mcap(path, TICKS, TOPICS, "nearest") if dual else read_trace(path)
    if not selections:
        return (
            dict(
                group=kind,
                file=path.name,
                state="no_actions",
                raw=meta["source_rows"],
                skipped=meta["skipped"],
                rows=0,
            ),
            [],
            [],
        )
    age, span = 160 * MS, (40 if dual else 20) * MS
    actual = audit_timing(selections, obs, max_age_ns=age, max_skew_ns=span)
    counts = actual.summary
    record = {
        "group": kind,
        "file": path.name,
        "raw": meta.get("source_rows", len(actual.rows)),
        "skipped": meta.get("skipped", 0),
        "rows": len(actual.rows),
        "conflicts": counts["conflicting_observations"],
        "rewinds": len(counts["clock_reversals"]),
        "ok": counts["status"].get("ok", 0),
    }
    if counts["status"].get("clock_conflict", 0):
        record["state"] = "clock"
        return record, [], []
    nearest = actual if dual else audit_timing(nearest_by_capture(selections, obs), obs)
    record["state"] = "checked"
    # For MCAP 'actual' already models nearest paired frames. Exclude failures
    # due to optional age/skew settings from the availability-only count.
    record["nearest_late"] = sum("after_cutoff" in r["flags"] for r in nearest.rows)
    ref = list(controls(selections, obs, age, span))
    if with_library:
        hits = list(embodied_sync(selections, obs, age, span))
        assert hits == [r[1] for r in ref], path
        record["embodied_sync"] = sum(hits)
    stats = []
    for row, (frame, naive, backed, best) in zip(actual.rows, ref, strict=True):
        assert row["frame_index"] == frame
        assert row["latest_fits"] == naive
        assert (row["proposal"] == "complete") == bool(best)
        if best:
            assert (row["suggested_age_ns"], row["suggested_skew_ns"]) == best
            stats.append(
                (
                    naive,
                    backed,
                    best[0] / MS,
                    best[1] / MS,
                    row["latest_age_ns"] / MS,
                    row["latest_skew_ns"] / MS,
                )
            )
    record.update(
        latest=sum(item[1] for item in ref),
        hold=counts["hold_fits"],
        distinct=counts["distinct_proposals"],
        repeated=counts["repeated_proposals"],
        extra_repeated=sum(r["repeated_proposal"] and not r["latest_fits"] for r in actual.rows),
        backoff=sum(item[2] for item in ref),
        exact=sum(item[3] is not None for item in ref),
        joint=len(stats),
        peak_ms=max(r["age_ns"] for r in actual.rows) / MS,
    )
    sensitivity = []
    if all_limits:
        for limit in (10, 20, 40, 80):
            rows = audit_timing(selections, obs, max_skew_ns=limit * MS).rows
            for budget in (100, 160, 250):
                sensitivity.append(
                    dict(
                        group=kind,
                        file=path.name,
                        age=budget,
                        span=limit,
                        n=len(rows),
                        latest=sum(
                            r["latest_fits"] and r["latest_age_ns"] <= budget * MS for r in rows
                        ),
                        hold=sum(r["hold_fits"] and r["hold_age_ns"] <= budget * MS for r in rows),
                        joint=sum(
                            r["proposal"] == "complete" and r["suggested_age_ns"] <= budget * MS
                            for r in rows
                        ),
                    )
                )
    return record, stats, sensitivity


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(
            f, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        out.writeheader()
        out.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="cache root for droid, holdout and dual directories")
    p.add_argument("--download", action="store_true", help="download and verify missing files")
    p.add_argument(
        "--embodied-sync", action="store_true", help="also execute the pinned multi-stream aligner"
    )
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument(
        "--group",
        choices=["droid", "holdout", "dual"],
        nargs="+",
        default=["droid", "holdout", "dual"],
    )
    args = p.parse_args()
    args.out.mkdir(parents=True)
    records = []
    sensitivity = []
    all_stats = {}
    for group in args.group:
        for pin in json.loads((BASE / (group + ".json")).read_text()):
            path = get(args.root / group, pin, args.download)
            # These four pinned sources have no readable timestamp arrays.
            invalid = {
                "RAIL-failure-0.h5",
                "RAIL-failure-1.h5",
                "REAL-failure-1.h5",
                "CLVR-failure-9-1.h5",
            }
            try:
                record, stats, sweep = compare(group, path, args.embodied_sync, args.sweep)
            except (ValueError, OSError):
                if path.name not in invalid:
                    raise
                record = {"group": group, "file": path.name, "state": "unreadable"}
                stats, sweep = [], []
            key = group if group != "dual" else path.stem
            all_stats.setdefault(key, []).extend(stats)
            records.append(record)
            sensitivity.extend(sweep)
        print(group, len(records), "files processed so far", flush=True)
    write_table(args.out / "comparison.csv", records)
    if sensitivity:
        write_table(args.out / "sensitivity.csv", sensitivity)
    costs = []
    for key, vals in all_stats.items():
        for shared in (True, False):
            sub = [v for v in vals if v[0] == shared]
            if not sub:
                continue
            costs.append(
                dict(
                    group=key,
                    slice="shared" if shared else "added",
                    rows=len(sub),
                    **{
                        name: round(median(v[i] for v in sub), 4)
                        for i, name in enumerate(
                            ["age_ms", "span_ms", "latest_age_ms", "latest_span_ms"], start=2
                        )
                    },
                )
            )
    write_table(args.out / "costs.csv", costs)


if __name__ == "__main__":
    main()
