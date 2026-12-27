"""List all complete cadence windows on raw DROID or previously joined tables."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .svo import DroidClips
from .windows import plan_clips


def configure(commands):
    p = commands.add_parser(
        "windows", help="find shared rows for a physical time grid across clocks"
    )
    p.add_argument("source", type=Path, help="joined CSV or Parquet, or a raw DROID folder or .svo")
    p.add_argument("--trajectory", type=Path, help="trajectory.h5 for a raw camera file")
    p.add_argument(
        "--clock", action="append", help="table column in integer nanoseconds. Repeat per clock"
    )
    p.add_argument("--valid", help="optional table column with 1/0 or true/false")
    p.add_argument("--episode-column", help="split on changes in this table column")
    p.add_argument("--count", type=int, default=8, help="rows per clip, default 8")
    p.add_argument("--step-ms", type=int, default=250, help="grid interval, default 250")
    p.add_argument(
        "--within-ms", type=int, default=50, help="maximum absolute timing error, default 50"
    )
    p.add_argument("--out", type=Path, required=True, help="write a new JSON index")
    p.add_argument("--strict", action="store_true", help="return 3 if there are no valid starts")


def _columns(path, names):
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        table = pq.ParquetFile(path).read(columns=names)
        return {k: table[k].to_pylist() for k in names}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, strict=True)
            header = next(reader, [])
            if len(set(header)) != len(header) or any(v not in header for v in names):
                raise ValueError("expected unique named columns present in the CSV")
            ids = [header.index(v) for v in names]
            result = {v: [] for v in names}
            for row in reader:
                if len(row) != len(header):
                    raise ValueError("wrong CSV row length")
                for k, i in zip(names, ids, strict=True):
                    result[k].append(row[i])
            return result
    except csv.Error as exc:
        raise ValueError("invalid CSV") from exc


def _flag(v):
    text = str(v).lower()
    if text not in ("true", "1", "false", "0"):
        raise ValueError("validity flags must be true, false, 1 or 0")
    return text in ("1", "true")


def _table(args):
    if not args.clock or args.trajectory is not None:
        raise ValueError("use one or more --clock columns in nanoseconds for tables")
    names = args.clock + [k for k in (args.valid, args.episode_column) if k is not None]
    if len(set(names)) != len(names):
        raise ValueError("choose different columns for each role")
    data = _columns(args.source, names)
    mask = [_flag(v) for v in data[args.valid]] if args.valid else [True] * len(data[args.clock[0]])
    clocks = {
        k: [
            0 if not ok else int(v) if isinstance(v, str) else v
            for v, ok in zip(data[k], mask, strict=True)
        ]
        for k in args.clock
    }
    return plan_clips(
        clocks,
        count=args.count,
        step_ns=args.step_ms * 1_000_000,
        tolerance_ns=args.within_ms * 1_000_000,
        valid=mask,
        episodes=data.get(args.episode_column),
    )


def run(args):
    if args.out.exists():
        raise ValueError("choose a new --out")
    clips = None
    if not args.source.is_dir() and args.source.suffix.lower() in (".csv", ".parquet"):
        plan = _table(args)
        source = dict(kind="joined_table")
    else:
        if args.clock or args.valid or args.episode_column:
            raise ValueError("column options need a CSV or Parquet table")
        clips = DroidClips(
            args.source,
            trajectory=args.trajectory,
            count=args.count,
            step_ms=args.step_ms,
            within_ms=args.within_ms,
        )
        plan = clips.plan
        source = dict(
            kind="droid",
            trajectory_sha256=clips.trajectory_sha256,
            cameras=clips.camera_sha256,
            omitted_cameras=clips.omitted_cameras,
            unindexed=clips.unindexed,
        )
        if clips.omitted_cameras:
            print("Cameras outside the selection: " + ", ".join(clips.omitted_cameras))
        if clips.unindexed:
            print("Recorded prefix only, missing footer: " + ", ".join(clips.unindexed))
    windows = []
    for i, w in enumerate(plan.windows):
        entry = dict(rows=w.rows, peak_ns=w.peak_ns)
        if clips is not None:
            entry["sample_ids"] = clips.sample_ids(i)
        windows.append(entry)
    report = dict(
        schema="robosnip.windows.v1",
        source=source,
        clocks=plan.streams,
        count=plan.count,
        step_ns=plan.step_ns,
        tolerance_ns=plan.tolerance_ns,
        windows=windows,
        excluded=plan.excluded,
    )
    encoded = json.dumps(report, allow_nan=False, separators=(",", ":"))
    with args.out.open("x", encoding="utf-8") as f:
        f.write(encoded + "\n")
    print(f"Found {len(windows)} clips of {plan.count} rows at {args.step_ms} ms intervals")
    if plan.excluded:
        print("Excluded starts", dict(Counter(plan.excluded.values())))
    print(args.out)
    return 3 if args.strict and not windows else 0
