"""Small command-line interface for extracting, checking and narrowing a clip."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from . import window_command
from .audit import audit
from .reader import capture
from .report import check_source, load, trim, unpack, write
from .review import review
from .svo import command as svo_command
from .timing import command as timing_command


def _interval(value: str):
    try:
        left, right = map(int, value.split(":"))
        if 0 <= left < right:
            return left, right
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("choose a half-open frame range such as 80:140")


def parser():
    p = argparse.ArgumentParser(
        prog="robosnip", description="Check LeRobot video assignments and extract offline replays."
    )
    commands = p.add_subparsers(dest="cmd", required=True)
    timing_command.configure(commands)
    window_command.configure(commands)
    svo_command.configure(commands)
    demo = commands.add_parser("demo", help="generate and cut a synthetic dataset offline")
    clip = commands.add_parser("clip", help="create a self-contained HTML replay")
    clip.add_argument("dataset", help="local root or public Hugging Face owner/dataset")
    clip.add_argument("--episode", type=int, default=0, help="zero-based (default 0)")
    clip.add_argument("--revision", default="main", help="Hub revision (default main)")
    mode = clip.add_mutually_exclusive_group()
    mode.add_argument(
        "--width", type=int, default=480, help="longest side of WebP previews (default 480)"
    )
    mode.add_argument("--lossless", action="store_true", help="store decoded RGB as full-size PNG")
    lint = commands.add_parser("audit", help="cross-check episode intervals against MP4 headers")
    lint.add_argument("dataset", help="local root or public Hugging Face owner/dataset")
    lint.add_argument("--revision", default="main")
    lint.add_argument(
        "--overlay",
        type=Path,
        metavar="DIR",
        help="write separate metadata for full RGB matches",
    )
    lint.add_argument(
        "--compare-v2",
        metavar="REVISION",
        help="also compare candidate pixels to a public v2.1 revision (more downloads)",
    )
    lint.add_argument(
        "--episode", action="append", type=int, help="limit v2.1 comparisons only, repeatable"
    )
    lint.add_argument("--camera", action="append", help="camera key or unique suffix, repeatable")
    lint.add_argument(
        "--out", type=Path, default=Path("audit.json"), help="new JSON path (default audit.json)"
    )
    check = commands.add_parser("review", help="rebuild an overlay and rerun every camera check")
    check.add_argument("dataset", help="local v3 root or public Hub ID used for the overlay")
    check.add_argument("overlay", type=Path, help="review a directory created by audit --overlay")
    check.add_argument("--out", type=Path, default=Path("review.json"), help="new JSON path")
    for command in (lint, check):
        command.add_argument(
            "--local-v2",
            type=Path,
            metavar="DIR",
            help="compare two local roots offline using this original v2.1 recording",
        )
        command.add_argument(
            "--headers",
            choices=["auto", "sparse", "pyav"],
            default="auto",
            help="sample counting method. auto uses small MP4 ranges with PyAV fallback",
        )
    for command in (lint, check):
        command.add_argument(
            "--clock-ms",
            type=float,
            help="also flag start or end times farther than this many ms from the frame grid",
        )
        command.add_argument(
            "--check-layout",
            action="store_true",
            help="expect episode-ordered video assignments and probe the next metadata shard",
        )
    lint.add_argument("--strict", action="store_true", help="return 3 when any episode is flagged")
    cut = commands.add_parser(
        "trim", help="make a smaller clip offline without the original dataset"
    )
    cut.add_argument("report", type=Path)
    verify = commands.add_parser("verify", help="check an HTML file without running JavaScript")
    verify.add_argument("report", type=Path)
    verify.add_argument(
        "--against", help="also compare to a local root or the original public Hub ID"
    )
    extract = commands.add_parser(
        "unpack", help="export rows.csv, clip.json and image files offline"
    )
    extract.add_argument("report", type=Path)
    extract.add_argument("--out", type=Path, required=True, help="new directory")
    for target in (clip, cut):
        target.add_argument(
            "--frames",
            type=_interval,
            metavar="START:STOP",
            help="episode frames, stop excluded. Default first 2 s or entire input clip",
        )
        target.add_argument(
            "--at",
            type=int,
            help="frame selected on open. Alone with clip, take about 1 s either side",
        )
        target.add_argument(
            "--camera", action="append", help="camera key or unique suffix, repeatable"
        )
        target.add_argument("--hide-tasks", action="store_true", help="omit task text")
    for target in (clip, cut, demo):
        target.add_argument(
            "--out",
            type=Path,
            default=Path("robosnip.html"),
            help="new HTML path (default robosnip.html)",
        )
    for target in (clip, verify, lint, check):
        target.add_argument(
            "--max-mib", type=int, default=64, help="limit accepted Hub payload (default 64 MiB)"
        )
    return p


def _save_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    source = result["source"]
    if source["received_bytes"]:
        reference = result.get("reference") or {}
        size = source["received_bytes"] + reference.get("received_bytes", 0)
        calls = source["requests"] + reference.get("requests", 0)
        print(f"Hub {size:,} payload bytes in {calls:,} requests including any comparisons")


def _run(args):
    if args.cmd == "windows":
        return window_command.run(args)
    if args.cmd in {"svo", "take"}:
        return svo_command.run(args)
    if args.cmd == "timing":
        return timing_command.run(args)
    if args.cmd in {"demo", "clip", "trim", "unpack", "audit"} and args.out.exists():
        raise FileExistsError(f"{args.out} already exists, choose a new --out")
    if args.cmd == "review":
        if args.out.resolve().is_relative_to(args.overlay.resolve()):
            raise ValueError("keep --out separate from the overlay directory")
        result = review(
            args.dataset,
            args.overlay,
            headers=args.headers,
            max_bytes=args.max_mib * 1024**2,
            local_v2=args.local_v2,
            check_layout=args.check_layout,
            clock_ms=args.clock_ms,
        )
        _save_json(args.out, result)
        remaining = len(result["findings"])
        changes = len(result["verified_changes"])
        print(
            f"Verified {changes} change{'s' if changes != 1 else ''} across "
            f"{result['compared_frames']:,} RGB frames. "
            f"Findings across all cameras {result['original_findings']} -> {remaining}. See {args.out}"
        )
        return 3 if remaining else 0
    if args.cmd == "audit":
        if args.overlay is not None and (
            args.out.resolve() == args.overlay.resolve()
            or args.out.resolve().is_relative_to(args.overlay.resolve())
        ):
            raise ValueError("keep --out separate from the overlay directory")
        result = audit(
            args.dataset,
            compare_v2=args.compare_v2,
            check_layout=args.check_layout,
            clock_ms=args.clock_ms,
            local_v2=args.local_v2,
            overlay=args.overlay,
            headers=args.headers,
            episodes=args.episode,
            revision=args.revision,
            cameras=args.camera,
            max_bytes=args.max_mib * 1024**2,
        )
        _save_json(args.out, result)
        total, found = result["total_episodes"], result["findings"]
        rollovers = sum("candidate" in x for x in found)
        print(
            f"Flagged {len(result['excluded_episodes'])}/{total} episodes across {len(result['files'])} videos. "
            f"{len(found)} finding{'s' if len(found) != 1 else ''}, "
            f"{rollovers} possible rollover{'s' if rollovers != 1 else ''}. See {args.out}"
        )
        checks = [rec["comparison"] for rec in found if rec.get("comparison")]
        if checks:
            print(
                f"{sum(m['identical'] for m in checks)}/{len(checks)} compared candidates have identical RGB pixels throughout"
            )
        if args.overlay is not None:
            print(
                f"Wrote {len(result['overlay'])} corrected episode "
                f"table{'s' if len(result['overlay']) != 1 else ''} and changes.json in {args.overlay}. "
                "Original data unchanged."
            )
        for rec in found[:3]:
            print(
                f"  episode {rec['episode']} {rec['path']} [{rec['first']}, {rec['end']}) "
                f"of {rec['video_frames']} · {', '.join(rec['reasons'])}"
            )
        return 3 if args.strict and found else 0
    if args.cmd == "demo":
        from .demo import fixture

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            fixture(root)
            doc = capture(root, 1, start=10, stop=79, focus=43)
            doc["source"]["dataset"] = "synthetic"
    elif args.cmd == "clip":
        doc = capture(
            args.dataset,
            args.episode,
            start=args.frames[0] if args.frames else None,
            stop=args.frames[1] if args.frames else None,
            focus=args.at,
            cameras=args.camera,
            width=None if args.lossless else args.width,
            revision=args.revision,
            max_bytes=args.max_mib * 1024**2,
        )
        if args.hide_tasks:
            doc.update(tasks=[], tasks_hidden=True)
    elif args.cmd == "trim":
        start, stop = args.frames or (None, None)
        doc = trim(
            load(args.report),
            start=start,
            stop=stop,
            focus=args.at,
            cameras=args.camera,
            hide_tasks=args.hide_tasks,
        )
    elif args.cmd == "verify":
        doc = load(args.report)
        print("Embedded checksum and installed viewer match.")
        if args.against:
            check_source(doc, args.against, max_bytes=args.max_mib * 1024**2)
            print("Rows, labels, camera times, RGB hashes and encoded pictures match the source.")
        return
    else:
        unpack(load(args.report), args.out)
        print(f"Wrote {args.out} with clip.json, rows.csv and images.")
        return
    dest = write(doc, args.out)
    source = doc["source"]
    print(
        f"Open {dest} ({dest.stat().st_size:,} bytes) · episode {doc['episode']} · "
        f"frames [{doc['start']}, {doc['stop']}) · focus {doc['focus']} · "
        f"{len(doc['cameras'])} camera(s)"
    )
    if source["received_bytes"]:
        print(
            f"Hub {source['received_bytes']:,} payload bytes in {source['requests']} requests"
            f" at {source['revision']}"
        )


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return _run(args) or 0
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        NotImplementedError,
        RecursionError,
    ) as e:
        print(f"robosnip: {e}", file=sys.stderr)
        return 2
