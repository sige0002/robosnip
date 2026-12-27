"""Terminal interface and portable files for training-time audits."""

from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
from pathlib import Path

from .audit import audit_timing
from .inputs import read_trace
from .mcap import read_mcap
from .view import write_view


def _ms(value):
    if not re.fullmatch(r"[0-9]{1,13}(?:\.[0-9]{1,6})?", value):
        raise argparse.ArgumentTypeError("expected nonnegative ms with up to 6 decimals")
    ms, _, fraction = value.partition(".")
    return 1_000_000 * int(ms) + int(fraction.ljust(6, "0"))


def configure(commands):
    p = commands.add_parser("timing", help="audit source observations at each decision deadline")
    p.add_argument("--no-html", action="store_true", help="skip the offline row inspector")
    p.add_argument(
        "--keep-valid",
        action="store_true",
        help="only propose replacements for rows that need review",
    )
    replay = p.add_argument_group("MCAP hypothetical replay")
    replay.add_argument(
        "--ticks", metavar="TOPIC", help="use each log time on this topic as a deadline"
    )
    replay.add_argument(
        "--stream", metavar="TOPIC", action="append", help="sensor topic with Header, repeatable"
    )
    replay.add_argument(
        "--reference", choices=["nearest", "latest"], help="original selection to simulate"
    )
    p.add_argument(
        "trace", type=Path, help="CSV, Parquet, raw DROID trajectory.h5 or one ROS 2 MCAP episode"
    )
    p.add_argument("--observations", type=Path, help="optional full catalog of source observations")
    p.add_argument(
        "--max-age-ms", type=_ms, metavar="MS", help="oldest permitted capture age at decision"
    )
    p.add_argument(
        "--max-skew-ms", type=_ms, metavar="MS", help="select jointly within this capture-time span"
    )
    p.add_argument(
        "--lead-ms", type=_ms, default=0, metavar="MS", help="require inputs this much earlier"
    )
    p.add_argument(
        "--out", type=Path, default=Path("timing"), help="new directory for review files"
    )
    p.add_argument(
        "--strict", action="store_true", help="exit 3 on any original row without confirmed timing"
    )


def _csv(path, records):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(args):
    dest = args.out
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"{dest} already exists, choose a new --out")
    if args.trace.suffix.lower() == ".mcap":
        if args.observations:
            raise ValueError("MCAP is its own observation catalog")
        selections, observations, source = read_mcap(
            args.trace, args.ticks, args.stream, args.reference
        )
    else:
        if args.stream or args.ticks or args.reference:
            raise ValueError("--stream, --ticks and --reference apply to MCAP only")
        selections, observations, source = read_trace(args.trace, args.observations)
    audit = audit_timing(
        selections,
        observations,
        max_age_ns=args.max_age_ms,
        max_skew_ns=args.max_skew_ms,
        lead_ns=args.lead_ms,
        keep_valid=args.keep_valid,
    )
    summary = audit.summary
    summary["source"] = source
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "result"
        staging.mkdir()
        _csv(staging / "choices.csv", audit.choices)
        _csv(staging / "rows.csv", audit.rows)
        (staging / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        if not args.no_html:
            write_view(staging / "index.html", audit)
        staging.rename(dest)
    status = summary["status"]
    parts = [f"{status.get(k, 0):,} {k}" for k in ("ok", "violation", "unknown", "clock_conflict")]
    if source["kind"] == "mcap_replay":
        print(
            "Hypothetical MCAP replay. Header = capture, log = availability and tick. One episode."
        )
    print(f"Original rows ({summary['rows']:,})  " + ", ".join(parts))
    print(
        f"Complete proposals {summary['proposal'].get('complete', 0):,}  "
        f"Independent latest {summary['latest_fits']:,}  Hold last set {summary['hold_fits']:,}"
    )
    print(
        f"Distinct proposed sets {summary['distinct_proposals']:,}  "
        f"Repeated from previous tick {summary['repeated_proposals']:,}  "
        f"Changed from input {summary['changed_rows']:,}"
    )
    for cost in summary["age_costs"]:
        if cost["older"]:
            print(
                f"  {cost['stream']} older than latest on {cost['older']:,}/{cost['rows']:,} rows"
                f" · mean age {cost['latest_mean_age_ns'] / 1e6:.3f} → "
                f"{cost['proposed_mean_age_ns'] / 1e6:.3f} ms"
            )
    if source["kind"] == "selected_only":
        print(
            "Alternatives limited to observed selections. Pass --observations to include other samples."
        )
    elif source["kind"] == "droid":
        print(
            f"DROID cameras only. Omitted {source['skipped']:,} skipped actions. Capture times are estimates."
        )
    if not args.no_html:
        print(f"Open {dest}/index.html locally")
    print(f"Review {dest}/rows.csv and {dest}/choices.csv")
    return 3 if args.strict and status.get("ok", 0) != summary["rows"] else 0
