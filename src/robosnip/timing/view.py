"""Portable timing inspector. No sensor payload or source path is included."""

from __future__ import annotations

import json
from itertools import groupby
from pathlib import Path

from .audit import TimingAudit


def _key(item):
    return item["episode_index"], item["frame_index"]


def _ns(value):
    # Browsers cannot represent absolute Unix nanoseconds as JS numbers.
    return None if value is None else str(value)


def _pack(audit: TimingAudit):
    streams = {}
    rows = []
    for row, (key, batch) in zip(audit.rows, groupby(audit.choices, key=_key), strict=True):
        if key != _key(row):
            raise ValueError("timing rows and choices disagree")
        sensors = []
        for c in batch:
            n = streams.setdefault(c["stream"], len(streams))
            sensors.append(
                [
                    n,
                    c["sample_id"],
                    _ns(c["capture_ns"]),
                    _ns(c["not_before_ns"]),
                    _ns(c["available_ns"]),
                    c["availability"],
                    c["suggested_id"],
                    _ns(c["suggested_capture_ns"]),
                    _ns(c["suggested_available_ns"]),
                    c["reused"],
                ]
            )
        latest = row["latest_age_ns"]
        span = audit.summary["max_skew_ns"]
        if latest is not None and span is not None and row["latest_skew_ns"] > span:
            latest = None
        rows.append(
            [
                str(key[0]),
                str(key[1]),
                _ns(row["decision_ns"]),
                _ns(row["cutoff_ns"]),
                row["status"],
                row["flags"],
                row["proposal"],
                row["changed"],
                _ns(latest),
                _ns(row["minimum_age_ns"]),
                sensors,
                _ns(row["suggested_age_ns"]),
                _ns(row["suggested_skew_ns"]),
                _ns(row["hold_age_ns"]),
                row["repeated_proposal"],
                row["hold_fits"],
            ]
        )
    return {"summary": audit.summary, "streams": list(streams), "rows": rows}


def write_view(path: Path, audit: TimingAudit):
    template = Path(__file__).with_name("timing.html").read_text(encoding="utf-8")
    data = json.dumps(_pack(audit), ensure_ascii=True, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    path.write_text(template.replace("<!--SOURCE-->", data), encoding="utf-8")
