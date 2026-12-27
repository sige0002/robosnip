"""Match the camera's IMAGE time to HDF5, preserving unresolved rows."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

_MS = 1_000_000


@dataclass(frozen=True)
class Timeline:
    received_ms: list[int]
    skip_action: list[bool]
    captures_ms: list[int]
    reads_ms: list[int]
    decisions_ms: list[int]
    read_starts_ms: list[int] | None = None


def read_timelines(path: Path):
    try:
        import h5py
    except ImportError as exc:
        raise ValueError("install robosnip[droid] to match trajectory.h5") from exc

    with h5py.File(path, "r") as f:
        base = "observation/timestamp/"

        def column(name, flags=False):
            data = f.get(base + name)
            if (
                not isinstance(data, h5py.Dataset)
                or data.ndim != 1
                or data.dtype.kind not in ("b" if flags else "ui")
            ):
                raise ValueError(f"expected DROID column {name}")
            values = data[:].tolist()
            if not values or (not flags and any(x < 0 or x * _MS >= 2**63 for x in values)):
                raise ValueError(f"invalid timestamps in {name}")
            return values

        group = f.get(base + "cameras")
        if not isinstance(group, h5py.Group):
            raise ValueError("missing DROID camera timestamps")
        cams = [k.removesuffix("_frame_received") for k in group if k.endswith("_frame_received")]
        if not cams or not all(c.isascii() and c.isdecimal() for c in cams):
            raise ValueError("expected numeric DROID camera serials with frame_received")
        decisions = column("control/policy_start")
        skip = column("skip_action", True)
        result = {}
        for name in sorted(cams):
            root = "cameras/" + name
            received = column(root + "_frame_received")
            captures = column(root + "_estimated_capture")
            reads = column(root + "_read_end")
            starts = column(root + "_read_start") if root + "_read_start" in f[base] else None
            if starts is not None and len(starts) != len(decisions):
                raise ValueError("DROID read_start has a different length")
            if any(len(v) != len(decisions) for v in [received, captures, reads, skip]):
                raise ValueError("DROID columns have different lengths")
            result[name] = Timeline(received, skip, captures, reads, decisions, starts)
    return result


def match(serial, frames, timeline):
    """Only singleton matches within this camera are assigned."""
    by_ms = defaultdict(list)
    for frame in frames:
        by_ms[frame.stamp_ns // _MS].append(frame)
    counts = Counter(timeline.received_ms)
    rows = []
    for i, stamp in enumerate(timeline.received_ms):
        candidates = by_ms.get(stamp, [])
        frame = None
        if not candidates:
            status = "missing"
        elif len(candidates) != 1 or counts[stamp] != 1:
            status = "ambiguous"
        else:
            frame = candidates[0]
            status = "same_index" if i == frame.index else "shifted"
        rows.append(
            {
                "episode_index": 0,
                "frame_index": i,
                "decision_ns": timeline.decisions_ms[i] * _MS,
                "stream": serial,
                "sample_id": str(frame.index) if frame else None,
                "capture_ns": timeline.captures_ms[i] * _MS,
                "not_before_ns": timeline.reads_ms[i] * _MS,
                "available_ns": timeline.decisions_ms[i] * _MS,
                "skip_action": timeline.skip_action[i],
                "status": status,
                "frame_received_ms": stamp,
                "index_minus_received_ms": (
                    frames[i].stamp_ns // _MS - stamp if i < len(frames) else None
                ),
                "svo_ns": frame.stamp_ns if frame else None,
                "svo_candidates": len(candidates),
                "h5_candidates": counts[stamp],
            }
        )
    partners = {int(r["sample_id"]): r["frame_index"] for r in rows if r["sample_id"] is not None}
    for i, row in enumerate(rows):
        partner = partners.get(i)
        row["index_h5_row"] = partner
        row["index_read_start_minus_policy_ms"] = (
            timeline.read_starts_ms[partner] - timeline.decisions_ms[i]
            if partner is not None and timeline.read_starts_ms is not None
            else None
        )
    return rows


def summary(rows, n):
    counts = Counter(r["status"] for r in rows)
    active = [r for r in rows if not r["skip_action"]]
    deltas = [
        r["index_minus_received_ms"]
        for r in active
        if r["status"] == "shifted" and r["index_minus_received_ms"] is not None
    ]
    return {
        "h5_rows": len(rows),
        "status": dict(counts),
        "not_assigned_svo_frames": n - counts["same_index"] - counts["shifted"],
        "active_rows": len(active),
        "active_shifted": sum(r["status"] == "shifted" for r in active),
        "active_shifted_index_error_ms": {
            "comparable": len(deltas),
            "earlier": sum(d < 0 for d in deltas),
            "later": sum(d > 0 for d in deltas),
            "min": min(deltas, default=None),
            "max": max(deltas, default=None),
            "median_abs": median(map(abs, deltas)) if deltas else None,
            "index_read_after_policy": sum(
                r["status"] == "shifted"
                and r["index_read_start_minus_policy_ms"] is not None
                and r["index_read_start_minus_policy_ms"] > 0
                for r in active
            ),
        },
        "active_unresolved": sum(r["sample_id"] is None for r in active),
        "active_index_read_after_policy": sum(
            r["index_read_start_minus_policy_ms"] is not None
            and r["index_read_start_minus_policy_ms"] > 0
            for r in active
        ),
        "first_index_disagreement": next(
            (r["frame_index"] for r in rows if r["status"] != "same_index"), None
        ),
    }
