"""Read explicit provenance instead of guessing sample times from a frame rate."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

from .audit import Selection
from .index import Observation

_BASE = {"episode_index", "stream", "sample_id"}
_SELECTED = _BASE | {"frame_index", "decision_ns"}
_OBSERVED = _BASE | {"capture_ns", "available_ns"}
_COLUMNS = _SELECTED | _OBSERVED | {"not_before_ns"}


def _names(names, required):
    if len(set(names)) != len(names):
        raise ValueError("duplicate timing column")
    missing = required.difference(names)
    if missing:
        raise ValueError(
            f"missing timing columns {', '.join(sorted(missing))}. "
            "Use a source trace. Nominal timestamps and video PTS alone cannot prove availability."
        )


def _table(path: Path, required: set[str]) -> Iterator[dict]:
    if path.suffix.lower() == ".parquet":
        with pq.ParquetFile(path) as f:
            names = f.schema_arrow.names
            _names(names, required)
            for batch in f.iter_batches(columns=sorted(_COLUMNS.intersection(names))):
                yield from batch.to_pylist()
        return
    if path.suffix.lower() != ".csv":
        raise ValueError("expected CSV, Parquet, or a raw DROID trajectory.h5")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f, strict=True)
        try:
            _names(rows.fieldnames or [], required)
            for record in rows:
                if None in record or None in record.values():
                    raise ValueError(f"wrong column count on line {rows.line_num}")
                yield record
        except csv.Error as exc:
            raise ValueError(f"invalid timing CSV near line {rows.line_num}") from exc


def _int(row, key, optional=False):
    value = row.get(key)
    if optional and value in (None, ""):
        return None
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch("[0-9]{1,19}", value):
        return int(value)
    raise ValueError(f"{key} requires an integer, got {value!r}")


def _id(row):
    value = row["sample_id"]
    if value in ("", None):
        return None
    if type(value) is int:
        return str(value)
    if isinstance(value, str):
        return value
    raise ValueError("sample_id must be text or an integer")


def _source(row):
    return Observation(
        _int(row, "episode_index"),
        row["stream"],
        _id(row),
        _int(row, "capture_ns"),
        _int(row, "available_ns", True),
        _int(row, "not_before_ns", True),
    )


def read_trace(path: Path, observations: Path | None = None):
    """Read a single trace or a selections file and complete observation catalog."""
    path = Path(path)
    if path.suffix.lower() in {".h5", ".hdf5"}:
        if observations is not None:
            raise ValueError("raw DROID already contains its camera observations")
        return _droid(path)
    decisions = []
    embedded = {}
    for row in _table(path, _SELECTED if observations is not None else _SELECTED | _OBSERVED):
        item = Selection(
            _int(row, "episode_index"),
            _int(row, "frame_index"),
            _int(row, "decision_ns"),
            row["stream"],
            _id(row),
        )
        decisions.append(item)
        if observations is None and item.sample_id is not None:
            sample = _source(row)
            key = (item.episode_index, item.stream, item.sample_id)
            if embedded.setdefault(key, sample) != sample:
                raise ValueError(f"conflicting observation times for {key}")
    if observations is not None:
        sources = [_source(row) for row in _table(Path(observations), _OBSERVED)]
        kind = "catalog"
    else:
        sources = list(embedded.values())
        kind = "selected_only"
    return decisions, sources, {"kind": kind}


def _droid(path):
    try:
        import h5py
    except ImportError as exc:
        raise ValueError("install robosnip[droid] for raw DROID trajectories") from exc

    decisions = []
    sources = []
    with h5py.File(path, "r") as f:

        def array(key, *, flag=False):
            value = f.get("observation/timestamp/" + key)
            if (
                not isinstance(value, h5py.Dataset)
                or value.ndim != 1
                or value.dtype.kind not in ("b" if flag else "iu")
            ):
                raise ValueError(f"missing or invalid DROID timestamp column {key}")
            return value[:].tolist()

        policy = array("control/policy_start")
        skip = array("skip_action", flag=True)
        group = f.get("observation/timestamp/cameras")
        if not isinstance(group, h5py.Group):
            raise ValueError("missing DROID cameras")
        cameras = sorted(
            k.removesuffix("_estimated_capture") for k in group if k.endswith("_estimated_capture")
        )
        if not cameras or {
            k.removesuffix("_read_end") for k in group if k.endswith("_read_end")
        } != set(cameras):
            raise ValueError("DROID requires estimated_capture and read_end for every camera")
        for name in cameras:
            capture = array(f"cameras/{name}_estimated_capture")
            grabbed = array(f"cameras/{name}_read_end")
            for frame, (t, skipped, stamp, lo) in enumerate(
                zip(policy, skip, capture, grabbed, strict=True)
            ):
                if skipped:
                    continue
                # grab() has finished at read_end. Pixel retrieval happens
                # afterwards and the observation exists by policy_start.
                decisions.append(Selection(0, frame, t * 1_000_000, name, str(frame)))
                sources.append(
                    Observation(
                        0, name, str(frame), stamp * 1_000_000, t * 1_000_000, lo * 1_000_000
                    )
                )
    return (
        decisions,
        sources,
        {"kind": "droid", "skipped": sum(skip), "source_rows": len(policy), "cameras": cameras},
    )
