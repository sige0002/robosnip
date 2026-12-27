"""Extract the robot row and raw stereo images at a recorded policy start."""

from __future__ import annotations

import json
import tempfile
from bisect import bisect_left, bisect_right
from itertools import pairwise
from pathlib import Path

import av

from .inputs import _inputs, _sha
from .matching import match
from .video import _original


def _nonnegative(v):
    return type(v) is int and v >= 0


def sample_frames(recording, start, *, step_ns, count, tolerance_ns=0):
    """Choose distinct frames nearest an IMAGE time grid for offline clips.

    Times are exact integers. Ties go to the earlier image. Do not silently
    repeat an image or clamp a target beyond the recording to its last frame.
    This operates on the camera clock, not an online policy deadline.
    """
    frames = recording.frames
    if not _nonnegative(start) or start >= len(frames):
        raise ValueError("first image is outside the recording")
    if (
        not _nonnegative(step_ns)
        or step_ns == 0
        or not _nonnegative(count)
        or not 0 < count <= len(frames)
    ):
        raise ValueError("use a positive interval and a count within the number of frames")
    if not _nonnegative(tolerance_ns):
        raise ValueError("use a nonnegative image tolerance")
    selected = []
    for i in range(count):
        target = frames[start].stamp_ns + step_ns * i
        j = bisect_left(frames, target, lo=start, key=lambda frame: frame.stamp_ns)
        if j == len(frames):
            raise ValueError(f"image request {i} extends beyond the recording")
        if j > start and target - frames[j - 1].stamp_ns <= frames[j].stamp_ns - target:
            j -= 1
        if abs(frames[j].stamp_ns - target) > tolerance_ns:
            raise ValueError(f"image request {i} has no frame within tolerance")
        if selected and selected[-1].index == j:
            raise ValueError(f"image request {i} repeats a frame")
        selected.append(frames[j])
    return selected


def _clip(recordings, clocks, image, step_ms, count, within_ms):
    if not isinstance(image, tuple) or len(image) != 2 or image[0] not in recordings:
        raise ValueError("specify a loaded camera and starting frame")
    if not _nonnegative(step_ms) or not _nonnegative(within_ms):
        raise ValueError("specify --step-ms and a nonnegative image tolerance")
    serial, start = image
    rec = recordings[serial]
    timeline = clocks[serial]
    frames = sample_frames(
        rec, start, step_ns=step_ms * 1_000_000, count=count, tolerance_ns=within_ms * 1_000_000
    )
    lookup = {
        int(r["sample_id"]): r["frame_index"]
        for r in match(serial, rec.frames, timeline)
        if r["sample_id"] is not None
    }
    for f in frames:
        if f.index not in lookup:
            raise ValueError(f"camera {serial} frame {f.index} has no unique robot row")
    ids = [lookup[f.index] for f in frames]
    if any(a >= b for a, b in pairwise(ids)) or any(
        timeline.decisions_ms[a] >= timeline.decisions_ms[b] for a, b in pairwise(ids)
    ):
        raise ValueError("requested clip reverses robot row or policy time")
    selected = resolve(timeline.decisions_ms, timeline.skip_action, ids, (), 0)
    for i, (r, f) in enumerate(zip(selected.values(), frames, strict=True)):
        target = frames[0].stamp_ns + i * step_ms * 1_000_000
        del r["request_minus_start_ms"]
        r.update(image_stream=serial, image_target_ns=target, image_error_ns=f.stamp_ns - target)
    return selected


def resolve(decisions, skip, rows, offsets_ms, within_ms):
    if bool(rows) == bool(offsets_ms):
        raise ValueError("request either rows or time offsets")
    if not _nonnegative(within_ms) or (rows and within_ms != 0):
        raise ValueError("use a nonnegative tolerance in milliseconds with time offsets")
    if any(not _nonnegative(t) for t in [*rows, *offsets_ms]):
        raise ValueError("expected nonnegative integer rows or milliseconds")
    if offsets_ms and any(a >= b for a, b in pairwise(decisions)):
        raise ValueError("policy_start must increase strictly to resolve time offsets")
    selected = {}
    for value in rows or offsets_ms:
        if rows:
            i = value
            if i >= len(decisions):
                raise ValueError(f"row {i} outside trajectory")
            target = decisions[i]
        else:
            target = decisions[0] + value
            i = bisect_right(decisions, target) - 1
            if target - decisions[i] > within_ms:
                raise ValueError(
                    f"at {value} ms the preceding row is {target - decisions[i]} ms earlier"
                )
        if skip[i]:
            raise ValueError(f"row {i} has skip_action set")
        if i in selected:
            raise ValueError(f"more than one request selected row {i}")
        selected[i] = {
            "frame_index": i,
            "policy_start_ms": decisions[i],
            "offset_ms": decisions[i] - decisions[0],
            "request_minus_start_ms": target - decisions[i],
            "cameras": {},
        }
    return selected


def decode_selected(recording, indices):
    """Yield selected frames from the nearest complete preceding parameter sets."""
    needed = set(indices)
    spans = {}
    for f in recording.frames:
        if f.restart:
            start = f.index
        if f.index in needed:
            spans[start] = f.index + 1
    try:
        for first, end in spans.items():
            decoder = _original(recording, first, end)
            for i, frame in zip(range(first, end), decoder, strict=True):
                if (
                    frame.is_corrupt
                    or frame.pts != i
                    or (frame.width, frame.height, frame.format.name) != (2560, 720, "yuv420p")
                ):
                    raise ValueError(f"unexpected decoded HEVC frame {i}")
                if i in needed:
                    needed.remove(i)
                    yield i, frame
    except av.error.FFmpegError as exc:
        raise ValueError(f"HEVC decoding failed for camera {recording.serial}: {exc}") from exc
    if needed:
        raise ValueError(f"missing frame for camera {recording.serial}")


def _robot_rows(source, n, selected):
    import h5py

    with h5py.File(source, "r") as f:
        for group in ("action", "observation/robot_state"):
            if not isinstance(f.get(group), h5py.Group):
                raise ValueError(f"missing DROID {group} group")
            columns = {
                key: data
                for key, data in f[group].items()
                if isinstance(data, h5py.Dataset) and data.dtype.kind in "biuf"
            }
            if not columns or any(
                data.ndim not in (1, 2) or data.shape[0] != n for data in columns.values()
            ):
                raise ValueError(f"expected numeric robot columns with {n} rows in {group}")
            for i, row in selected.items():
                row[group] = {k: col[i].tolist() for k, col in columns.items()}


def _write(dest, recordings, clocks, selected, digest):
    report = {
        "schema": "robosnip.take.v1",
        "view": "raw_stereo",
        "trajectory_sha256": digest,
        "omitted_cameras": sorted(clocks.keys() - recordings.keys()),
        "sources": {},
        "rows": list(selected.values()),
    }
    for i in selected:
        (dest / f"row-{i:06d}").mkdir()
    for serial, source in sorted(recordings.items()):
        mapping = match(serial, source.frames, clocks[serial])
        by_sample = {}
        for i in selected:
            record = mapping[i]
            if record["sample_id"] is None:
                raise ValueError(f"camera {serial} row {i} is {record['status']}")
            by_sample[int(record["sample_id"])] = i
        for sample, frame in decode_selected(source, by_sample):
            i = by_sample[sample]
            record = mapping[i]
            receipt = {
                k: record[k]
                for k in ("sample_id", "svo_ns", "frame_received_ms", "status", "capture_ns")
            }
            receipt["nal_sha256"] = source.frames[sample].nal_sha256
            stereo = frame.to_image()
            for name, x in (("left", 0), ("right", 1280)):
                path = f"row-{i:06d}/{serial}-{name}.png"
                stereo.crop((x, 0, x + 1280, 720)).save(dest / path)
                receipt[name] = path
            selected[i]["cameras"][serial] = receipt
        if _sha(source.path) != source.source_sha256:
            raise ValueError(f"camera {serial} changed during extraction")
        report["sources"][serial] = {"indexed": source.indexed, "sha256": source.source_sha256}
    (dest / "rows.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def take(
    path,
    out,
    *,
    trajectory=None,
    rows=(),
    offsets_ms=(),
    within_ms=0,
    image=None,
    step_ms=None,
    count=None,
):
    """Write matched raw stereo PNGs and robot values. All requests must succeed.

    Offsets start at the first policy_start, including skipped rows. Use the
    immediately preceding or exact row. Never select a later action or cross
    a skipped action to fill a gap. In this mode tolerance applies to policy_start.
    For offline image clips use image=(serial, first_frame), step_ms and
    count. Tolerance then applies to the anchor camera's nearest IMAGE time.
    """
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"{out} already exists. Use a new output directory")
    recordings, clocks, trajectory, digest = _inputs(path, trajectory)
    if not clocks:
        raise ValueError("take needs a trajectory.h5 with action and state")
    timeline = next(iter(clocks.values()))
    rows, offsets_ms = tuple(rows), tuple(offsets_ms)
    if image is not None:
        if rows or offsets_ms:
            raise ValueError("use only one of rows, offsets or an image clip")
        selected = _clip(recordings, clocks, image, step_ms, count, within_ms)
    else:
        if step_ms is not None or count is not None:
            raise ValueError("step and count require an image clip")
        selected = resolve(timeline.decisions_ms, timeline.skip_action, rows, offsets_ms, within_ms)
    _robot_rows(trajectory, len(timeline.decisions_ms), selected)
    if _sha(trajectory) != digest:
        raise ValueError("trajectory.h5 changed during extraction")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        report = _write(stage, recordings, clocks, selected, digest)
        stage.rename(out)
    return report
