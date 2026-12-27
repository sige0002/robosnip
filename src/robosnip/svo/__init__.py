"""Export checked raw stereo video and exact timestamp joins for legacy DROID files."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from .clips import DroidClips
from .inputs import _inputs, _sha
from .matching import match, summary
from .snapshots import sample_frames, take
from .stream import Frame, Recording, scan
from .video import export_video, pts

__all__ = ["DroidClips", "Frame", "Recording", "export_svo", "sample_frames", "scan", "take"]


def _save_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _export(path, dest, trajectory, pixels, index_only, preview):
    recordings, clocks, trajectory, h5_sha = _inputs(path, trajectory)
    if preview and (not clocks or index_only):
        raise ValueError("preview requires trajectory.h5 and video export")

    raw = dest / "raw"
    if not index_only:
        raw.mkdir()
    summary_by_camera = {}
    alignment = []
    frames = []
    attention = []
    for serial, recording in sorted(recordings.items()):
        seq = recording.frames
        data = {
            "source_sha256": recording.source_sha256,
            "indexed": recording.indexed,
            "frames": len(seq),
            "header_rate": recording.nominal_rate,
            "first_ns": seq[0].stamp_ns,
            "last_ns": seq[-1].stamp_ns,
        }
        summary_by_camera[serial] = data
        if not recording.indexed:
            attention.append(f"{serial}: no footer. Only the complete recorded prefix is known")
        for f in seq:
            frames.append(
                {
                    "stream": serial,
                    "sample_id": f.index,
                    "svo_ns": f.stamp_ns,
                    "pts_us": pts(recording, f),
                    "key": f.key,
                    "record_offset": f.offset,
                    "packet_bytes": f.size,
                    "nal_sha256": f.nal_sha256,
                }
            )
        if clocks:
            rows = match(serial, seq, clocks[serial])
            alignment.extend(rows)
            data.update(summary(rows, len(seq)))
            if data["first_index_disagreement"] is not None or data["not_assigned_svo_frames"]:
                attention.append(
                    f"{serial}: HDF5 rows and SVO frames are not interchangeable by index"
                )
        if not index_only:
            path_mp4 = raw / (serial + ".mp4")
            export_video(recording, path_mp4, pixels=pixels)
            data["mp4_sha256"] = _sha(path_mp4)
            ms = [f.stamp_ns // 1_000_000 for f in seq]
            (raw / (serial + "_timestamps.json")).write_text(
                json.dumps(ms) + "\n", encoding="utf-8"
            )
        if _sha(recording.path) != recording.source_sha256:
            raise ValueError(f"camera {serial} changed during export")

    omitted = sorted(clocks.keys() - recordings.keys())
    if omitted:
        attention.append("HDF5 cameras outside this export: " + ", ".join(omitted))
    _save_csv(dest / "frames.csv", frames)
    report = {
        "schema": "robosnip.svo.v1",
        "view": "raw_stereo",
        "cameras": summary_by_camera,
        "trajectory_sha256": h5_sha,
        "omitted_cameras": omitted,
        "verified": "structure" if index_only else ("packets_and_pixels" if pixels else "packets"),
        "attention": attention,
    }
    if alignment:
        alignment.sort(key=lambda r: (r["frame_index"], r["stream"]))
        _save_csv(dest / "alignment.csv", alignment)
        active = [r for r in alignment if not r["skip_action"]]
        if active:
            _save_csv(dest / "training.csv", active)
        report["active_decisions"] = len(active) // len(recordings)
        report["active_incomplete"] = len(
            {r["frame_index"] for r in active if r["sample_id"] is None}
        )
        if preview:
            from .preview import write_preview

            write_preview(dest, recordings, alignment)
    (dest / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def export_svo(path, out, *, trajectory=None, pixels=False, index_only=False, preview=False):
    """Check one camera or a DROID episode. Never modify a supplied MP4 or SVO.

    The raw MP4 is a new side-by-side stereo recording, without geometric
    correction. HDF5 rows are joined only on unique millisecond timestamps.
    """
    if pixels and index_only:
        raise ValueError("pixel verification requires video export")
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"{out} already exists. Use a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        report = _export(path, stage, trajectory, pixels, index_only, preview)
        stage.rename(out)
    return report
