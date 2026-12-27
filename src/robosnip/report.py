"""Portable replays. No browser or network access is used to read a report."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import re
from importlib.resources import files
from pathlib import Path

from .reader import MAX_IMAGES, Document, _index, _seconds, capture
from .source import REVISION, _parts

LIMIT = 128 * 1024 * 1024
OPEN = '<script id="clip" type="application/json" data-sha256="'
CLOSE = "</script>"


def _validate(doc: Document) -> None:
    if doc.get("schema") != "robosnip/1":
        raise ValueError("unknown clip schema")
    begin = _index(doc["start"], "start")
    end = _index(doc["stop"], "stop")
    focus = _index(doc["focus"], "focus")
    n = end - begin
    if n != len(doc["rows"]) or not begin <= focus < end:
        raise ValueError("invalid clip window or focus")
    episode = _index(doc["episode"], "episode")
    fps = _seconds(doc["fps"], "frame rate")
    if not 0 < fps <= 1000:
        raise ValueError("invalid frame rate")
    source = doc["source"]
    if source["revision"] is not None:
        if not REVISION.fullmatch(source["revision"]) or len(_parts(source["dataset"])) != 2:
            raise ValueError("invalid Hub origin")
    elif source["dataset"] not in ("local", "synthetic"):
        raise ValueError("invalid local origin")
    if not isinstance(doc["tasks"], list) or any(not isinstance(t, str) for t in doc["tasks"]):
        raise ValueError("invalid tasks")
    if not doc["signals"] or not set(doc["signals"]) <= {"action", "observation.state"}:
        raise ValueError("invalid signals")
    for labels in doc["signals"].values():
        if (
            not isinstance(labels, list)
            or not 0 < len(labels) <= 4096
            or any(not isinstance(t, str) for t in labels)
        ):
            raise ValueError("invalid channel names")
    origin = _index(doc["rows"][0]["index"], "global index")
    for i, row in enumerate(doc["rows"]):
        if (
            _index(row["frame_index"], "frame") != i + begin
            or _index(row["episode_index"], "episode") != episode
            or _index(row["index"], "global index") != i + origin
            or abs(_seconds(row["timestamp"], "timestamp") * fps - i - begin) > 0.25
        ):
            raise ValueError("invalid row index or timestamp")
        for key, labels in doc["signals"].items():
            values = row[key]
            if (
                not isinstance(values, list)
                or len(values) != len(labels)
                or any(type(x) not in (float, int) or not math.isfinite(x) for x in values)
            ):
                raise ValueError("invalid signals")
    if not doc["cameras"] or len(doc["cameras"]) * n > MAX_IMAGES:
        raise ValueError("invalid number of video frames")
    seen = set()
    for cam in doc["cameras"]:
        if len(_parts(cam["key"])) != 1 or cam["key"] in seen or len(cam["frames"]) != n:
            raise ValueError("invalid or repeated camera")
        seen.add(cam["key"])
        _parts(cam["path"])
        offset = _seconds(cam["offset_s"], "offset")
        prev = -math.inf
        for j, pic in enumerate(cam["frames"]):
            now = _seconds(pic["time"], "PTS")
            expected = offset + doc["rows"][j]["timestamp"]
            if now <= prev or abs(now - expected) * fps > 0.25:
                raise ValueError("invalid camera timestamp")
            prev = now
            for digest in (pic["rgb_sha256"], pic["yuv420_sha256"]):
                if (digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest)) or pic[
                    "rgb_sha256"
                ] is None:
                    raise ValueError("invalid image hash")
            data = base64.b64decode(pic["image"], validate=True)
            if doc["width"] is None:
                if not data.startswith(bytes.fromhex("89504e470d0a1a0a")):
                    raise ValueError("expected a PNG")
            elif data[:4] != b"RIFF" or data[8:12] != b"WEBP":
                raise ValueError("expected a WebP")


def encode(doc: Document) -> bytes:
    """Serialize a captured document. Embed untrusted text as inert JSON."""
    _validate(doc)
    content = json.dumps(doc, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    sha = hashlib.sha256(content.encode()).hexdigest()
    data = f'{OPEN}{sha}">{content}{CLOSE}'
    template = files("robosnip").joinpath("viewer.html").read_text(encoding="utf-8")
    result = template.replace("<!--CLIP-->", data, 1).encode("utf-8")
    if len(result) > LIMIT:
        raise ValueError("report exceeds 128 MiB, reduce the clip")
    return result


def write(doc: Document, path: str | Path) -> Path:
    """Write a new standalone file. Never overwrite a user's report."""
    output = Path(path)
    payload = encode(doc)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    return output


def load(path: str | Path) -> Document:
    """Check payload and installed viewer match without executing the HTML.

    A checksum detects accidental edits, it does not authenticate a sender.
    """
    with Path(path).open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("report exceeds 128 MiB")
    _, _, rest = raw.partition(OPEN.encode())
    digest, _, rest = rest.partition(b'">')
    data, _, tail = rest.partition(CLOSE.encode())
    if not tail or hashlib.sha256(data).hexdigest().encode() != digest:
        raise ValueError("missing report or payload checksum mismatch")
    doc = json.loads(data)
    if encode(doc) != raw:
        raise ValueError("report differs from this version of the viewer")
    return doc


def check_source(doc: Document, dataset: str | Path, *, max_bytes: int = 64 * 1024**2) -> None:
    """Require identical records and decoded RGB hashes. Network only by explicit ID."""
    _validate(doc)
    local = Path(dataset).is_dir()
    if not local and (doc["source"]["dataset"] != dataset or not doc["source"]["revision"]):
        raise ValueError("supply the original public Hub ID or a local dataset copy")
    current = capture(
        dataset,
        doc["episode"],
        start=doc["start"],
        stop=doc["stop"],
        focus=doc["focus"],
        cameras=[c["key"] for c in doc["cameras"]],
        width=doc["width"],
        revision="main" if local else doc["source"]["revision"],
        max_bytes=max_bytes,
    )
    for key in ("fps", "tasks", "signals", "rows"):
        if key == "tasks" and doc.get("tasks_hidden") and doc["tasks"] == []:
            continue
        if doc[key] != current[key]:
            raise ValueError(f"source mismatch in {key}")
    for old, live in zip(doc["cameras"], current["cameras"], strict=True):
        for key in ("key", "path", "offset_s", "original"):
            if old[key] != live[key]:
                raise ValueError(f"source mismatch in {old['key']} {key}")
        for i, (a, b) in enumerate(zip(old["frames"], live["frames"], strict=True)):
            if a != b:
                label = f"{old['key']} frame {i + doc['start']}"
                if (
                    a["time"] == b["time"]
                    and a["yuv420_sha256"]
                    and a["yuv420_sha256"] == b["yuv420_sha256"]
                ):
                    raise ValueError(
                        f"native YUV matches but rendered image differs at {label}. "
                        f"Compare decoder and encoder versions {doc['rendering']} vs {current['rendering']}"
                    )
                raise ValueError(f"source, decoder or encoder differs at {label}")


def unpack(doc: Document, path: str | Path) -> None:
    """Write a machine-readable manifest, row table and one numbered folder per camera."""
    _validate(doc)
    root = Path(path)
    root.mkdir(parents=True, exist_ok=False)
    ext = "webp" if doc["width"] is not None else "png"
    tracks = []
    for j, cam in enumerate(doc["cameras"]):
        folder = f"camera-{j:02d}"
        (root / folder).mkdir()
        track = {**cam, "frames": []}
        for i, pic in enumerate(cam["frames"], doc["start"]):
            name = f"{folder}/{i:06d}.{ext}"
            (root / name).write_bytes(base64.b64decode(pic["image"], validate=True))
            track["frames"].append({**pic, "image": name})
        tracks.append(track)
    (root / "clip.json").write_text(
        json.dumps({**doc, "cameras": tracks}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    buf = io.StringIO(newline="")
    out = csv.writer(buf)
    keys = ["episode_index", "frame_index", "index", "timestamp"]
    labels = [f"{k}[{i}]" for k, names in doc["signals"].items() for i in range(len(names))]
    pts = [f"camera-{j:02d}.pts_s" for j in range(len(tracks))]
    out.writerow(keys + labels + pts)
    for i, row in enumerate(doc["rows"]):
        out.writerow(
            [row[k] for k in keys]
            + [v for k in doc["signals"] for v in row[k]]
            + [cam["frames"][i]["time"] for cam in tracks]
        )
    (root / "rows.csv").write_bytes(buf.getvalue().encode())


def trim(
    doc: Document,
    *,
    start: int | None = None,
    stop: int | None = None,
    focus: int | None = None,
    cameras: list[str] | None = None,
    hide_tasks: bool = False,
) -> Document:
    """Build a smaller replay without any dataset access or re-encoding."""
    from .reader import _select

    start = doc["start"] if start is None else start
    stop = doc["stop"] if stop is None else stop
    if not doc["start"] <= start < stop <= doc["stop"]:
        raise ValueError("choose a nonempty interval within the original clip")
    if focus is None:
        focus = doc["focus"] if start <= doc["focus"] < stop else start
    if not start <= focus < stop:
        raise ValueError("choose a focus within the new clip")
    keep = slice(start - doc["start"], stop - doc["start"])
    by_key = {track["key"]: track for track in doc["cameras"]}
    keys = _select(list(by_key), cameras)
    cameras_out = [{**by_key[key], "frames": by_key[key]["frames"][keep]} for key in keys]
    # Do not retain the omitted cameras' paths or the parent transfer ledger.
    origin = dict(doc["source"], files={}, requests=None, received_bytes=None)
    return dict(
        doc,
        source=origin,
        start=start,
        stop=stop,
        focus=focus,
        tasks=[] if hide_tasks else doc["tasks"],
        tasks_hidden=hide_tasks or doc.get("tasks_hidden", False),
        cameras=cameras_out,
        rows=doc["rows"][keep],
    )
