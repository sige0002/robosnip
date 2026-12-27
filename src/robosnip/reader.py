"""Read a row-addressed LeRobot v3 window and decode matching video samples."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import av
import PIL
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from .source import Source

MAX_IMAGES = 1800
MAX_INLINE = 96 * 1024 * 1024
META = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
KEYS = ("episode_index", "frame_index", "index", "timestamp")
Document = dict[str, Any]


def _index(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _seconds(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"expected nonnegative finite {label}")
    return value


def _rows(
    source: Source, name: str, episode: int, keys: list[str], *, start=0, end=None
) -> list[Document]:
    """Skip complete row groups by episode statistics when available."""
    result = []
    with source.open(name) as handle, pq.ParquetFile(handle, pre_buffer=False) as table:
        names = table.schema_arrow.names
        if missing := set(keys) - set(names):
            raise ValueError(f"missing column(s) in {name}: {', '.join(sorted(missing))}")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate columns in {name}")
        col = table.schema.names.index("episode_index")
        for group in range(table.num_row_groups):
            stats = table.metadata.row_group(group).column(col).statistics
            if stats and stats.has_min_max and not stats.min <= episode <= stats.max:
                continue
            part = table.read_row_group(group, columns=keys, use_threads=False)
            mask = pc.equal(part["episode_index"], episode)
            if end is not None:
                within = pc.and_(
                    pc.greater_equal(part["frame_index"], start), pc.less(part["frame_index"], end)
                )
                mask = pc.and_(mask, within)
            result.extend(part.filter(mask).to_pylist())
            if len(result) > (1 if end is None else end - start):
                raise ValueError(f"duplicate episode or frame in {name}")
    return result


def _episode(source: Source, meta: Document, episode: int, cameras: list[str]) -> Document:
    keys = [
        "episode_index",
        "length",
        "tasks",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
    ]
    keys += [
        f"videos/{cam}/{key}"
        for cam in cameras
        for key in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    ]
    group = _index(meta.get("chunks_size", 1000), "chunks_size")
    if not group:
        raise ValueError("zero chunk size")
    for i in range(episode + 1):
        name = META.format(chunk_index=i // group, file_index=i % group)
        records = _rows(source, name, episode, keys)
        if records:
            item = records[0]
            _index(item["length"], "length")
            lo = _index(item["dataset_from_index"], "dataset_from_index")
            if (
                not item["length"]
                or _index(item["dataset_to_index"], "dataset_to_index") - lo != item["length"]
            ):
                raise ValueError("episode length disagrees with dataset index interval")
            return item
    raise ValueError(f"episode {episode} is missing")


def _select(keys: list[str], labels: list[str] | None) -> list[str]:
    if not keys:
        raise ValueError("no MP4 video features in dataset")
    if not labels:
        return keys
    selected = []
    for name in labels:
        options = [name] if name in keys else [key for key in keys if key.endswith("." + name)]
        if len(options) != 1 or options[0] in selected:
            raise ValueError(
                f"unknown, ambiguous or repeated camera {name!r}, choose from {', '.join(keys)}"
            )
        selected.append(options[0])
    return selected


def _signals(meta: Document) -> tuple[list[str], dict[str, list[str]]]:
    columns = []
    labels = {}
    for key in ["action", "observation.state"]:
        spec = meta["features"].get(key)
        if not spec:
            continue
        shape = spec["shape"]
        if len(shape) != 1 or not 0 < _index(shape[0], "channel count") <= 4096:
            raise ValueError(f"expected a vector for {key}")
        n = shape[0]
        names = spec.get("names")
        if isinstance(names, dict):
            names = names.get("motors")
        if (
            not isinstance(names, list)
            or len(names) != n
            or not all(isinstance(k, str) for k in names)
        ):
            names = [f"{key}[{i}]" for i in range(n)]
        labels[key] = names
        columns.append(key)
    if not columns:
        raise ValueError("expected action or observation.state vectors")
    return columns, labels


def _data(
    source: Source, item: Document, start: int, end: int, names: dict[str, list[str]], fps: float
) -> list[Document]:
    name = DATA.format(
        chunk_index=_index(item["data/chunk_index"], "chunk_index"),
        file_index=_index(item["data/file_index"], "file_index"),
    )
    rows = _rows(source, name, item["episode_index"], [*KEYS, *names], start=start, end=end)
    if len(rows) != end - start:
        raise ValueError(f"missing rows in {name}, expected {end - start}, found {len(rows)}")
    for i, row in enumerate(rows, start):
        if (
            _index(row["frame_index"], "frame_index") != i
            or _index(row["index"], "index") != i + item["dataset_from_index"]
        ):
            raise ValueError("row order or global index disagrees with episode metadata")
        ts = _seconds(row["timestamp"], "frame timestamp")
        if abs(ts * fps - i) > 0.25:
            raise ValueError(f"timestamp at row {i} differs by over a quarter frame")
        for key, labels in names.items():
            vector = row[key]
            if (
                not isinstance(vector, list)
                or len(vector) != len(labels)
                or not all(type(x) in (float, int) and math.isfinite(x) for x in vector)
            ):
                raise ValueError(f"invalid {key} vector at frame {i}")
    return rows


def _pictures(
    source: Source,
    item: Document,
    cam: str,
    rows: list[Document],
    fps: float,
    width: int | None,
    remaining: int,
) -> Document:
    prefix = "videos/" + cam + "/"
    name = VIDEO.format(
        video_key=cam,
        chunk_index=_index(item[prefix + "chunk_index"], "chunk_index"),
        file_index=_index(item[prefix + "file_index"], "file_index"),
    )
    first = _seconds(item[prefix + "from_timestamp"], "video start")
    last = _seconds(item[prefix + "to_timestamp"], "video end")
    if abs((last - first) * fps - item["length"]) > 0.25:
        raise ValueError(f"{cam} metadata and episode length disagree")
    expected = [first + r["timestamp"] for r in rows]
    images = []
    with source.video(name) as handle, av.open(handle, format="mp4", mode="r") as container:
        if len(container.streams.video) != 1:
            raise ValueError("each camera must have exactly one video track")
        stream = container.streams.video[0]
        if stream.time_base is None or stream.time_base <= 0:
            raise ValueError("invalid MP4 clock")
        codec = stream.cctx if hasattr(stream, "cctx") else stream.codec_context
        if codec.width * codec.height > 16_777_216:
            raise ValueError("video dimensions exceed the clip reader limit")
        scale = float(stream.time_base)
        # A backward keyframe seek is only a starting point. Every decoded
        # presentation timestamp must still agree with the actual table row.
        container.seek(
            math.floor(expected[0] / scale), stream=stream, backward=True, any_frame=False
        )
        prev = -math.inf
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"{cam} has an untimed frame")
            when = float(frame.pts * frame.time_base)
            if when <= prev:
                raise ValueError(f"{cam} has non-increasing presentation times")
            prev = when
            seconds = expected[len(images)]
            if not images and (seconds - when) * fps > 0.5:
                continue
            if abs(when - seconds) * fps > 0.25:
                raise ValueError(f"{cam} video time {when:.7f} disagrees with row at {seconds:.7f}")
            # Native 4:2:0 pixels help diagnose RGB differences between libswscale versions.
            native = None
            if (
                frame.format.name in ("yuv420p", "yuvj420p")
                and frame.width % 2 == frame.height % 2 == 0
            ):
                native = hashlib.sha256(frame.to_ndarray().tobytes()).hexdigest()
            image = frame.to_image()
            rgb_hash = hashlib.sha256(image.tobytes()).hexdigest()
            original = list(image.size)
            buf = io.BytesIO()
            if width is None:
                image.save(buf, format="PNG")
            else:
                image.thumbnail((width, width), Image.Resampling.LANCZOS)
                image.save(buf, format="WEBP", quality=72, method=3)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            remaining -= len(encoded)
            if remaining < 0:
                raise ValueError(
                    "clip exceeds 96 MiB inline, reduce the duration, width or cameras"
                )
            images.append(dict(time=when, rgb_sha256=rgb_hash, yuv420_sha256=native, image=encoded))
            if len(images) == len(rows):
                break
    if len(images) != len(rows):
        raise ValueError(
            f"incomplete {source.repo or 'local'}@{source.revision or 'local'} {name}, "
            f"episode {item['episode_index']} needs PTS {expected[len(images)]:.7f} s, "
            f"got {len(images)} of {len(rows)} frames. Run robosnip audit to check file boundaries"
        )
    return dict(key=cam, path=name, offset_s=first, original=original, frames=images)


def _metadata(source: Source, cameras: list[str] | None):
    with source.open("meta/info.json") as stream:
        meta = json.load(stream)
    if str(meta["codebase_version"]) not in ("v3.0", "v3.1"):
        raise ValueError("expected LeRobot v3 metadata")
    if meta.get("data_path") != DATA or meta.get("video_path") != VIDEO:
        raise ValueError("only standard LeRobot v3 Parquet and MP4 paths are supported")
    if not _index(meta["total_episodes"], "total_episodes"):
        raise ValueError("no episodes")
    fps = _seconds(meta["fps"], "frame rate")
    if not 0 < fps <= 1000:
        raise ValueError("unsupported frame rate")
    choices = [k for k, v in meta["features"].items() if v.get("dtype") == "video"]
    selected = _select(choices, cameras)
    return meta, fps, selected


def capture(
    dataset: str | Path,
    episode: int,
    *,
    start: int | None = None,
    stop: int | None = None,
    focus: int | None = None,
    cameras: list[str] | None = None,
    width: int | None = 480,
    revision: str = "main",
    max_bytes: int = 64 * 1024**2,
) -> Document:
    """Read [start, stop) by episode frame index. The default span is two seconds.

    With only focus, take about one second either side of the selected frame.
    Set width=None to embed decoded full-size RGB pixels as PNGs. Dataset
    arguments may be public Hub IDs or local, self-contained roots.
    """
    _index(episode, "episode")
    if start is not None:
        _index(start, "start")
    if focus is not None:
        _index(focus, "focus")
    if width is not None and not 96 <= _index(width, "width") <= 1920:
        raise ValueError("preview width must be 96 to 1920")
    with Source(dataset, revision, max_bytes) as source:
        meta, fps, selected = _metadata(source, cameras)
        if episode >= meta["total_episodes"]:
            raise ValueError("episode index outside dataset")
        item = _episode(source, meta, episode, selected)
        if start is None:
            if focus is not None and stop is None:
                radius = max(1, round(fps))
                start, stop = max(0, focus - radius), min(focus + radius, item["length"])
            else:
                start = 0
        if stop is None:
            stop = min(start + max(1, round(fps * 2)), item["length"])
        if not start < _index(stop, "stop") <= item["length"]:
            raise ValueError(f"choose a nonempty interval within 0:{item['length']}")
        if focus is None:
            focus = start
        if not start <= _index(focus, "focus") < stop:
            raise ValueError("the focus frame must be inside the selected window")
        if (stop - start) * len(selected) > MAX_IMAGES:
            raise ValueError("reduce the window or camera count to at most 1800 camera frames")
        _, names = _signals(meta)
        rows = _data(source, item, start, stop, names, fps)
        remaining = MAX_INLINE
        tracks = []
        for cam in selected:
            camera = _pictures(source, item, cam, rows, fps, width, remaining)
            remaining -= sum(len(f["image"]) for f in camera["frames"])
            tracks.append(camera)
        tasks = item.get("tasks") or []
        if not isinstance(tasks, list) or any(not isinstance(t, str) for t in tasks):
            raise ValueError("expected a list of task descriptions")
        return dict(
            schema="robosnip/1",
            source=source.summary(),
            rendering=dict(
                pyav=av.__version__,
                pillow=PIL.__version__,
                libswscale=".".join(map(str, av.library_versions.get("libswscale", ()))),
            ),
            episode=episode,
            tasks=tasks,
            start=start,
            stop=stop,
            focus=focus,
            fps=fps,
            width=width,
            signals=names,
            rows=rows,
            cameras=tracks,
        )
