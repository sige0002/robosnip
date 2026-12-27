"""Check episode-to-MP4 assignments without reading a single action row."""

from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from pathlib import Path

import av
import pyarrow.parquet as pq

from .mp4 import Unsupported, sample_count
from .reader import META, VIDEO, Document, _index, _metadata, _seconds
from .source import Source


def _intervals(source, meta, fps, cameras, overrides, check_layout):
    fields = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    keys = ["episode_index", "length"] + [f"videos/{c}/{k}" for c in cameras for k in fields]
    total = meta["total_episodes"]
    group = _index(meta.get("chunks_size", 1000), "chunks_size")
    if not group:
        raise ValueError("zero chunk size")
    spans = defaultdict(list)
    seen = set()
    for i in range(total):
        name = META.format(chunk_index=i // group, file_index=i % group)
        f = BytesIO(overrides[name]) if name in overrides else source.open(name)
        with f, pq.ParquetFile(f, pre_buffer=False) as table:
            if not table.metadata.num_rows or set(keys) - set(table.schema_arrow.names):
                raise ValueError(f"missing episode metadata in {name}")
            for batch in table.iter_batches(columns=keys, batch_size=2048, use_threads=False):
                for rec in batch.to_pylist():
                    ep = _index(rec["episode_index"], "episode")
                    count = _index(rec["length"], "length")
                    if ep in seen or ep >= total or not count:
                        raise ValueError(f"invalid or repeated episode {ep} in {name}")
                    seen.add(ep)
                    for cam in cameras:
                        chunk, number, lo, hi = [rec[f"videos/{cam}/{k}"] for k in fields]
                        a = _seconds(lo, "video start") * fps
                        b = _seconds(hi, "video end") * fps
                        key = (cam, _index(chunk, "chunk"), _index(number, "file"))
                        spans[key].append(
                            dict(
                                episode=ep,
                                first=round(a),
                                end=round(b),
                                length=count,
                                start_s=lo,
                                stop_s=hi,
                                clock_error_ms=max(abs(a - round(a)), abs(b - round(b)))
                                * 1000
                                / fps,
                                on_grid=abs(a - round(a)) <= 0.25
                                and abs(b - round(b)) <= 0.25
                                and abs(b - a - count) <= 0.25,
                            )
                        )
        if len(seen) == total:
            break
    if len(seen) != total:
        raise ValueError("incomplete episode metadata")
    if check_layout:
        next_name = META.format(chunk_index=(i + 1) // group, file_index=(i + 1) % group)
        try:
            with source.open(next_name) as extra:
                extra.read(1)
        except FileNotFoundError:
            pass
        else:
            raise ValueError(f"unexpected metadata shard after all declared episodes: {next_name}")
        # Check file order as well as placement within each MP4. This is only
        # meaningful for a dataset written in increasing episode order.
        assignments = defaultdict(dict)
        for (cam, chunk, number), runs in spans.items():
            for row in runs:
                assignments[cam][row["episode"]] = ((chunk, number, row["first"]), row)
        for camera in assignments.values():
            for ep in range(1, total):
                prev, left = camera[ep - 1]
                curr, right = camera[ep]
                if curr < prev:
                    left.setdefault("order_with", []).append(ep)
                    right.setdefault("order_with", []).append(ep - 1)
    return spans


def _header(source, path, fps, mode):
    if mode != "pyav":
        with source.open(path) as handle:
            try:
                return sample_count(handle, fps), "sparse"
            except Unsupported:
                if mode == "sparse":
                    raise ValueError(
                        f"unsupported sparse MP4 layout in {path}, try --headers auto"
                    ) from None
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
    with source.video(path) as f:
        # Keep missing-file errors outside PyAV's callback boundary.
        f.read(1)
        f.seek(0)
        return _count(f, path, fps), "pyav"


def _count(f, path, fps):
    with av.open(f, format="mp4", mode="r") as input_file:
        if len(input_file.streams.video) != 1:
            raise ValueError(f"expected exactly one video track in {path}")
        track = input_file.streams.video[0]
        if (
            not track.frames
            or track.start_time != 0
            or not track.average_rate
            or (abs(float(track.average_rate) - fps) > 1e-5 * fps)
        ):
            raise ValueError(f"expected a zero-start, counted {fps} fps video in {path}")
        return track.frames


def _scan(
    source,
    meta,
    fps,
    selected,
    mode,
    *,
    overrides=None,
    counted=(),
    check_layout=False,
    clock_ms=None,
):
    if clock_ms is not None:
        _seconds(clock_ms, "clock tolerance in milliseconds")
    spans = _intervals(source, meta, fps, selected, overrides or {}, check_layout)
    cache = {h["path"]: (h["frames"], h["reader"]) for h in counted}

    def inspect(path):
        # A review reuses header counts from its own fresh, pinned scan.
        return cache[path] if path in cache else _header(source, path, fps, mode)

    evidence, headers = [], []
    ordered = sorted(spans)
    for i, key in enumerate(ordered):
        camera, chunk, number = key
        path = VIDEO.format(video_key=camera, chunk_index=chunk, file_index=number)
        count, reader = inspect(path)
        runs = sorted(spans[key], key=lambda r: r["first"])
        headers.append(
            dict(
                path=path,
                frames=count,
                reader=reader,
                first_assigned=runs[0]["first"],
                max_end=max(r["end"] for r in runs),
            )
        )
        # A pair of overlapping authored intervals implicates both episodes.
        overlap = {}
        prior = None
        for run in runs:
            if prior is not None and prior["end"] > run["first"]:
                overlap.setdefault(prior["episode"], run["episode"])
                overlap.setdefault(run["episode"], prior["episode"])
            if prior is None or run["end"] > prior["end"]:
                prior = run
        for run in runs:
            reasons = []
            if not run["on_grid"] or run["end"] - run["first"] != run["length"]:
                reasons.append("clock_or_length")
            if clock_ms is not None and run["clock_error_ms"] > clock_ms:
                reasons.append("clock_tolerance")
            if "order_with" in run:
                reasons.append("assignment_order")
            if run["episode"] in overlap:
                reasons.append("overlap")
            if run["end"] > count:
                reasons.append("past_end")
            if not reasons:
                continue
            detail = dict(
                episode=run["episode"],
                camera=camera,
                path=path,
                reasons=reasons,
                first=run["first"],
                end=run["end"],
                video_frames=count,
            )
            if "overlap" in reasons:
                detail["overlap_example"] = overlap[run["episode"]]
            if "assignment_order" in reasons:
                detail["order_with"] = run["order_with"]
            if "clock_tolerance" in reasons:
                detail["clock_error_ms"] = run["clock_error_ms"]
            if "clock_or_length" in reasons:
                detail.update(
                    length=run["length"],
                    from_timestamp=run["start_s"],
                    to_timestamp=run["stop_s"],
                )
            if (
                reasons == ["past_end"]
                and run["first"] == count
                and run is runs[-1]
                and i + 1 < len(ordered)
                and ordered[i + 1][0] == camera
            ):
                _, nc, nf = ordered[i + 1]
                linked = (nc == chunk and nf == number + 1) or (
                    nc == chunk + 1 and nf == 0 and number + 1 == meta.get("chunks_size", 1000)
                )
                ahead = min(spans[ordered[i + 1]], key=lambda v: v["first"])
                if (
                    linked
                    and ahead["first"] == run["length"]
                    and ahead["on_grid"]
                    and ahead["episode"] == run["episode"] + 1
                ):
                    detail["candidate"] = dict(
                        path=VIDEO.format(video_key=camera, chunk_index=nc, file_index=nf),
                        unassigned_prefix=ahead["first"],
                    )
            # The final episode can have rolled into an entirely unreferenced file.
            # Probe exactly its immediate successor, never search other directories.
            if (
                reasons == ["past_end"]
                and run["first"] == count
                and run["episode"] + 1 == meta["total_episodes"]
                and run is runs[-1]
                and (i + 1 == len(ordered) or ordered[i + 1][0] != camera)
            ):
                carry, nf = divmod(number + 1, meta.get("chunks_size", 1000))
                following = VIDEO.format(video_key=camera, chunk_index=chunk + carry, file_index=nf)
                try:
                    available, reader = inspect(following)
                except FileNotFoundError:
                    available = None
                if available == run["length"]:
                    detail["candidate"] = dict(
                        path=following, unassigned_prefix=available, unreferenced=True
                    )
                    headers.append(
                        dict(
                            path=following,
                            frames=available,
                            reader=reader,
                            first_assigned=None,
                            max_end=None,
                        )
                    )
            evidence.append(detail)
    sizes = {h["path"]: h["frames"] for h in headers}
    for detail in evidence:
        candidate = detail.get("candidate")
        if candidate and candidate["unassigned_prefix"] > sizes[candidate["path"]]:
            del detail["candidate"]
    return evidence, headers


def audit(
    dataset: str | Path,
    *,
    cameras: list[str] | None = None,
    revision: str = "main",
    max_bytes: int = 64 * 1024**2,
    compare_v2: str | None = None,
    local_v2: str | Path | None = None,
    episodes: list[int] | None = None,
    overlay: str | Path | None = None,
    headers: str = "auto",
    check_layout: bool = False,
    clock_ms: float | None = None,
) -> Document:
    """Account for every declared episode on each selected camera.

    Under a constant-frame-rate, zero-start clock, compare the assigned
    intervals with the video header's declared sample count. A requested v2.1
    comparison additionally checks decoded pixels. Files are never changed. Missing headers fail
    the entire run, never silently treating unread episodes as clean.
    """
    mode = headers
    if mode not in ("auto", "sparse", "pyav"):
        raise ValueError("headers must be auto, sparse or pyav")
    if local_v2 is not None:
        if compare_v2 is not None:
            raise ValueError("choose either --local-v2 or --compare-v2")
        dataset = Path(dataset)  # Fail locally even if a missing directory looks like a Hub ID.
        if not dataset.is_dir() or not Path(local_v2).is_dir():
            raise ValueError("--local-v2 needs two existing local dataset roots")
        if Path(local_v2).resolve() == dataset.resolve():
            raise ValueError("the v3 and v2.1 roots must be different")
        if overlay is not None and any(
            Path(overlay).resolve().is_relative_to(path.resolve())
            for path in (dataset, Path(local_v2))
        ):
            raise ValueError("keep the overlay outside both local datasets")
    requested = bool(compare_v2) or local_v2 is not None
    if overlay is not None:
        if not requested:
            raise ValueError("--overlay requires --compare-v2 or --local-v2")
        if Path(overlay).exists():
            raise FileExistsError(f"{overlay} already exists, choose a new overlay directory")
    if episodes and not requested:
        raise ValueError("--episode is only for selecting --compare-v2 or --local-v2 candidates")
    with Source(dataset, revision, max_bytes) as source:
        meta, fps, selected = _metadata(source, cameras)
        evidence, headers = _scan(
            source, meta, fps, selected, mode, check_layout=check_layout, clock_ms=clock_ms
        )
        reference = None
        if requested:
            from .witness import compare

            reference = compare(source, compare_v2, evidence, episodes, meta, local_v2=local_v2)
        exported = []
        if overlay is not None:
            from .overlay import _write_overlay

            exported = _write_overlay(source, reference, meta, evidence, overlay, local_v2=local_v2)
        exclude = sorted({x["episode"] for x in evidence})
        options = {}
        if check_layout:
            options["check_layout"] = True
        if clock_ms is not None:
            options["clock_ms"] = clock_ms
        return dict(
            schema="robosnip-audit/1",
            source=source.summary(),
            reference=reference,
            overlay=exported,
            fps=fps,
            cameras=selected,
            total_episodes=meta["total_episodes"],
            excluded_episodes=exclude,
            within_header_bounds=sorted(set(range(meta["total_episodes"])) - set(exclude)),
            findings=evidence,
            files=headers,
            **options,
        )
