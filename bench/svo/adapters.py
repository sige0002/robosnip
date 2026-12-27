"""Exercise the explicitly selected upstream reader or clock planner on real exports."""

from __future__ import annotations

import os
from hashlib import sha256
from itertools import takewhile

import av


def planner(module, name, trajectory, movie, times, ms):
    with av.open(str(movie)) as video:
        n = video.streams.video[0].frames
    if len(ms) != n:
        raise ValueError("Unexpected video length")

    def run(target, alignment):
        try:
            sample, rows = module.load_physical_clock(
                trajectory, target, movie.stem, n, 8, 4, alignment=alignment
            )
        except (module.ClockAlignmentError, module.NoPhysicalClipError) as exc:
            return type(exc).__name__, 0, 0, 0
        wrong = sum(times[i] != t for i, t in zip(rows, ms, strict=True))
        return "mapped", len(rows), len(sample.valid_starts), wrong

    status, rows, clips, wrong = run(movie, "sidecar")
    # Same temporary export, deliberately hiding its sidecar for the row baseline.
    alias = movie.with_name("row.mp4")
    os.link(movie, alias)
    fallback, _, row_clips, row_wrong = run(alias, "row")
    return {
        "file": name,
        "frames": n,
        "status": status,
        "rows": rows,
        "clips": clips,
        "wrong": wrong,
        "fallback": fallback,
        "fallback_clips": row_clips,
        "fallback_wrong": row_wrong,
    }


def left_luma(movie, width):
    with av.open(str(movie)) as video:
        video.streams.video[0].codec_context.thread_count = 2
        for frame in video.decode(video=0):
            if (frame.width, frame.height) != (width, 720) or frame.is_corrupt:
                raise ValueError(f"Unexpected video geometry or decoding failure for {movie}")
            y = frame.to_ndarray(format="yuv420p")[:720, :1280]
            yield sha256(y.tobytes()).digest()


def reader(module, name, original, movie, times, mapping):
    published = "no_mp4"
    first_eye_width = ""
    equal = compared = 0
    if original is not None:
        try:
            old = module.MP4Reader(str(original), movie.stem)
        except FileNotFoundError as exc:
            if exc.filename != str(original.with_name(original.stem + "_timestamps.json")):
                raise
            published = "missing_sidecar"
        else:
            try:
                old.set_reading_parameters()
                first = old.read_camera()
                if first is None:
                    raise ValueError(f"Cannot decode {original}")
                first_eye_width = first["image"][movie.stem + "_left"].shape[1]
                published = "read"
            finally:
                old.disable_camera()
        for a, b in zip(left_luma(movie, 2560), left_luma(original, 1280), strict=True):
            compared += 1
            equal += int(a == b)

    source = module.MP4Reader(str(movie), movie.stem)
    by_frame = {j: i for i, j in mapping.items()}
    read = 0
    try:
        source.set_reading_parameters()
        with av.open(str(movie)) as video:
            n = video.streams.video[0].frames
        for j in range(n):
            if j not in by_frame:
                source.read_camera(ignore_data=True)
                continue
            t = times[by_frame[j]]
            data, received = source.read_camera(correct_timestamp=t, return_timestamp=True)
            eyes = data["image"]
            expected = {movie.stem + "_left", movie.stem + "_right"}
            if (
                received != t
                or set(eyes) != expected
                or any(x.shape != (720, 1280, 3) for x in eyes.values())
            ):
                raise ValueError(f"Reader mismatch {name} frame {j}")
            read += 1
    finally:
        source.disable_camera()
    prefix = sum(1 for _ in takewhile(lambda i: mapping.get(i) == i, range(len(times))))
    return {
        "file": name,
        "published_reader": published,
        "published_first_eye_width": first_eye_width,
        "same_index_compared": compared,
        "published_left_luma_equal": equal,
        "raw_frames": n,
        "reader_matches": read,
        "unresolved_frames": n - read,
        "unique_prefix": prefix,
    }
