"""Optional read-only check of candidate rollovers against the same recording in v2.1."""

from __future__ import annotations

import hashlib
import json
from itertools import islice

import av

from .reader import _index
from .source import Source

V2 = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def _digest(source, path, n, fps, *, entire):
    # Larger blocks for a sequential read, used only for opt-in comparisons.
    with source.video(path, block_size=2 * 1024**2) as handle:
        with av.open(handle, format="mp4") as stream:
            if len(stream.streams.video) != 1:
                raise ValueError(f"expected a single camera in {path}")
            track = stream.streams.video[0]
            if entire and track.frames != n:
                raise ValueError(f"reference length mismatch in {path}")
            frames = []
            for i, frame in enumerate(islice(stream.decode(track), n + int(entire))):
                if frame.pts is None or abs(float(frame.pts * frame.time_base) * fps - i) > 0.25:
                    raise ValueError(f"reference clock mismatch at frame {i} in {path}")
                pixels = frame.to_image()
                digest = hashlib.sha256(pixels.tobytes()).digest()
                frames.append((pixels.size, digest))
            if len(frames) != n:
                raise ValueError(f"expected {n} frames in {path}, found {len(frames)}")
    return frames


def compare(source, revision, findings, selected, meta):
    """Annotate the requested candidates. A different RGB conversion can give a mismatch."""
    if source.repo is None:
        raise ValueError("--compare-v2 needs a public Hub dataset")
    entries = [
        e for e in findings if e.get("candidate") and (not selected or e["episode"] in selected)
    ]
    if selected and (set(selected) - {e["episode"] for e in entries}):
        raise ValueError("select episodes with rollover candidates from a prior audit")
    if not entries:
        raise ValueError("no candidates to compare")
    limit = source.limit
    with Source(source.repo, revision, limit - source.received) as old:
        with old.open("meta/info.json") as stream:
            ref = json.load(stream)
        if (
            ref.get("codebase_version") != "v2.1"
            or ref.get("video_path") != V2
            or ref["total_episodes"] != meta["total_episodes"]
            or ref["fps"] != meta["fps"]
        ):
            raise ValueError("expected a v2.1 revision with matching episode count and fps")
        group = _index(ref["chunks_size"], "chunks_size")
        if not group:
            raise ValueError("zero chunk size")
        for rec in entries:
            c = rec["candidate"]
            ep = rec["episode"]
            key = rec["camera"]
            path = V2.format(episode_chunk=ep // group, episode_index=ep, video_key=key)
            n = c["unassigned_prefix"]
            old.limit = limit - source.received
            before = _digest(old, path, n, meta["fps"], entire=True)
            source.limit = limit - old.received
            after = _digest(source, c["path"], n, meta["fps"], entire=False)
            same = sum(x == y for x, y in zip(before, after, strict=True))
            rec["comparison"] = dict(
                reference_path=path, compared=n, equal_rgb=same, identical=same == n
            )
        return old.summary()
