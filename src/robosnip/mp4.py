"""Bounded, read-only sample counting for simple, non-fragmented MP4 files.

Cross-check independent counts and verify the presentation grid. Skip sample sizes
and media data by their declared lengths. Unrecognized layouts are for the
demuxer. Only the audit uses this shortcut, never decoding or RGB comparison.
"""

from __future__ import annotations

import os
from struct import calcsize, iter_unpack, unpack

from .source import RangeFile

WINDOW = 1024
WINDOWS = 8
MAX_CTTS_BYTES = 128 * 1024


class Unsupported(Exception):
    """This layout needs the regular MP4 demuxer."""


class _Boxes:
    def __init__(self, file):
        self.file = file
        self.windows = []
        self.size = None
        self._fetch(0)

    def _fetch(self, offset, size_hint=WINDOW):
        if len(self.windows) >= WINDOWS:
            raise Unsupported
        file = self.file
        if isinstance(file, RangeFile):
            data, size = file.source.fetch(file.name, offset, offset + size_hint)
        else:
            size = file.seek(0, os.SEEK_END)
            file.seek(offset)
            data = file.read(size_hint)
        if self.size is not None and self.size != size:
            raise ValueError("MP4 changed during header inspection")
        if len(data) != min(size_hint, size - offset):
            raise ValueError("incomplete MP4 header read, check the transfer budget")
        self.size = size
        self.windows.append((offset, data))
        return data

    def read(self, offset, length):
        if offset < 0 or offset + length > self.size:
            raise Unsupported
        for start, data in self.windows:
            i = offset - start
            if 0 <= i and i + length <= len(data):
                return data[i : i + length]
        return self._fetch(offset, max(WINDOW, length))[:length]

    def children(self, span, required, optional=()):
        """Only the movie may have repeated tracks, one video and optionally one audio."""
        cursor, end = span
        result = {}
        while cursor < end:
            if end - cursor < 8:
                raise Unsupported
            n, kind = unpack(">I4s", self.read(cursor, 8))
            if n >= 8 and cursor + n > end:
                raise ValueError("MP4 box extends past its container")
            if n < 8 or kind not in (*required, *optional):
                raise Unsupported
            payload = (cursor + 8, cursor + n)
            if kind == b"trak":
                tracks = result.setdefault(kind, [])
                if len(tracks) >= 2:
                    raise Unsupported
                tracks.append(payload)
            elif kind in result:
                raise Unsupported
            else:
                result[kind] = payload
            cursor += n
        if not all(tag in result for tag in required):
            raise Unsupported
        return result

    def fields(self, span, fmt):
        start, end = span
        length = calcsize(fmt)
        if length > end - start:
            raise Unsupported
        return unpack(fmt, self.read(start, length))


def _video(b, movie):
    video = None
    ids = set()
    for span in movie[b"trak"]:
        track = b.children(span, (b"tkhd", b"mdia"), (b"edts",))
        flags, track_id, length = b.fields(track[b"tkhd"], ">I8xI4xI")
        if flags >> 24 or not track_id or track_id in ids:
            raise Unsupported
        ids.add(track_id)
        media = b.children(track[b"mdia"], (b"mdhd", b"hdlr", b"minf"))
        version, _, kind = b.fields(media[b"hdlr"], ">II4s")
        if version:
            raise Unsupported
        if kind == b"vide" and video is None:
            video = track, media, length
        elif kind == b"soun":
            # Only skip a recognizable audio track. Never count its samples.
            audio = b.children(media[b"minf"], (b"smhd", b"dinf", b"stbl"))
            table = audio[b"stbl"]
            n, tag, version, entries, size, codec = b.fields(table, ">I4sIII4s")
            if (tag, version, entries, codec) != (b"stsd", 0, 1, b"mp4a"):
                raise Unsupported
            if size < 36 or size + 16 != n or n > table[1] - table[0]:
                raise Unsupported
        else:
            raise Unsupported
    if video is None:
        raise Unsupported
    return video


def _presentation(b, span, count, delta, start):
    """Each offset run translates a contiguous interval of decode indices."""
    version, runs = b.fields(span, ">II")
    if version:
        raise Unsupported
    if not runs or span[1] - span[0] != 8 + 8 * runs:
        raise ValueError("inconsistent MP4 composition table length")
    if 8 * runs > MAX_CTTS_BYTES:
        raise Unsupported
    data = b.read(span[0] + 8, 8 * runs)
    intervals = []
    decoded = 0
    for n, offset in iter_unpack(">II", data):
        if n > 0x7FFFFFFF or offset > 0x7FFFFFFF:
            raise Unsupported
        if not n or decoded + n > count or (offset - start) % delta:
            raise ValueError("inconsistent MP4 composition timing")
        first = decoded + (offset - start) // delta
        if not decoded and first:
            raise ValueError("nonzero MP4 presentation start")
        intervals.append((first, first + n))
        decoded += n
    # Sort by presentation time. Memory is bounded by runs, never by frame count.
    cursor = 0
    for first, end in sorted(intervals):
        if first != cursor:
            raise ValueError("gap or duplicate in MP4 presentation times")
        cursor = end
    if cursor != count:
        raise ValueError("inconsistent MP4 composition sample count")


def sample_count(file, fps):
    """Accept one video track whose presentation times cover a zero-based grid."""
    b = _Boxes(file)
    root = b.children((0, b.size), (b"ftyp", b"moov", b"mdat"), (b"free",))
    movie = b.children(root[b"moov"], (b"mvhd", b"trak"), (b"udta",))
    track, media, length = _video(b, movie)
    version, scale, duration = b.fields(media[b"mdhd"], ">I8xII")
    if version or not scale:
        raise Unsupported
    info = b.children(media[b"minf"], (b"vmhd", b"dinf", b"stbl"))
    table = b.children(
        info[b"stbl"], (b"stsd", b"stts", b"stsc", b"stsz", b"stco"), (b"stss", b"ctts")
    )
    flags, runs, count, delta = b.fields(table[b"stts"], ">IIII")
    flags2, uniform, samples = b.fields(table[b"stsz"], ">III")
    if flags or flags2 or runs != 1 or not count or not delta:
        raise Unsupported
    first, last = table[b"stsz"]
    if (
        table[b"stts"][1] - table[b"stts"][0] != 16
        or samples != count
        or last - first != 12 + (0 if uniform else 4 * count)
        or duration != count * delta
    ):
        raise ValueError("inconsistent MP4 sample counts or duration")
    if abs(scale / delta - fps) > 1e-5 * fps:
        raise ValueError(f"expected a {fps} fps MP4 track")
    # One full-speed edit can compensate for decode delay. FFmpeg rounds its
    # duration up to movie ticks. Check both clocks before allowing the shift.
    version, clock, movie_length = b.fields(movie[b"mvhd"], ">I8xII")
    if version or clock * delta < scale:
        raise Unsupported
    full_length = (duration * clock + scale - 1) // scale
    if length != full_length or length != movie_length:
        raise Unsupported
    start = 0
    if b"edts" in track:
        edit = b.children(track[b"edts"], (b"elst",))[b"elst"]
        version, n, segment, start, rate = b.fields(edit, ">IIIiI")
        if version or n != 1 or edit[1] - edit[0] != 20 or start < 0 or rate != 65536:
            raise Unsupported
        if segment != length:
            raise ValueError("inconsistent MP4 edit duration")
    if b"ctts" in table:
        _presentation(b, table[b"ctts"], count, delta, start)
    elif start:
        raise Unsupported
    return count
