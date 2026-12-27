"""Bounded, read-only sample counting for simple, non-fragmented MP4 files.

Read the time-to-sample and sample-size counts independently. Skip sample tables
and the media data by their declared lengths. Unrecognized layouts are for the
demuxer. Only the audit uses this shortcut, never decoding or RGB comparison.
"""

from __future__ import annotations

import os
from struct import calcsize, unpack

from .source import RangeFile

WINDOW = 1024
WINDOWS = 8


class Unsupported(Exception):
    """This layout needs the regular MP4 demuxer."""


class _Boxes:
    def __init__(self, file):
        self.file = file
        self.windows = {}
        self.size = None
        self._fetch(0)

    def _fetch(self, offset):
        if len(self.windows) >= WINDOWS:
            raise Unsupported
        file = self.file
        if isinstance(file, RangeFile):
            data, size = file.source.fetch(file.name, offset, offset + WINDOW)
        else:
            size = file.seek(0, os.SEEK_END)
            file.seek(offset)
            data = file.read(WINDOW)
        if self.size is not None and self.size != size:
            raise ValueError("MP4 changed during header inspection")
        if len(data) != min(WINDOW, size - offset):
            raise ValueError("incomplete MP4 header read, check the transfer budget")
        self.size = size
        self.windows[offset] = data
        return data

    def read(self, offset, length):
        if offset < 0 or offset + length > self.size:
            raise Unsupported
        for start, data in self.windows.items():
            i = offset - start
            if 0 <= i and i + length <= len(data):
                return data[i : i + length]
        return self._fetch(offset)[:length]

    def children(self, span, required, optional=()):
        """Return unique child payload spans. Unknown entries trigger fallback."""
        cursor, end = span
        result = {}
        while cursor < end:
            if end - cursor < 8:
                raise Unsupported
            n, kind = unpack(">I4s", self.read(cursor, 8))
            if n >= 8 and cursor + n > end:
                raise ValueError("MP4 box extends past its container")
            if n < 8 or kind in result or kind not in (*required, *optional):
                raise Unsupported
            result[kind] = (cursor + 8, cursor + n)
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


def sample_count(file, fps):
    """Accept a single video track with one integer sample period and no time shift."""
    b = _Boxes(file)
    root = b.children((0, b.size), (b"ftyp", b"moov", b"mdat"), (b"free",))
    movie = b.children(root[b"moov"], (b"mvhd", b"trak"), (b"udta",))
    track = b.children(movie[b"trak"], (b"tkhd", b"mdia"), (b"edts",))
    if b"edts" in track:
        edits = b.children(track[b"edts"], (b"elst",))
        version, n, _, start, rate = b.fields(edits[b"elst"], ">IIIII")
        if version or n != 1 or start or rate != 65536:
            raise Unsupported
    media = b.children(track[b"mdia"], (b"mdhd", b"hdlr", b"minf"))
    version, scale, duration = b.fields(media[b"mdhd"], ">I8xII")
    if version or b.fields(media[b"hdlr"], ">II4s")[2] != b"vide":
        raise Unsupported
    info = b.children(media[b"minf"], (b"vmhd", b"dinf", b"stbl"))
    table = b.children(info[b"stbl"], (b"stsd", b"stts", b"stsc", b"stsz", b"stco"), (b"stss",))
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
    return count
