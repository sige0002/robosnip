"""Export raw stereo packets on the recorded clock, then re-read the MP4."""

from __future__ import annotations

import hashlib
import io
from fractions import Fraction
from itertools import pairwise

import av

from .stream import payloads

_BASE = Fraction(1, 1_000_000)


def pts(recording, frame):
    return frame.stamp_ns // 1000 - recording.frames[0].stamp_ns // 1000


def _mux(recording, path):
    first = next(iter(payloads(recording)))[1]
    with (
        av.open(io.BytesIO(first), format="hevc") as ref,
        av.open(str(path), "w", format="mp4") as out,
    ):
        stream = ref.streams.video[0]
        if (stream.codec_context.width, stream.codec_context.height) != (2560, 720):
            raise ValueError("unexpected size of stereo HEVC frames")
        if not hasattr(out, "add_stream_from_template"):
            raise ValueError("upgrade PyAV to use SVO export")
        target = out.add_stream_from_template(stream)
        target.time_base = _BASE
        for frame, data in payloads(recording):
            packet = av.Packet(data)
            packet.stream = target
            packet.time_base = _BASE
            packet.pts = packet.dts = pts(recording, frame)
            packet.is_keyframe = frame.key
            packet.duration = 1
            if frame.index + 1 < len(recording.frames):
                packet.duration = pts(recording, recording.frames[frame.index + 1]) - packet.pts
            out.mux(packet)


def _verify_packets(recording, path):
    with av.open(str(path)) as out:
        stream = out.streams.video[0]
        if (stream.codec_context.width, stream.codec_context.height) != (
            2560,
            720,
        ) or stream.codec_context.name != "hevc":
            raise ValueError("unexpected MP4 stream")
        packets = (p for p in out.demux(stream) if p.size)
        for frame, pkt in zip(recording.frames, packets, strict=True):
            if (
                pkt.pts is None
                or pkt.pts != pkt.dts
                or pkt.pts * pkt.time_base != pts(recording, frame) * _BASE
                or pkt.is_keyframe != frame.key
            ):
                raise ValueError(f"packet metadata changed at frame {frame.index}")
            if hashlib.sha256(bytes(pkt)).hexdigest() != frame.nal_sha256:
                raise ValueError(f"HEVC payload changed at frame {frame.index}")


def _original(recording, start=0, stop=None):
    ctx = av.CodecContext.create("hevc", "r")
    ctx.options = {"err_detect": "explode"}
    ctx.thread_count = 2
    for frame, data in payloads(recording, start, stop):
        pkt = av.Packet(data)
        pkt.pts = pkt.dts = frame.index
        yield from ctx.decode(pkt)
    yield from ctx.decode(None)


def _verify_pixels(recording, path):
    with av.open(str(path)) as out:
        out.streams.video[0].codec_context.thread_count = 2
        for f, src, replay in zip(
            recording.frames, _original(recording), out.decode(video=0), strict=True
        ):
            if (
                src.is_corrupt
                or replay.is_corrupt
                or src.pts != f.index
                or replay.pts is None
                or replay.pts * replay.time_base != pts(recording, f) * _BASE
            ):
                raise ValueError(f"decoder error or unexpected time at frame {f.index}")
            if (
                src.format.name != "yuv420p"
                or replay.format.name != "yuv420p"
                or not (src.to_ndarray() == replay.to_ndarray()).all()
            ):
                raise ValueError(f"decoded pixels differ at frame {f.index}")


def export_video(recording, path, *, pixels):
    for a, b in pairwise(recording.frames):
        if pts(recording, b) - pts(recording, a) >= 2**31:
            raise ValueError("timestamp gap too large for microsecond MP4. Use --index-only")
    try:
        _mux(recording, path)
        _verify_packets(recording, path)
        if pixels:
            _verify_pixels(recording, path)
    except av.error.FFmpegError as exc:
        raise ValueError(f"HEVC verification failed for camera {recording.serial}: {exc}") from exc
