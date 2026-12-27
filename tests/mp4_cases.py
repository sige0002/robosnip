"""Generate the same timing and track cases for the Python and browser tests."""

import io
import struct
import sys
from pathlib import Path

import av
import numpy as np


def movie(count, *, audio=False, reorder=True):
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp4") as f:
        if audio:
            # Audio first, with a deliberately different duration and sample count.
            sound = f.add_stream("aac", rate=48000)
            sound.codec_context.layout = "mono"
        video = f.add_stream("mpeg4", rate=30)
        video.codec_context.width = video.codec_context.height = 32
        video.codec_context.pix_fmt = "yuv420p"
        video.codec_context.max_b_frames = 2 if reorder else 0
        if audio:
            silence = av.AudioFrame.from_ndarray(
                np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono"
            )
            silence.sample_rate = 48000
            f.mux(sound.encode(silence))
            f.mux(sound.encode())
        for i in range(count):
            pixels = np.full((32, 32, 3), i % 256, dtype=np.uint8)
            f.mux(video.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        f.mux(video.encode())
    return output.getvalue()


def cases():
    shifted = movie(2)
    reordered = movie(241)
    audio = movie(241, audio=True, reorder=False)
    assert struct.unpack_from(">I", shifted, shifted.index(b"ctts") + 8)[0] == 1
    assert struct.unpack_from(">I", reordered, reordered.index(b"ctts") + 8)[0] > 128
    yield "shift", 2, shifted
    yield "reordered", 241, reordered
    yield "audio", 241, audio
    yield "combined", 241, movie(241, audio=True)

    def change(tag, offset, value, blob=reordered):
        data = bytearray(blob)
        struct.pack_into(">I", data, data.index(tag) + offset, value)
        return bytes(data)

    # Keep sample counts intact while making two runs claim the same frame.
    first = struct.unpack_from(">I", reordered, reordered.index(b"ctts") + 16)[0]
    yield "overlap", 0, change(b"ctts", 24, first)
    yield "fraction", 0, change(b"ctts", 24, first + 1)
    yield "shifted", 0, change(b"elst", 16, 0)
    yield "crop", 0, change(b"elst", 12, 1)
    yield "wrong_count", 0, change(b"ctts", 12, 1, shifted)
    yield "empty_run", 0, change(b"ctts", 12, 0)
    yield "short_table", 0, change(b"ctts", 8, 1)
    yield "forged_length", 0, change(b"ctts", 8, 16385)
    yield "signed", 0, change(b"ctts", 4, 1 << 24)
    yield "oversized", 0, movie(25500)  # A real table larger than 128 KiB.
    yield "two_video", 0, audio.replace(b"soun", b"vide", 1)
    yield "unknown", 0, audio.replace(b"soun", b"meta", 1)
    yield "wrong_codec", 0, audio.replace(b"mp4a", b"mp4v", 1)
    yield "duplicate_id", 0, change(b"tkhd", 16, 2, audio)


if __name__ == "__main__":
    for name, count, data in cases():
        (Path(sys.argv[1]) / f"{count}-{name}.mp4").write_bytes(data)
