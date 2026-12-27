"""Generate a small two-episode recording for the offline tour and tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import av
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from .reader import DATA, META, VIDEO

FPS = 24
LENGTHS = (19, 84)
VIEWS = ("observation.images.overhead", "observation.images.wrist")
CHANNELS = ["gripper", "reach", "lift"]


def signal(i):
    """Close on a block, briefly lose grip and settle."""

    def ramp(a, b):
        return 0.5 - 0.5 * math.cos(math.pi * max(0, min(1, (i - a) / (b - a))))

    cmd = [
        0.87 - 0.74 * ramp(20, 29) + 0.72 * ramp(66, 74),
        ramp(29, 59),
        ramp(29, 40) - ramp(54, 64),
    ]
    actual = [
        0.87
        - 0.64 * ramp(22, 32)
        + 0.48 * math.exp(-(((i - 43) / 3.2) ** 2))
        + 0.62 * ramp(69, 79),
        ramp(32, 62),
        ramp(32, 43) - ramp(57, 67),
    ]
    return cmd, actual


def diagram(i, view):
    # Draw the two views of a small planar pick-and-place rig at higher resolution.
    image = Image.new("RGB", (960, 540), "#15303a")
    pen = ImageDraw.Draw(image)
    grip, reach, lift = signal(i)[1]
    x = round(266 + 432 * reach)
    y = round(308 - 59 * math.sin(math.pi * reach))
    slip = round(100 * math.exp(-(((i - 44) / 4) ** 2)))
    gap = round(25 + 80 * grip)

    def rect(a, b, c, d, fill, r=10, outline=None, w=2):
        pen.rounded_rectangle((a, b, c, d), r, fill=fill, outline=outline, width=w)

    def dot(cx, cy, r, fill):
        pen.ellipse((cx - r, cy - r, cx + r, cy + r), fill)

    def block(cx, cy, size):
        rect(cx - size + 5, cy - size + 12, cx + size + 6, cy + size + 14, "#14292e")
        rect(cx - size, cy - size, cx + size, cy + size, "#e55932", 9, "#973a2a", 3)
        rect(
            cx - size + 3, cy - size + 3, cx + size - 3, cy + size - 12, "#ff9853", 7, "#ffb974", 4
        )
        pen.line([(cx - size // 2, cy - 5), (cx + size // 2, cy - 5)], fill="#ce5426", width=5)
        pen.line([(cx, cy - size // 2 - 5), (cx, cy + size // 2 - 5)], fill="#ce5426", width=5)

    for u in range(-1, 18):
        pen.line([(u * 60, 0), (u * 60, 540)], fill="#26434c", width=2)
        pen.line([(0, u * 60), (960, u * 60)], fill="#26434c", width=2)
    if view == 0:
        for cx, tint in ((266, "#82acbc"), (698, "#46e6be")):
            rect(cx - 112, 196, cx + 112, 420, "#254752", 29, tint, 4)
            rect(cx - 71, 237, cx + 71, 379, None, 12, "#46646a", 3)
            for ux in (-90, 90):
                for uy in (-90, 90):
                    dot(cx + ux, 308 + uy, 6, tint)
        for a, b, c, d in ((481, -20, 420, 87), (420, 87, x, y - 58)):
            pen.line([(a + 12, b + 20), (c + 12, d + 20)], fill="#0b2028", width=95)
            pen.line([(a, b), (c, d)], fill="#748b9d", width=91)
            pen.line([(a, b), (c, d)], fill="#d6e1e5", width=74)
        for px, py in ((420, 87), (x, y - 60)):
            for radius, color in (
                (55, "#162b37"),
                (49, "#9eb2bc"),
                (40, "#243f4a"),
                (29, "#102938"),
                (13, "#52dbbd"),
            ):
                dot(px, py, radius, color)
        block(x, y + slip, 41)
        rect(x - 108, y - 97, x + 108, y - 47, "#3b586a", 10, "#b9c8d2", 5)
        for side in (-1, 1):
            j = x + side * (gap + 16)
            rect(j - 15, y - 72, j + 15, y + 46, "#9eb8c6", 6, "#132733", 3)
            rect(j - 15, y - 26, j + 15, y + 41, "#1d3039", 5, "#d9e9ed", 4)
    else:
        s = round(120 - 17 * lift)
        for cx in (round(480 - reach * 1000), round(1480 - reach * 1000)):
            rect(cx - 325, -20, cx + 325, 563, "#284a54", 24, "#85bcbd", 6)
            rect(cx - 225, 50, cx + 225, 490, None, 25, "#537980", 4)
        block(480, 270 + slip * 2, s)
        for side in (-1, 1):
            j = 480 + side * (max(107, round(gap * 2.4)) + 74)
            rect(j - 135, 105, j + 135, 435, "#172e38", 28, "#738f98", 8)
            rect(j - 128, 102, j + 128, 406, "#a6bec8", 28, "#e3edf1", 6)
            dot(j, 252, 53, "#273b46")
            dot(j, 252, 22, "#628595")
            k = j - side * 80
            rect(k - 35, 85, k + 35, 445, "#163542", 9, "#d5e7ec", 4)
            for yy in range(117, 426, 22):
                pen.line([(k - 20, yy), (k + 20, yy)], fill="#506573", width=7)
        for u, v in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            pen.line(
                [
                    (480 + u * 126, 270 + v * 157),
                    (480 + u * 157, 270 + v * 157),
                    (480 + u * 157, 270 + v * 126),
                ],
                fill="#81ffcf",
                width=5,
            )
    return image.resize((480, 270), Image.Resampling.LANCZOS)


def fixture(root: Path) -> None:
    """Write standard v3 fields consumed by the reader. Deliberately no training extras."""

    def path(pattern, video_key=""):
        dest = root / pattern.format(chunk_index=0, file_index=0, video_key=video_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest

    features = {
        key: dict(shape=[len(CHANNELS)], names=CHANNELS, dtype="float32")
        for key in ("action", "observation.state")
    }
    features.update({k: dict(shape=[270, 480, 3], dtype="video") for k in VIEWS})
    meta = dict(
        codebase_version="v3.0",
        total_episodes=len(LENGTHS),
        total_frames=sum(LENGTHS),
        fps=FPS,
        chunks_size=1000,
        data_path=DATA,
        video_path=VIDEO,
        features=features,
    )
    path("meta/info.json").write_text(json.dumps(meta), encoding="utf-8")
    rows, episodes = [], []
    for ep, n in enumerate(LENGTHS):
        first = len(rows)
        item = {
            "episode_index": ep,
            "dataset_from_index": first,
            "dataset_to_index": first + n,
            "length": n,
            "tasks": ["Move the orange block to the right tray."],
            "data/chunk_index": 0,
            "data/file_index": 0,
        }
        for k in VIEWS:
            prefix = "videos/" + k + "/"
            for field, value in dict(
                chunk_index=0,
                file_index=0,
                from_timestamp=first / FPS,
                to_timestamp=(first + n) / FPS,
            ).items():
                item[prefix + field] = value
        episodes.append(item)
        for i in range(n):
            cmd, obs = signal(i)
            rows.append(
                {
                    "episode_index": ep,
                    "frame_index": i,
                    "index": len(rows),
                    "timestamp": i / FPS,
                    "action": cmd,
                    "observation.state": obs,
                }
            )
    pq.write_table(pa.Table.from_pylist(rows), path(DATA), row_group_size=16)
    pq.write_table(pa.Table.from_pylist(episodes), path(META), row_group_size=1)
    for view, key in enumerate(VIEWS):
        with av.open(str(path(VIDEO, key)), "w", format="mp4") as output:
            stream = output.add_stream("mpeg4", rate=FPS)
            codec = stream.cctx if hasattr(stream, "cctx") else stream.codec_context
            codec.width, codec.height, codec.pix_fmt = 480, 270, "yuv420p"
            codec.bit_rate = 1_000_000
            codec.gop_size = 12
            for row in rows:
                img = diagram(row["frame_index"], view)
                frame = av.VideoFrame.from_image(img)
                frame.pts = row["index"]
                output.mux(stream.encode(frame))
            output.mux(stream.encode())
