"""One-file local inspector for the position and the timestamp hypothesis."""

import base64
import io
import json
from pathlib import Path

import av

from .video import pts


def _photos(dest, recording):
    with av.open(str(dest / "raw" / (recording.serial + ".mp4"))) as src:
        for f, pic in zip(recording.frames, src.decode(video=0), strict=True):
            if (
                pic.is_corrupt
                or pic.pts is None
                or pic.pts * pic.time_base * 1_000_000 != pts(recording, f)
                or (pic.width, pic.height) != (2560, 720)
            ):
                raise ValueError(f"cannot preview frame {f.index}")
            small = pic.to_image().crop((0, 0, 1280, 720))
            small.thumbnail((480, 270))
            buf = io.BytesIO()
            small.save(buf, format="JPEG", quality=78)
            yield base64.b64encode(buf.getvalue()).decode("ascii")


def write_preview(dest, recordings, alignment):
    data = {}
    size = 0
    for name, source in sorted(recordings.items()):
        photos = []
        for b64 in _photos(dest, source):
            size += len(b64)
            if size > 64 * 1024**2:
                raise ValueError("preview above 64 MiB. Export without --preview or use one camera")
            photos.append(b64)
        rows = [
            {
                "at": (r["decision_ns"] - alignment[0]["decision_ns"]) // 1_000_000,
                "status": r["status"],
                "skip": r["skip_action"],
                "sample": int(r["sample_id"]) if r["sample_id"] is not None else None,
                "want": str(r["frame_received_ms"]),
                "delta": r["index_minus_received_ms"],
                "source": r["index_h5_row"],
                "start": r["index_read_start_minus_policy_ms"],
                "end": (r["not_before_ns"] - r["decision_ns"]) // 1_000_000,
            }
            for r in alignment
            if r["stream"] == name
        ]
        data[name] = dict(
            rows=rows,
            photos=photos,
            indexed=source.indexed,
            received=[str(f.stamp_ns // 1_000_000) for f in source.frames],
        )
    template = Path(__file__).with_name("svo.html").read_text(encoding="utf-8")
    packed = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")
    (dest / "index.html").write_text(template.replace("<!--DATA-->", packed), encoding="utf-8")
