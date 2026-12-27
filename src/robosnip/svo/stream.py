"""Read one observed DROID legacy stereo layout. No general ZED format claim."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

_HEADER = struct.Struct("<iIIIf")
_RECORD = struct.Struct("<IQII")
_INDEX = struct.Struct("<QI4x")
_ORIGIN = 276
_AUX = 264
_MAX_PACKET = 16 * 1024**2
_NAL = re.compile(b"\x00\x00\x00?\x01")


@dataclass(frozen=True)
class Frame:
    index: int
    stamp_ns: int
    offset: int
    size: int
    key: bool
    nal_sha256: str
    restart: bool


@dataclass(frozen=True)
class Recording:
    path: Path
    serial: str
    frames: tuple[Frame, ...]
    indexed: bool
    nominal_rate: float
    source_sha256: str


def _length_prefixed(payload, key, first):
    """Validate the observed access-unit types, then change only their framing."""
    prefix, *units = _NAL.split(payload)
    if prefix or not units or any(len(s) < 3 or s[0] & 128 or s[1] != 1 for s in units):
        raise ValueError("invalid Annex B HEVC access unit")
    types = [s[0] >> 1 for s in units]
    # IDR_W_RADL (19) and IDR_N_LP (20) are intra refresh points.
    allowed = [[32, 33, 34, 19], [32, 33, 34, 20]]
    if not first:
        allowed.extend([[19], [20]])
    if (first and not key) or (key and types not in allowed) or (not key and types != [1]):
        raise ValueError(f"unsupported HEVC access unit {types[:10]}")
    return b"".join(struct.pack(">I", len(s)) + s for s in units)


def scan(path: Path) -> Recording:
    """Validate each packet, both timestamps and the footer if present.

    A file ending exactly on a packet boundary may be an unindexed prefix.
    Never infer how many frames originally followed that boundary.
    """
    path = Path(path)
    sha = hashlib.sha256()
    size = path.stat().st_size
    frames = []
    with path.open("rb") as f:

        def read(n):
            buf = f.read(n)
            if len(buf) != n:
                raise ValueError(f"{path.name}: incomplete SVO record")
            sha.update(buf)
            return buf

        version, w, h, serial, rate = _HEADER.unpack_from(read(_ORIGIN))
        if (
            (version, w, h) != (-11, 1280, 720)
            or not serial
            or not math.isfinite(rate)
            or rate <= 0
        ):
            raise ValueError("expected a supported DROID SVO (-11, 1280x720 per eye)")
        indexed = False
        while f.tell() < size:
            pos = f.tell()
            n = len(frames)
            left = size - pos
            if n and left == n * _INDEX.size + 4:
                # Test the offsets as well as the length. A shortened file
                # can have exactly this many bytes left inside a packet.
                probe = f.read(8)
                f.seek(pos)
                if probe == struct.pack("<Q", _ORIGIN):
                    for frame in frames:
                        offset, flag = _INDEX.unpack(read(_INDEX.size))
                        if (offset, flag) != (frame.offset, 3 if frame.key else 0):
                            raise ValueError(f"invalid SVO index entry {frame.index}")
                    if struct.unpack("<I", read(4))[0] != n:
                        raise ValueError("invalid final SVO count")
                    indexed = True
                    break
            index, ns, flag, length = _RECORD.unpack(read(_RECORD.size))
            if index != n or flag not in (0, 3) or not 0 < length <= _MAX_PACKET:
                raise ValueError(f"unexpected SVO record or damaged footer at byte {pos}")
            if not 0 < ns < 2**63 or n and ns // 1000 <= frames[-1].stamp_ns // 1000:
                raise ValueError(f"invalid or non-increasing timestamp at SVO frame {n}")
            if _RECORD.size + length + _AUX > left:
                raise ValueError(f"incomplete SVO frame {n}")
            raw = read(length)
            packet = _length_prefixed(raw, flag == 3, n == 0)
            # A bare IDR needs parameter sets from an earlier packet.
            restart = flag == 3 and len(_NAL.split(raw)) == 5
            if struct.unpack_from("<Q", read(_AUX))[0] != ns // 1000:
                raise ValueError(f"timestamp disagreement at SVO frame {n}")
            frames.append(
                Frame(n, ns, pos, length, flag == 3, hashlib.sha256(packet).hexdigest(), restart)
            )
        if not frames or f.tell() != size or f.read(1):
            raise ValueError("empty or changing SVO input")
    return Recording(path, str(serial), tuple(frames), indexed, rate, sha.hexdigest())


def payloads(recording, start=0, stop=None):
    """Reread exactly the verified bytes. Catch source changes during export."""
    with recording.path.open("rb") as f:
        for frame in recording.frames[start:stop]:
            f.seek(frame.offset + _RECORD.size)
            payload = f.read(frame.size)
            nal = _length_prefixed(payload, frame.key, frame.index == 0)
            if hashlib.sha256(nal).hexdigest() != frame.nal_sha256:
                raise ValueError(f"SVO packet {frame.index} changed during export")
            yield frame, payload
