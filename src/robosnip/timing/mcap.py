"""Build an explicit hypothetical conversion from one ROS 2 MCAP episode."""

from __future__ import annotations

import struct
from bisect import bisect_left
from pathlib import Path

from .audit import Selection
from .index import Observation, _Stream

_SENSOR_TYPES = {
    "sensor_msgs/" + s
    for s in (
        "CompressedImage",
        "Image",
        "JointState",
        "CameraInfo",
        "Imu",
        "LaserScan",
        "PointCloud2",
        "MagneticField",
        "Range",
        "NavSatFix",
        "Temperature",
        "FluidPressure",
        "TimeReference",
    )
}
_SUPPORTED = _SENSOR_TYPES | {
    "geometry_msgs/PoseStamped",
    "geometry_msgs/WrenchStamped",
    "geometry_msgs/TwistStamped",
    "nav_msgs/Odometry",
}


def _stamp(schema, channel, data):
    topic = channel.topic
    if (
        schema is None
        or schema.name.replace("/msg/", "/") not in _SUPPORTED
        or channel.message_encoding != "cdr"
        or len(data) < 17
        or data[:2] not in (b"\0\0", b"\0\1")
    ):
        raise ValueError(f"{topic} needs a supported ROS 2 CDR message with a Header")
    sec, nsec, size = struct.unpack_from("<iII" if data[1] else ">iII", data, 4)
    if sec < 0 or nsec >= 1_000_000_000 or not (1 <= size <= len(data) - 16) or data[15 + size]:
        raise ValueError(f"invalid ROS 2 Header on {topic}")
    if not (sec or nsec):
        raise ValueError(f"zero Header stamp on {topic}, use an explicit timing table")
    return sec * 1_000_000_000 + nsec


def _nearest(stamps: list[int], target: int) -> int:
    k = bisect_left(stamps, target)
    if k and (k == len(stamps) or target - stamps[k - 1] <= stamps[k] - target):
        return bisect_left(stamps, stamps[k - 1])
    return k


def read_mcap(path: Path, ticks: str, streams: list[str], reference: str):
    """Model capture by Header and availability by log time. Never infer an actual policy."""
    if not ticks or not streams or reference not in {"nearest", "latest"}:
        raise ValueError(
            "MCAP replay needs --ticks TOPIC, --stream TOPIC and --reference nearest or latest"
        )
    if len(set(streams)) != len(streams) or ticks in streams:
        raise ValueError("give distinct tick and input topics")
    try:
        from mcap.exceptions import McapError
        from mcap.reader import make_reader
    except ImportError as exc:
        raise ValueError("install robosnip[mcap] for MCAP replay") from exc
    records = {s: [] for s in streams}
    times = []
    schemas = {}
    try:
        with Path(path).open("rb") as f:
            reader = make_reader(f, validate_crcs=True)
            # Preserve recording order so a backward tick cannot disappear in a sort.
            for schema, channel, msg in reader.iter_messages(
                topics=[ticks, *streams], log_time_order=False
            ):
                name = channel.topic
                if name == ticks:
                    times.append(msg.log_time)
                    continue
                capture = _stamp(schema, channel, msg.data)
                if schemas.setdefault(name, schema.name) != schema.name:
                    raise ValueError(f"multiple message types on {name}")
                group = records[name]
                group.append(Observation(0, name, str(len(group)), capture, msg.log_time))
    except (McapError, EOFError, struct.error) as exc:
        raise ValueError(f"could not read MCAP {path.name}") from exc
    if not times or any(not group for group in records.values()):
        missing = [name for name, group in {**records, ticks: times}.items() if not group]
        raise ValueError("no MCAP messages for " + ", ".join(missing))
    decisions = []
    observations = []
    for name, group in records.items():
        observations.extend(group)
        if reference == "latest":
            # Preserve partial choices at startup, even if one stream is missing.
            stream = _Stream([s for s in group if not s.conflict])
            for i, t in enumerate(times):
                latest = stream.latest(t)
                decisions.append(Selection(0, i, t, name, latest.sample_id if latest else None))
            continue
        ordered = sorted(group, key=lambda s: s.capture_ns)
        stamps = [s.capture_ns for s in ordered]
        decisions.extend(
            Selection(0, i, t, name, ordered[_nearest(stamps, t)].sample_id)
            for i, t in enumerate(times)
        )
    return (
        decisions,
        observations,
        {"kind": "mcap_replay", "reference": reference, "ticks": ticks, "streams": streams},
    )
