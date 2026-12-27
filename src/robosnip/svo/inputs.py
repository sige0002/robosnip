"""Resolve and fingerprint the inputs before extracting any frames."""

import hashlib
from pathlib import Path

from .matching import read_timelines
from .stream import scan


def _sources(path, trajectory):
    path = Path(path)
    if path.is_dir():
        folder = path / "recordings" / "SVO"
        if not folder.is_dir():
            folder = path
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".svo")
        if trajectory is None and (path / "trajectory.h5").exists():
            trajectory = path / "trajectory.h5"
        if not files:
            raise ValueError(f"no SVO files in {folder}")
    else:
        files = [path]
    return files, Path(trajectory) if trajectory is not None else None


def _sha(path):
    s = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            s.update(chunk)
    return s.hexdigest()


def _inputs(path, trajectory):
    files, trajectory = _sources(path, trajectory)
    h5_sha = _sha(trajectory) if trajectory is not None else None
    clocks = read_timelines(trajectory) if trajectory is not None else {}
    if clocks and _sha(trajectory) != h5_sha:
        raise ValueError("trajectory.h5 changed while reading")
    recordings = {}
    for source in files:
        recording = scan(source)
        serial = recording.serial
        if serial in recordings:
            raise ValueError(f"multiple SVO files for camera {serial}")
        if clocks and serial not in clocks:
            raise ValueError(f"camera {serial} has no timing column in trajectory.h5")
        recordings[serial] = recording
    return recordings, clocks, trajectory, h5_sha
