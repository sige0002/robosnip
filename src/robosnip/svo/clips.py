"""Map-style raw DROID clips with one action row shared by every camera."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from ..windows import _integer, plan_clips
from .inputs import _inputs, _sha
from .matching import match
from .snapshots import decode_selected

_MS = 1_000_000


def _columns(trajectory, n, valid):
    import h5py

    result = {}
    with h5py.File(trajectory, "r") as f:
        for key in ("action", "observation/robot_state"):
            group = f.get(key)
            if not isinstance(group, h5py.Group):
                raise ValueError(f"missing DROID {key}")
            cols = {}
            for name, col in group.items():
                if not isinstance(col, h5py.Dataset) or col.dtype.kind not in "biuf":
                    continue
                if col.ndim not in (1, 2) or len(col) != n:
                    raise ValueError(f"expected {n} robot rows in {key}/{name}")
                data = col[:]
                if not np.isfinite(data[valid]).all():
                    raise ValueError(f"non-finite values in {key}/{name}")
                cols[name] = data
            if not cols:
                raise ValueError(f"missing robot values in {key}")
            result[key] = cols
    return result


def _stat(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


class DroidClips:
    """Read directly from one DROID episode, without creating a video or PNGs.

    Use a source folder containing trajectory.h5 and recordings/SVO/*.svo
    or pass a single .svo and an explicit trajectory. Every supplied camera
    and the policy clock must meet the requested relative cadence. Input
    files must remain unchanged while using this instance.

    Compatible with PyTorch DataLoader, with no torch import. The batch hook
    coalesces overlapping decodes. RGB output is uint8 [time,height,width,3]
    per camera, unrectified. The action values are the recorded values on
    the selected rows. Use between() for every command in the interval.
    """

    def __init__(
        self,
        source,
        *,
        trajectory=None,
        count=8,
        step_ms=250,
        within_ms=50,
        size=(224, 126),
        eye="left",
    ):
        if eye not in ("left", "right"):
            raise ValueError("select the left or right eye")
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError("size must be a (width,height) pair")
        w, h = map(_integer, size)
        if not 0 < w <= 1280 or not 0 < h <= 720:
            raise ValueError("expected size within one eye (1280 by 720)")
        self.size = (w, h)
        self.eye = eye
        root = Path(source).absolute()
        h5 = None if trajectory is None else Path(trajectory).absolute()
        sources, clocks, h5, digest = _inputs(root, h5)
        if not clocks:
            raise ValueError("clips require trajectory.h5")
        self._sources = sources
        self._h5 = h5
        self.cameras = tuple(sorted(sources))
        self.omitted_cameras = tuple(sorted(clocks.keys() - sources.keys()))
        self.unindexed = tuple(k for k in self.cameras if not sources[k].indexed)
        self.trajectory_sha256 = digest
        self.camera_sha256 = {k: v.source_sha256 for k, v in sources.items()}
        timeline = clocks[self.cameras[0]]
        policy_ns = np.asarray(timeline.decisions_ms, dtype=np.int64) * _MS
        valid = ~np.array(timeline.skip_action, dtype=bool)
        self._samples = {}
        self._ns = {}
        for serial in self.cameras:
            rows = match(serial, sources[serial].frames, clocks[serial])
            index = np.array(
                [int(r["sample_id"]) if r["sample_id"] is not None else -1 for r in rows],
                dtype=np.int64,
            )
            self._samples[serial] = index
            self._ns[serial] = np.array([r["svo_ns"] or 0 for r in rows], dtype=np.int64)
            valid &= index >= 0
        self._ns["policy"] = policy_ns
        self.plan = plan_clips(
            self._ns,
            count=count,
            step_ns=_integer(step_ms) * _MS,
            tolerance_ns=_integer(within_ms) * _MS,
            valid=valid,
        )
        self._robot = _columns(h5, len(policy_ns), valid)
        if _sha(h5) != digest:
            raise ValueError("trajectory.h5 changed during indexing")
        self._paths = (h5, *(r.path for r in sources.values()))
        self._stats = tuple(map(_stat, self._paths))

    def __len__(self):
        return len(self.plan.windows)

    def _window(self, index):
        i = _integer(index)
        if i < 0 or i >= len(self):
            raise IndexError("clip index out of range")
        return self.plan.windows[i]

    def _check_files(self):
        if self._stats != tuple(map(_stat, self._paths)):
            raise ValueError("input changed since indexing")

    def sample_ids(self, index):
        """SVO frame numbers for this window, without decoding."""
        rows = list(self._window(index).rows)
        return {k: v[rows].tolist() for k, v in self._samples.items()}

    def _values(self, rows):
        return {g: {k: v[rows] for k, v in cols.items()} for g, cols in self._robot.items()}

    def between(self, index):
        """Return every robot row, including both endpoints, without decoding."""
        self._check_files()
        window = self._window(index)
        rows = np.arange(window.rows[0], window.rows[-1] + 1)
        return dict(
            rows=rows,
            sample_offsets=np.array(window.rows) - rows[0],
            policy_ns=self._ns["policy"][rows],
            **self._values(rows),
        )

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def _rgb(self, frame):
        left = 1280 if self.eye == "right" else 0
        image = frame.to_image().crop((left, 0, left + 1280, 720))
        if image.size != self.size:
            image = image.resize(self.size, Image.Resampling.BILINEAR)
        return np.asarray(image)

    def _result(self, clip):
        rows = np.asarray(clip.rows, dtype=np.int64)
        return dict(
            rows=rows,
            peak_ns=clip.peak_ns,
            clocks_ns={k: v[rows] for k, v in self._ns.items()},
            sample_ids={k: v[rows] for k, v in self._samples.items()},
            rgb={},
            **self._values(rows),
        )

    def __iter__(self):
        """Scan clips in row order and release decoded RGB after the last use.

        Each camera has a single forward decoder per required span. The
        cache holds selected resized frames that still have a consumer.
        """
        self._check_files()
        pending = {}
        decoders = {}
        cached = {}
        for k, samples in self._samples.items():
            uses = Counter(int(samples[r]) for w in self.plan.windows for r in w.rows)
            pending[k] = uses
            decoders[k] = decode_selected(self._sources[k], uses)
            cached[k] = {}
        for window in self.plan.windows:
            result = self._result(window)
            for serial, decoder in decoders.items():
                cache = cached[serial]
                rgb = []
                for value in result["sample_ids"][serial]:
                    sample = int(value)
                    while sample not in cache:
                        item = next(decoder, None)
                        if item is None:
                            raise ValueError("decoder omitted requested frames")
                        cache[item[0]] = self._rgb(item[1])
                    rgb.append(cache[sample])
                    pending[serial][sample] -= 1
                    if not pending[serial][sample]:
                        del cache[sample]
                result["rgb"][serial] = np.stack(rgb)
            self._check_files()
            yield result
        if any(next(g, None) is not None for g in decoders.values()):
            raise ValueError("unexpected extra frames")

    def __getitems__(self, indices):
        """Read each needed raw frame once per call. Preserve order and duplicates."""
        windows = [self._window(i) for i in indices]
        if not windows:
            return []
        self._check_files()
        results = [self._result(clip) for clip in windows]
        for serial in self.cameras:
            destinations = {}
            for result in results:
                images = np.empty((self.plan.count, self.size[1], self.size[0], 3), dtype=np.uint8)
                result["rgb"][serial] = images
                for j, sample in enumerate(result["sample_ids"][serial]):
                    destinations.setdefault(int(sample), []).append(images[j])
            for j, frame in decode_selected(self._sources[serial], destinations):
                values = self._rgb(frame)
                for slot in destinations.pop(j):
                    slot[:] = values
            if destinations:
                raise ValueError("decoder omitted requested frames")
        self._check_files()
        return results
