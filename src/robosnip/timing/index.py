"""Past-only lookups on an immutable per-episode observation table."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby
from operator import attrgetter


@dataclass(frozen=True)
class Observation:
    """Times in ns on a common clock. See docs/timing.md for availability bounds."""

    episode_index: int
    stream: str
    sample_id: str
    capture_ns: int
    available_ns: int | None
    not_before_ns: int | None = None

    @property
    def earliest(self) -> int:
        if self.not_before_ns is not None:
            return self.not_before_ns
        return self.capture_ns if self.available_ns is None else self.available_ns

    @property
    def conflict(self) -> bool:
        return self.capture_ns > self.earliest or (
            self.available_ns is not None and self.earliest > self.available_ns
        )


def _by_time(s: Observation):
    return s.capture_ns, s.available_ns, s.sample_id


class _Stream:
    """Lookup newest eligible or oldest eligible after a lower capture bound."""

    def __init__(self, records: list[Observation]):
        self.samples = sorted(records, key=_by_time)
        # For equal captures only the earliest arrival matters. A later capture
        # already available dominates an older, slower sample for every deadline.
        best = []
        for _, items in groupby(self.samples, key=attrgetter("capture_ns")):
            sample = next(items)
            while best and best[-1].available_ns >= sample.available_ns:
                best.pop()
            best.append(sample)
        self.best = best

    def latest(self, deadline: int) -> Observation | None:
        idx = bisect_right(self.best, deadline, key=attrgetter("available_ns"))
        return self.best[idx - 1] if idx else None

    def first_since(self, start: int, deadline: int) -> Observation:
        i = bisect_left(self.samples, start, key=attrgetter("capture_ns"))
        while self.samples[i].available_ns > deadline:
            i += 1
        return self.samples[i]

    def latest_through(self, end: int, deadline: int) -> Observation:
        """Latest eligible capture up to end, breaking capture ties by readiness and ID."""
        stamp = attrgetter("capture_ns")
        i = bisect_right(self.samples, end, key=stamp)
        while i:
            # The earliest availability is first at any one capture time.
            i = bisect_left(self.samples, self.samples[i - 1].capture_ns, hi=i, key=stamp)
            if self.samples[i].available_ns <= deadline:
                return self.samples[i]
        raise AssertionError("inconsistent timing window")


def _ready_windows(samples: list[Observation], names: frozenset[str], span: int):
    """Map a deadline to the greatest feasible oldest capture.

    Sweep candidate left edges S in descending capture order. Per stream a
    monotone queue tracks the earliest guaranteed arrival in [S, S+span].
    The maximum of those arrivals is the first instant the whole set is
    usable. Keep a window only when it becomes usable earlier than every
    fresher window. No Cartesian product of frames is materialized.
    """
    queues = {name: deque() for name in names}
    ordered = sorted(samples, key=attrgetter("capture_ns"), reverse=True)
    windows = []
    for start, group in groupby(ordered, key=attrgetter("capture_ns")):
        for sample in group:
            q = queues[sample.stream]
            while q and q[-1].available_ns >= sample.available_ns:
                q.pop()
            q.append(sample)
        for q in queues.values():
            while q and q[0].capture_ns > start + span:
                q.popleft()
        if all(queues.values()):
            ready = max(q[0].available_ns for q in queues.values())
            if not windows or ready < windows[-1][0]:
                windows.append((ready, start))
    return list(reversed(windows))


class _Index:
    """One episode, one stream set. Only the audit layer constructs these."""

    def __init__(self, samples: Iterable[Observation], names: frozenset[str], skew: int | None):
        by_stream = {name: [] for name in names}
        for sample in samples:
            if sample.stream in names and sample.available_ns is not None and not sample.conflict:
                by_stream[sample.stream].append(sample)
        self.streams = {name: _Stream(by_stream[name]) for name in sorted(names)}
        self.windows = None
        if skew is not None and len(names) > 1:
            records = [s for group in by_stream.values() for s in group]
            self.windows = _ready_windows(records, names, skew)

    def latest(self, deadline: int) -> dict[str, Observation]:
        found = {}
        for name, stream in self.streams.items():
            sample = stream.latest(deadline)
            if sample is not None:
                found[name] = sample
        return found

    def coherent(self, deadline: int, latest: dict[str, Observation]) -> dict[str, Observation]:
        if self.windows is None:
            return latest
        idx = bisect_right(self.windows, deadline, key=lambda w: w[0])
        if not idx:
            return {}
        start = self.windows[idx - 1][1]
        # At this optimal lower edge, the earliest eligible capture from
        # each stream defines the smallest possible upper edge. Then take
        # the newest intermediate readings that preserve both extremes.
        end = max(s.first_since(start, deadline).capture_ns for s in self.streams.values())
        return {name: s.latest_through(end, deadline) for name, s in self.streams.items()}
