"""Pick shared rows on a physical-time grid, offline, across several clocks."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class Window:
    """One common row per grid position. Each stream has its own first timestamp."""

    rows: tuple[int, ...]
    peak_ns: int


@dataclass(frozen=True)
class ClipPlan:
    """All admissible starts and a reason for each excluded row."""

    windows: tuple[Window, ...]
    excluded: dict[int, str]
    streams: tuple[str, ...]
    count: int
    step_ns: int
    tolerance_ns: int


def _integer(x):
    if isinstance(x, (bool, np.bool_, np.timedelta64)) or not isinstance(x, Integral):
        raise ValueError("timestamps, count, step and tolerance must be integers")
    return int(x)


def _choose(q, start, end, count, step, limit):
    # q strictly increases in every column within [start,end).
    base = q[start]
    finish = (count - 1) * step
    if end - start < count or any(b - a < finish for a, b in zip(base, q[end - 1], strict=True)):
        return "short"

    def extent(i):
        offsets = [t - a for t, a in zip(q[i], base, strict=True)]
        return min(offsets), max(offsets)

    def err(i, goal):
        low, high = extent(i)
        return max(high - goal, goal - low)

    # For one target x the worst residual is the larger of a decreasing
    # and an increasing term. Try both sides of their crossing.
    selected = [start]
    peak = 0
    for j in range(1, count):
        target = j * step
        p = bisect_left(range(end), 2 * target, lo=start + 1, key=lambda i: sum(extent(i)))
        first = max(start + 1, p - 1)
        best = min(range(first, min(end, p + 1)), key=lambda i: err(i, target))
        peak = max(peak, err(best, target))
        if peak > limit:
            return "timing"
        selected.append(best)
    if all(a < b for a, b in pairwise(selected)):
        return Window(tuple(selected), peak)

    # Overlapping tolerance bands can prefer the same row twice. At a
    # fixed error budget each target has a contiguous interval of legal
    # row IDs. Taking the earliest one leaves maximum room for the suffix.
    def fit(budget):
        ids = [start]
        for j in range(1, count):
            target = j * step
            i = bisect_left(range(end), target - budget, lo=ids[-1] + 1, key=lambda k: extent(k)[0])
            if i == end or extent(i)[1] > target + budget:
                return None
            ids.append(i)
        return tuple(ids)

    ids = fit(limit)
    if ids is None:
        return "distinct"
    lo, hi = peak, limit
    while lo < hi:
        mid = (lo + hi) // 2
        answer = fit(mid)
        if answer is None:
            lo = mid + 1
        else:
            ids = answer
            hi = mid
    return Window(ids, hi)


def plan_clips(clocks_ns, *, count, step_ns, tolerance_ns, valid=None, episodes=None):
    """Find all start rows admitting a fixed cadence on every supplied clock.

    Input is a mapping from stream name to integer nanoseconds, one value
    per already joined row. For every start, minimize the maximum absolute
    deviation over all streams and steps. Every step uses one common row.
    Each stream is measured relative to its own value at the start.

    Invalid rows, episode changes and non-increasing clocks break the sequence.
    The entire grid must fit inside every clock in the contiguous segment.
    There is no padding, interpolation or reuse within a clip. This checks
    cadence only. It cannot establish the source join or exposure delays.
    """
    count, step, limit = map(_integer, (count, step_ns, tolerance_ns))
    if count < 1 or step < 1 or limit < 0:
        raise ValueError("count and step must be positive, tolerance nonnegative")
    if (
        not isinstance(clocks_ns, Mapping)
        or not clocks_ns
        or not all(isinstance(k, str) and k.strip() and k.isprintable() for k in clocks_ns)
    ):
        raise ValueError("expected a nonempty mapping of named clocks")
    try:
        q = [tuple(map(_integer, row)) for row in zip(*clocks_ns.values(), strict=True)]
    except TypeError as exc:
        raise ValueError("use a vector of integers for each clock") from exc
    n = len(q)
    if not n:
        raise ValueError("at least one timestamp required")
    keep = [True] * n if valid is None else list(valid)
    if len(keep) != n or any(not isinstance(x, (bool, np.bool_)) for x in keep):
        raise ValueError("expected a boolean mask with one flag per row")
    groups = [0] * n if episodes is None else list(episodes)
    if len(groups) != n or any(
        isinstance(x, (bool, np.bool_, np.timedelta64))
        or not isinstance(x, (str, Integral))
        or (isinstance(x, str) and not x.strip())
        for x in groups
    ):
        raise ValueError("expected an integer or nonempty episode name for each row")
    clips = []
    excluded = {}
    i = 0
    while i < n:
        if not keep[i]:
            excluded[i] = "invalid"
            i += 1
            continue
        end = i + 1
        while (
            end < n
            and keep[end]
            and groups[end] == groups[i]
            and all(a < b for a, b in zip(q[end - 1], q[end], strict=True))
        ):
            end += 1
        for start in range(i, end):
            selected = _choose(q, start, end, count, step, limit)
            if isinstance(selected, Window):
                clips.append(selected)
            else:
                excluded[start] = selected
        i = end
    return ClipPlan(tuple(clips), excluded, tuple(clocks_ns), count, step, limit)
