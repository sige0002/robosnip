"""Independent, deliberately small controls. All times are integer nanoseconds."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace


def nearest_by_capture(decisions, samples):
    streams = defaultdict(list)
    for obs in samples:
        streams[obs.stream].append((obs.capture_ns, obs.sample_id))
    for group in streams.values():
        group.sort()
    for row in decisions:
        group = streams[row.stream]
        q = row.decision_ns
        pos = bisect_left(group, (q, ""))
        _, key = min(group[max(0, pos - 1) : pos + 1], key=lambda v: (abs(v[0] - q), v[0]))
        yield replace(row, sample_id=key)


def controls(decisions, samples, age, skew):
    # This baseline processes each episode separately. All source rows must
    # have known availability. Filter before the join, including stale inputs.
    by_name = defaultdict(list)
    for s in samples:
        by_name[s.stream].append((s.capture_ns, s.available_ns))
    streams = [sorted(g) for g in by_name.values()]
    for frame, t in sorted({(r.frame_index, r.decision_ns) for r in decisions}):
        eligible = []
        for group in streams:
            lo = bisect_left(group, (t - age,))
            hi = bisect_left(group, (t + 1,))
            eligible.append([c for c, a in group[lo:hi] if a <= t])
        if not all(eligible):
            yield frame, False, False, None
            continue
        latest = [max(g) for g in eligible]
        naive = max(latest) - min(latest) <= skew
        # Back off once to the time of the lagging stream plus the tolerance.
        cap = min(latest) + skew
        less = [max((c for c in g if c <= cap), default=None) for g in eligible]
        backed = all(x is not None for x in less) and max(less) - min(less) <= skew
        # Exact reference scans candidate window starts without an index.
        starts = sorted({s for group in eligible for s in group if s <= min(latest)}, reverse=True)
        best = None
        for left in starts:
            earlier = [
                next((s for s in group if left <= s <= left + skew), None) for group in eligible
            ]
            if None not in earlier:
                best = (t - min(earlier), max(earlier) - min(earlier))
                break
        yield frame, naive, backed, best


def embodied_sync(decisions, samples, age, skew):
    from embodied_sync.align.online import MultiStreamAligner
    from embodied_sync.align.ring_buffer import StreamRingBuffer
    from embodied_sync.core.sample import Modality, Sample

    buffers = {s.stream: StreamRingBuffer(capacity=256, tolerance_ns=age) for s in samples}
    aligner = MultiStreamAligner(buffers)
    order = sorted(samples, key=lambda s: s.available_ns)
    j = 0
    for _, t in sorted({(r.frame_index, r.decision_ns) for r in decisions}):
        while j < len(order) and order[j].available_ns <= t:
            s = order[j]
            aligner.push(
                Sample(
                    s.stream,
                    Modality.OTHER,
                    j,
                    s.capture_ns,
                    s.available_ns,
                    "common",
                    payload=s.sample_id,
                )
            )
            j += 1
        frame = aligner.get_latest_policy_frame(t)
        stamps = [s.acquisition_time_ns for s in frame.samples.values() if s is not None]
        yield len(stamps) == len(buffers) and max(stamps) - min(stamps) <= skew
