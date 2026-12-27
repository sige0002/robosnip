"""Synthetic clocks and independent pair checks for the two-stream PushT experiment."""

import csv
import hashlib
import subprocess
from dataclasses import dataclass

import numpy as np

STREAMS = ("fast", "slow")
RULES = ("latest", "backoff", "window", "exact")
ROLES = ("agent-fast", "object-fast")
ENV_SEEDS = range(200000, 200096)
SMOKE_SEEDS = range(300000, 300002)
MS = 1_000_000
TICK = 100 * MS
LEAD = 20 * MS


@dataclass
class Clock:
    episode: int
    arrival: np.ndarray
    deadline: np.ndarray
    ids: dict[str, np.ndarray]
    hold: np.ndarray


def _best_pair(ready, deadlines, width):
    # Enumerate the Cartesian product. Remove missing and excessive-span pairs.
    n = len(ready)
    span = np.abs(np.arange(n)[:, None] - np.arange(n))
    a, b = np.nonzero((span <= width) & (ready[:, 0, None] >= 0) & (ready[None, :, 1] >= 0))
    order = np.lexsort((span[a, b], -np.minimum(a, b)))
    pair_ready = np.maximum(ready[a, 0], ready[b, 1])[order]
    feasible = pair_ready[:, None] <= deadlines
    if not feasible.any(axis=0).all():
        raise ValueError("The shared initial pair must be available")
    return np.column_stack((a, b))[order[feasible.argmax(axis=0)]]


def clock(episode, count, decisions):
    """All times are synthetic. The first pair is always ready in both channels."""
    t = np.arange(count)
    cutoff = t[:decisions] * TICK + LEAD
    ready = np.full((count, 2), -1, dtype=np.int64)
    fast = t[(t + 7 * episode) % 29 >= 3]
    slow = t[(t + episode) % 2 == 0]
    ready[fast, 0] = fast * TICK + 5 * MS
    ready[slow, 1] = slow * TICK + MS * np.array([5, 85, 85, 185])[(slow // 2 + 3 * episode) % 4]
    ready[0] = 5 * MS

    eligible = (ready[None] >= 0) & (ready[None] <= cutoff[:, None, None])
    eligible_ids = np.where(eligible, t[None, :, None], -1)
    latest = eligible_ids.max(axis=1)
    cap = latest.min(axis=1) + 1
    backed = np.where(eligible_ids <= cap[:, None, None], eligible_ids, -1).max(axis=1)
    hold = np.ptp(backed, axis=1) > 1
    # On a failed backoff use the previous valid backoff pair.
    previous = np.maximum.accumulate(np.where(hold, 0, np.arange(decisions)))
    ids = {
        "latest": latest,
        "backoff": backed[previous],
        "window": _best_pair(ready, cutoff, 1),
        "exact": _best_pair(ready, cutoff, 0),
    }
    for name, pair in ids.items():
        available = ready[pair, np.arange(2)]
        if (available < 0).any() or (available > cutoff[:, None]).any():
            raise ValueError(f"Unavailable {name} selection in episode {episode}")
    return Clock(episode, ready, cutoff, ids, hold)


def make_clocks(data):
    episodes = {e: clock(e, n, n - 2) for e, n in enumerate(np.bincount(data.ep).tolist())}
    for e in (*ENV_SEEDS, *SMOKE_SEEDS):
        episodes[e] = clock(e, 300, 300)
    return episodes


def check_latest(episode):
    """Run the published online baseline against identical capture and receipt times."""
    from embodied_sync.align.online import MultiStreamAligner
    from embodied_sync.align.ring_buffer import StreamRingBuffer
    from embodied_sync.core.sample import Modality, Sample

    n = len(episode.arrival)
    aligner = MultiStreamAligner(
        {s: StreamRingBuffer(capacity=n + 1, tolerance_ns=n * TICK) for s in STREAMS}
    )
    events = sorted(
        (int(episode.arrival[t, j]), int(t), int(j)) for t, j in np.argwhere(episode.arrival >= 0)
    )
    cursor = 0
    for frame, cutoff in enumerate(episode.deadline):
        while cursor < len(events) and events[cursor][0] <= cutoff:
            arrival, capture, j = events[cursor]
            aligner.push(
                Sample(
                    STREAMS[j],
                    Modality.OTHER,
                    cursor,
                    capture * TICK,
                    arrival,
                    "shared",
                    payload=capture,
                )
            )
            cursor += 1
        selection = aligner.get_latest_policy_frame(int(cutoff))
        pair = [selection.samples[name].payload for name in STREAMS]
        if pair != episode.ids["latest"][frame].tolist():
            raise ValueError(f"Online baseline differs at {episode.episode} frame {frame}")


def build_plans(folder, episodes, binary):
    obs = folder / "observations.csv"
    selected = folder / "selections.csv"
    with obs.open("w", newline="") as f, selected.open("w", newline="") as g:
        source = csv.writer(f)
        source.writerow(("episode_index", "stream", "sample_id", "capture_ns", "available_ns"))
        choice = csv.writer(g)
        choice.writerow(("episode_index", "frame_index", "decision_ns", "stream", "sample_id"))
        for e, c in episodes.items():
            for i, j in np.argwhere(c.arrival >= 0):
                source.writerow((e, STREAMS[j], i, i * TICK, c.arrival[i, j]))
            for i, cutoff in enumerate(c.deadline):
                for j, name in enumerate(STREAMS):
                    choice.writerow((e, i, cutoff, name, c.ids["latest"][i, j]))
    for rule, width in (("window", 100), ("exact", 0)):
        subprocess.run(
            [
                binary,
                "timing",
                str(selected),
                "--observations",
                str(obs),
                "--out",
                str(folder / rule),
                "--max-skew-ms",
                str(width),
                "--no-html",
            ],
            check=True,
        )


def validate(folder, episodes):
    """Use the two audited ID matrices only after checking every suggestion."""
    for c in episodes.values():
        check_latest(c)
    for rule in ("window", "exact"):
        actual = {e: np.full_like(c.ids[rule], -1) for e, c in episodes.items()}
        with (folder / rule / "choices.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                e, t = int(row["episode_index"]), int(row["frame_index"])
                j = STREAMS.index(row["stream"])
                c = episodes[e]
                if (
                    t < 0
                    or actual[e][t, j] != -1
                    or row["decision_ns"] != str(c.deadline[t])
                    or row["sample_id"] != str(c.ids["latest"][t, j])
                    or row["suggested_id"] != str(c.ids[rule][t, j])
                ):
                    raise ValueError(f"Unexpected {rule} choice at {e} frame {t} stream {j}")
                actual[e][t, j] = int(row["suggested_id"])
        for e, c in episodes.items():
            if not np.array_equal(c.ids[rule], actual[e]):
                raise ValueError(f"Missing {rule} choices for episode {e}")
            c.ids[rule] = actual[e]


def digest(episodes, rule):
    h = hashlib.sha256()
    for c in episodes.values():
        h.update(c.ids[rule].astype("<i8").tobytes())
    return h.hexdigest()


def write_clock_metrics(path, episodes):
    with path.open("w", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(
            (
                "split",
                "regime",
                "rule",
                "decisions",
                "changed_from_latest",
                "backoff_holds",
                "over_100ms_skew",
                "over_220ms_oldest",
                "mean_agent_ms",
                "mean_object_ms",
                "mean_skew_ms",
                "mean_oldest_ms",
                "p95_oldest_ms",
            )
        )
        for split, group in (
            ("training", [c for e, c in episodes.items() if e < ENV_SEEDS.start and e % 10]),
            ("rollout", [episodes[e] for e in ENV_SEEDS]),
        ):
            for name in RULES:
                age = np.concatenate(
                    [(c.deadline[:, None] - c.ids[name] * TICK) // MS for c in group]
                )
                changed = sum(np.any(c.ids[name] != c.ids["latest"], axis=1).sum() for c in group)
                holds = sum(c.hold.sum() for c in group) if name == "backoff" else 0
                span = np.ptp(age, axis=1)
                oldest = age.max(axis=1)
                for role in ROLES:
                    channel = age if role == "agent-fast" else age[:, ::-1]
                    rows.writerow(
                        (
                            split,
                            role,
                            name,
                            len(age),
                            changed,
                            holds,
                            (span > 100).sum(),
                            (oldest > 220).sum(),
                            *np.round(
                                [
                                    *channel.mean(axis=0),
                                    span.mean(),
                                    oldest.mean(),
                                    np.quantile(oldest, 0.95),
                                ],
                                5,
                            ),
                        )
                    )
