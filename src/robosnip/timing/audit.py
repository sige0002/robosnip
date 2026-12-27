"""Compare recorded training inputs to decision deadlines, without moving actions."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby
from operator import attrgetter

from .index import Observation, _Index


@dataclass(frozen=True)
class Selection:
    episode_index: int
    frame_index: int
    decision_ns: int
    stream: str
    sample_id: str | None


@dataclass
class TimingAudit:
    summary: dict
    rows: list[dict]
    choices: list[dict]


def _number(value, name):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"{name} must be a nonnegative signed 64-bit integer")


def _label(value, field):
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 512
        or value.strip() != value
        or value[0] in "=+-@"
        or not value.isprintable()
    ):
        raise ValueError(f"invalid {field}, use a printable name or unsigned decimal ID")


def _validate(item):
    _number(item.episode_index, "episode_index")
    _label(item.stream, "stream")
    if isinstance(item, Observation):
        _number(item.capture_ns, "capture_ns")
        for field in ("available_ns", "not_before_ns"):
            value = getattr(item, field)
            if value is not None:
                _number(value, field)
    else:
        _number(item.frame_index, "frame_index")
        _number(item.decision_ns, "decision_ns")
        if item.sample_id is None:
            return
    _label(item.sample_id, "sample_id")


def _measure(samples: dict[str, Observation], decision: int) -> tuple[int | None, int | None]:
    if not samples:
        return None, None
    times = [s.capture_ns for s in samples.values()]
    return decision - min(times), max(times) - min(times)


def _availability(sample: Observation | None, deadline: int) -> str:
    if sample is None:
        return "missing"
    if sample.conflict:
        return "clock_conflict"
    if sample.capture_ns > deadline:
        return "captured_after_cutoff"
    if sample.earliest > deadline:
        return "arrived_after_cutoff"
    if sample.available_ns is None or sample.available_ns > deadline:
        return "unknown"
    return "ready"


def _status(flags: set[str], blocked: bool) -> str:
    if blocked:
        return "clock_conflict"
    if flags & {"captured_after_cutoff", "arrived_after_cutoff", "over_age", "over_skew"}:
        return "violation"
    if "missing" in flags or "unknown" in flags:
        return "unknown"
    return "ok"


def _episode(
    episode: int,
    selected: list[Selection],
    sources: dict[tuple[str, str], Observation],
    *,
    max_age_ns: int | None,
    max_skew_ns: int | None,
    lead_ns: int,
    keep_valid: bool,
):
    selected.sort(key=attrgetter("frame_index", "stream"))
    names = frozenset(x.stream for x in selected)
    frames = []
    jumps = []
    for frame, choices in groupby(selected, key=attrgetter("frame_index")):
        selections = {}
        decision = None
        for item in choices:
            if item.stream in selections:
                raise ValueError(f"duplicate selection for {episode}:{frame} {item.stream}")
            if decision is not None and item.decision_ns != decision:
                raise ValueError(f"inconsistent decision_ns at {episode}:{frame}")
            decision = item.decision_ns
            selections[item.stream] = item.sample_id
        if frames and frames[-1][1] > decision:
            jumps.append(
                {
                    "episode_index": episode,
                    "frame_index": frame,
                    "delta_ns": decision - frames[-1][1],
                }
            )
        frames.append((frame, decision, selections))

    conflicts = sum(s.conflict for s in sources.values() if s.stream in names)
    blocked = bool(jumps or conflicts)
    index = None if blocked else _Index(sources.values(), names, max_skew_ns)
    previous: dict[str, str | None] = {}
    held_capture = None
    last_proposal = {}
    seen = set()
    rows, choices = [], []
    for frame, decision, selections in frames:
        cutoff = decision - lead_ns
        current = {}
        flags = set()
        records = []
        row_id = {"episode_index": episode, "frame_index": frame, "decision_ns": decision}
        for stream in sorted(names):
            key = selections.get(stream)
            obs = sources.get((stream, key))
            if obs is not None:
                current[stream] = obs
            condition = _availability(obs, cutoff)
            # A broken time axis invalidates relative-to-decision claims.
            if blocked and condition not in {"missing", "clock_conflict"}:
                condition = "unverified"
            if condition != "ready":
                flags.add(condition)
            records.append(
                {
                    **row_id,
                    "stream": stream,
                    "sample_id": key,
                    "capture_ns": obs.capture_ns if obs else None,
                    "not_before_ns": obs.earliest if obs else None,
                    "available_ns": obs.available_ns if obs else None,
                    "availability": condition,
                    "reused": obs is not None and key == previous.get(stream),
                }
            )
        previous = selections
        age, skew = _measure(current, decision) if len(current) == len(names) else (None, None)
        if blocked:
            flags.add("clock_conflict")
        else:
            if max_age_ns is not None and any(
                decision - s.capture_ns > max_age_ns for s in current.values()
            ):
                flags.add("over_age")
            if max_skew_ns is not None and _exceeds(_measure(current, decision)[1], max_skew_ns):
                flags.add("over_skew")
        partial = index.latest(cutoff) if index else {}
        latest = partial if len(partial) == len(names) else {}
        latest_age, latest_skew = _measure(latest, decision)
        baseline = (
            bool(latest)
            and not _exceeds(latest_age, max_age_ns)
            and not _exceeds(latest_skew, max_skew_ns)
        )
        # Simple online control. Cache the last independent set inside the
        # span limit. Its age can only increase between updates, so the same
        # cached capture also suffices for replaying other age limits.
        if latest and not _exceeds(latest_skew, max_skew_ns):
            held_capture = decision - latest_age
        held_age = decision - held_capture if held_capture is not None else None
        hold_fits = held_age is not None and not _exceeds(held_age, max_age_ns)
        # Plain latest is the default. Enabling a skew limit changes the
        # secondary objective to minimizing span at the freshest oldest time.
        bundle = index.coherent(cutoff, latest) if index and latest else {}
        new_age, new_skew = _measure(bundle, decision)
        if blocked:
            reason = "clock_conflict"
        elif not latest:
            reason = "missing_ready_input"
        elif _exceeds(latest_age, max_age_ns):
            reason = "age_limit"
        elif not bundle or _exceeds(new_age, max_age_ns):
            reason = "skew_limit"
        else:
            reason = "complete"
        required_age = new_age
        status = _status(flags, blocked)
        if keep_valid and status == "ok":
            # Do not perturb a valid logged bundle just to improve its span.
            bundle, new_age, new_skew = current, age, skew
        if reason != "complete":
            bundle = {}
            new_age, new_skew = None, None
        repeated = bool(bundle) and bundle == last_proposal
        first_use = False
        if bundle:
            ids = tuple(bundle[s].sample_id for s in sorted(names))
            first_use = ids not in seen
            seen.add(ids)
        changed = 0
        for record in records:
            pick = bundle.get(record["stream"])
            baseline_pick = partial.get(record["stream"])
            changed += int(pick is not None and pick.sample_id != record["sample_id"])
            choices.append(
                {
                    **record,
                    "latest_id": baseline_pick.sample_id if baseline_pick else None,
                    "latest_capture_ns": baseline_pick.capture_ns if baseline_pick else None,
                    "extra_age_ns": baseline_pick.capture_ns - pick.capture_ns if pick else None,
                    "suggested_id": pick.sample_id if pick else None,
                    "suggested_reused": pick is not None
                    and pick == last_proposal.get(record["stream"]),
                    "suggested_capture_ns": pick.capture_ns if pick else None,
                    "suggested_available_ns": pick.available_ns if pick else None,
                }
            )
        last_proposal = bundle
        rows.append(
            {
                **row_id,
                "cutoff_ns": cutoff,
                "status": status,
                "flags": "|".join(sorted(flags)),
                "age_ns": age,
                "skew_ns": skew,
                "latest_fits": baseline,
                "latest_age_ns": latest_age,
                "latest_skew_ns": latest_skew,
                "hold_fits": hold_fits,
                "hold_age_ns": held_age,
                "proposal": reason,
                "repeated_proposal": repeated,
                "first_use": first_use,
                "minimum_age_ns": required_age,
                "changed": changed,
                "suggested_age_ns": new_age,
                "suggested_skew_ns": new_skew,
            }
        )
    return rows, choices, jumps, conflicts


def _costs(choices):
    """Compare ages on the exact same rows for which a complete proposal exists."""
    per_stream = defaultdict(list)
    for c in choices:
        if c["extra_age_ns"] is not None:
            per_stream[c["stream"]].append(c)
    costs = []
    for stream, batch in sorted(per_stream.items()):
        delays = sorted(c["extra_age_ns"] for c in batch)
        count = len(delays)
        baseline = sum(c["decision_ns"] - c["latest_capture_ns"] for c in batch)
        costs.append(
            {
                "stream": stream,
                "rows": count,
                "older": sum(d > 0 for d in delays),
                "latest_mean_age_ns": baseline // count,
                "proposed_mean_age_ns": (baseline + sum(delays)) // count,
                "extra_p95_ns": delays[(95 * count + 99) // 100 - 1],
                "extra_max_ns": delays[-1],
            }
        )
    return costs


def _exceeds(value, limit) -> bool:
    return limit is not None and value is not None and value > limit


def audit_timing(
    selections: Iterable[Selection],
    observations: Iterable[Observation],
    *,
    max_age_ns: int | None = None,
    max_skew_ns: int | None = None,
    lead_ns: int = 0,
    keep_valid: bool = False,
) -> TimingAudit:
    """Audit a trace. Never infer availability from nominal FPS or command time.

    Each episode uses all streams named by any of its selections. Observation
    IDs need only be unique per (episode, stream). Unknown availability is
    allowed for diagnosis but is never used for a proposed training input.
    Set keep_valid to preserve every row that already meets the constraints.
    """
    for value, label in [(max_age_ns, "max_age_ns"), (max_skew_ns, "max_skew_ns")]:
        if value is not None:
            _number(value, label)
    _number(lead_ns, "lead_ns")
    if type(keep_valid) is not bool:
        raise ValueError("keep_valid must be boolean")
    selected = defaultdict(list)
    for item in selections:
        _validate(item)
        selected[item.episode_index].append(item)
    if not selected:
        raise ValueError("no training rows to check")
    samples = defaultdict(dict)
    for obs in observations:
        _validate(obs)
        bucket = samples[obs.episode_index]
        key = (obs.stream, obs.sample_id)
        if key in bucket:
            raise ValueError(
                f"duplicate observation ID {obs.episode_index}:{obs.stream}:{obs.sample_id}"
            )
        bucket[key] = obs

    rows, choices, jumps = [], [], []
    conflicts = 0
    for ep in sorted(selected):
        r, c, j, n = _episode(
            ep,
            selected[ep],
            samples[ep],
            max_age_ns=max_age_ns,
            max_skew_ns=max_skew_ns,
            lead_ns=lead_ns,
            keep_valid=keep_valid,
        )
        rows.extend(r)
        choices.extend(c)
        jumps.extend(j)
        conflicts += n
    summary = {
        "schema": "robosnip.timing.v1",
        "episodes": len(selected),
        "rows": len(rows),
        "max_age_ns": max_age_ns,
        "max_skew_ns": max_skew_ns,
        "lead_ns": lead_ns,
        "keep_valid": keep_valid,
        "status": dict(Counter(r["status"] for r in rows)),
        "flags": dict(Counter(flag for r in rows for flag in r["flags"].split("|") if flag)),
        "proposal": dict(Counter(r["proposal"] for r in rows)),
        "changed_rows": sum(r["changed"] > 0 for r in rows),
        "latest_fits": sum(r["latest_fits"] for r in rows),
        "hold_fits": sum(r["hold_fits"] for r in rows),
        "distinct_proposals": sum(r["first_use"] for r in rows),
        "repeated_proposals": sum(r["repeated_proposal"] for r in rows),
        "reused_inputs": sum(r["reused"] for r in choices),
        "conflicting_observations": conflicts,
        "clock_reversals": jumps,
        "age_costs": _costs(choices),
    }
    return TimingAudit(summary, rows, choices)
