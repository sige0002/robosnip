import itertools
import random
from dataclasses import replace

import pytest

from robosnip.timing import Observation, Selection, audit_timing


def _brute(groups, decision, lead, age, skew):
    # Enumerate every Cartesian product. This is intentionally independent
    # of the production time index and its descending sweep over captures.
    eligible = [
        [
            s
            for s in group
            if s.available_ns is not None
            and s.available_ns <= decision - lead
            and (age is None or decision - s.capture_ns <= age)
        ]
        for group in groups
    ]
    if skew is None and all(eligible):
        return [
            min(group, key=lambda s: (-s.capture_ns, s.available_ns, s.sample_id)).sample_id
            for group in eligible
        ]
    candidates = []
    for combo in itertools.product(*eligible):
        stamps = [s.capture_ns for s in combo]
        extent = max(stamps) - min(stamps)
        if extent <= skew:
            keys = [(-s.capture_ns, s.available_ns, s.sample_id) for s in combo]
            candidates.append((-min(stamps), extent, keys))
    if not candidates:
        return [None] * len(groups)
    return [key[2] for key in min(candidates)[-1]]


def test_against_every_bundle():
    rng = random.Random(7321)
    recovered = 0
    for _ in range(400):
        groups = []
        for name in "abcd"[: rng.randint(1, 4)]:
            group = []
            for i in range(rng.randint(1, 6)):
                stamp = rng.randrange(10)
                avail = stamp + rng.randrange(5) if rng.random() > 0.05 else None
                group.append(Observation(0, name, str(i), stamp, avail))
            groups.append(group)
        obs = list(itertools.chain.from_iterable(groups))
        rng.shuffle(obs)
        age = rng.choice([None, 0, 3, 8, 20])
        lead = rng.randrange(3)
        skew = rng.choice([None, 0, 1, 2, 5])
        times = [0, 5, 8, 11, 15]
        selected = [
            Selection(0, i, t, g[0].stream, "0") for i, t in enumerate(times) for g in groups
        ]
        rng.shuffle(selected)
        result = audit_timing(selected, obs, lead_ns=lead, max_age_ns=age, max_skew_ns=skew)
        for row, t in zip(result.rows, times, strict=True):
            expected = _brute(groups, t, lead, age, skew)
            actual = [x["suggested_id"] for x in result.choices if x["decision_ns"] == t]
            assert actual == expected
            if row["latest_fits"]:
                assert row["proposal"] == "complete"
            elif row["proposal"] == "complete":
                recovered += 1
    assert recovered > 0


def test_latest_is_not_joint():
    samples = [
        Observation(0, "a", "new", 95, 98),
        Observation(0, "b", "one", 70, 99),
        Observation(0, "a", "older", 71, 89),
        Observation(0, "a", "fresh", 74, 93),
    ]
    selections = [Selection(0, 3, 100, "a", "new"), Selection(0, 3, 100, "b", "one")]
    result = audit_timing(selections, samples, max_age_ns=30, max_skew_ns=5)
    assert result.summary["flags"] == {"over_skew": 1}
    assert result.rows[0]["latest_skew_ns"] == 25
    assert result.rows[0]["suggested_skew_ns"] == 1
    assert [c["suggested_id"] for c in result.choices] == ["older", "one"]
    assert result.rows[0]["changed"] == 1
    blocked = audit_timing(selections, samples, max_age_ns=29, max_skew_ns=5)
    assert blocked.rows[0]["proposal"] == "age_limit"
    assert all(x["suggested_id"] is None for x in blocked.choices)


def test_availability_bounds():
    samples = [
        Observation(0, "camera", "0", 5, 12, 7),
        Observation(0, "camera", "1", 12, None),
        Observation(0, "camera", "2", 16, None),
        Observation(0, "camera", "3", 18, 20),
    ]
    keys = ["0", "0", "0", "0", "1", "2", "3", "missing", None]
    times = [6, 7, 11, 12, 14, 15, 19, 20, 21]
    result = audit_timing(
        [Selection(0, i, t, "camera", keys[i]) for i, t in enumerate(times)], samples
    )
    assert [s["availability"] for s in result.choices] == [
        "arrived_after_cutoff",
        "unknown",
        "unknown",
        "ready",
        "unknown",
        "captured_after_cutoff",
        "arrived_after_cutoff",
        "missing",
        "missing",
    ]
    assert [s["suggested_id"] for s in result.choices] == [
        None,
        None,
        None,
        "0",
        "0",
        "0",
        "0",
        "3",
        "3",
    ]
    assert result.summary["status"] == {"violation": 3, "unknown": 5, "ok": 1}
    assert result.summary["reused_inputs"] == 3


def test_reversal_and_contradiction_quarantine_only_one_episode():
    selections = [
        Selection(0, 1, 4, "a", "0"),
        Selection(0, 0, 5, "a", "0"),
        Selection(1, 0, 8, "a", "0"),
        Selection(2, 0, 7, "a", "0"),
        Selection(3, 0, 9, "a", "0"),
    ]
    samples = [
        Observation(0, "a", "0", 3, 5),
        Observation(1, "a", "0", 6, 6),
        Observation(2, "a", "0", 7, 2),
    ]
    result = audit_timing(selections, samples)
    assert [r["status"] for r in result.rows] == [
        "clock_conflict",
        "clock_conflict",
        "ok",
        "clock_conflict",
        "unknown",
    ]
    assert result.summary["clock_reversals"] == [
        {"episode_index": 0, "frame_index": 1, "delta_ns": -1}
    ]
    assert result.summary["conflicting_observations"] == 1
    assert [c["suggested_id"] for c in result.choices] == [None, None, "0", None, None]
    assert "arrived_after_cutoff" not in result.summary["flags"]


def test_stream_disappears_without_crossing_episode():
    sels = [
        Selection(0, 0, 3, "a", "x"),
        Selection(0, 1, 7, "b", "y"),
        Selection(1, 0, 10, "b", "y"),
    ]
    obs = [Observation(0, "a", "x", 1, 2), Observation(0, "b", "y", 4, 6)]
    result = audit_timing(sels, obs)
    assert len(result.choices) == 5
    assert result.summary["proposal"] == {"complete": 1, "missing_ready_input": 2}
    assert result.summary["flags"] == {"missing": 3}


def test_invalid_inputs():
    obs = Observation(0, "a", "key", 45, 50)
    sel = Selection(0, 0, 50, "a", "key")
    for item in (
        replace(sel, frame_index=True),
        replace(sel, stream=""),
        replace(sel, sample_id="=bad"),
        replace(sel, decision_ns=2**63),
        replace(sel, episode_index=-1),
    ):
        with pytest.raises(ValueError):
            audit_timing([item], [obs])
    for items, sources in [
        ([sel, sel], [obs]),
        ([sel], [obs, obs]),
        ([], [obs]),
        ([sel, replace(sel, stream="b", decision_ns=49)], [obs]),
    ]:
        with pytest.raises(ValueError):
            audit_timing(items, sources)
    with pytest.raises(ValueError):
        audit_timing([sel], [obs], max_age_ns=-1)


def test_keep_valid_is_opt_in():
    samples = [
        Observation(0, "a", "x", 3, 6),
        Observation(0, "b", "y", 4, 6),
        Observation(0, "a", "z", 4, 7),
    ]
    selections = [Selection(0, 0, 7, "a", "x"), Selection(0, 0, 7, "b", "y")]
    normal = audit_timing(selections, samples, max_skew_ns=1)
    retained = audit_timing(selections, samples, keep_valid=True, max_skew_ns=1)
    assert normal.rows[0]["status"] == retained.rows[0]["status"] == "ok"
    assert normal.summary["changed_rows"] == 1
    assert retained.summary["changed_rows"] == 0
    assert retained.rows[0]["suggested_skew_ns"] == 1
    assert retained.rows[0]["minimum_age_ns"] == 3
    fixed = audit_timing(selections, samples, keep_valid=True, max_skew_ns=0)
    assert fixed.summary["changed_rows"] == 1
    with pytest.raises(ValueError):
        audit_timing(selections, samples, keep_valid=1)


def test_latest_joint_reading_inside_a_fixed_pair_of_cameras():
    obs = [
        Observation(0, "a", "left", 50, 51),
        Observation(0, "b", "right", 80, 90),
        Observation(0, "c", "old", 55, 60),
        Observation(0, "c", "new", 75, 79),
        Observation(0, "c", "later", 78, 102),
        Observation(0, "c", "widens", 90, 95),
        Observation(0, "c", "same", 75, 84),
    ]
    selections = [Selection(0, 0, 100, s, None) for s in "abc"]
    report = audit_timing(selections, obs, max_skew_ns=31)
    assert [c["suggested_id"] for c in report.choices] == ["left", "right", "new"]
    assert report.rows[0]["suggested_skew_ns"] == 30
    assert report.rows[0]["suggested_age_ns"] == 50
    assert report.summary["age_costs"][2] == {
        "stream": "c",
        "rows": 1,
        "older": 1,
        "latest_mean_age_ns": 10,
        "proposed_mean_age_ns": 25,
        "extra_p95_ns": 15,
        "extra_max_ns": 15,
    }
    assert report.choices[2]["extra_age_ns"] == 15
    assert report.choices[2]["latest_id"] == "widens"


def test_age_costs_exclude_unresolved_and_show_cost_of_keeping_an_original():
    samples = [
        Observation(0, "a", "old", 9, 10),
        Observation(0, "a", "new", 10, 11),
    ]
    rows = [Selection(0, i, 9 + i, "a", "old") for i in range(21)]
    audit = audit_timing(rows, samples, keep_valid=True)
    cost = audit.summary["age_costs"][0]
    assert cost["rows"] == 20
    assert cost["older"] == 19
    assert cost["extra_p95_ns"] == cost["extra_max_ns"] == 1
    assert audit.choices[0]["extra_age_ns"] is None
    assert audit_timing(rows, samples).summary["age_costs"][0]["older"] == 0


def test_hold_previous_set_expires_and_never_crosses_episodes():
    obs = [
        Observation(0, "a", "1", 2, 3),
        Observation(0, "a", "2", 10, 10),
        Observation(0, "b", "1", 3, 4),
        Observation(0, "b", "2", 11, 13),
    ]
    rows = [Selection(0, i, t, s, None) for i, t in enumerate([5, 10, 11, 13]) for s in "ab"]
    rows.append(Selection(1, 0, 13, "a", "2"))
    audit = audit_timing(rows, obs, max_age_ns=8, max_skew_ns=2)
    assert [r["hold_age_ns"] for r in audit.rows] == [3, 8, 9, 3, None]
    assert [r["hold_fits"] for r in audit.rows] == [True, True, False, True, False]
    assert audit.summary["hold_fits"] == 3
    assert audit.summary["latest_fits"] == audit.summary["distinct_proposals"] == 2
    assert audit.summary["repeated_proposals"] == 1
    assert sum(c["suggested_reused"] for c in audit.choices) == 2
    # With just the second decision there is no previously seen set to hold.
    one = audit_timing(rows[2:4], obs, max_age_ns=8, max_skew_ns=2)
    assert one.rows[0]["proposal"] == "complete" and one.summary["hold_fits"] == 0
