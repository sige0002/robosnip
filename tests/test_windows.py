"""Compare to exhaustive shared-row selection including overlapping tolerance bands."""

import itertools
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robosnip import plan_clips
from robosnip.cli import main
from robosnip.windows import Window


def test_exhaustive_cadence_including_overlapping_error_bands():
    rng = np.random.default_rng(996)
    overlaps = wide = 0
    for _ in range(400):
        n = int(rng.integers(1, 11))
        d = int(rng.integers(1, 5))
        k = int(rng.integers(1, 6))
        h = int(rng.integers(1, 22))
        limit = int(rng.integers(0, 35))
        raw = np.cumsum(rng.integers(1, 18, (n, d)), axis=0)
        q = raw + np.arange(d) * 1_000_000_000_000_000_000
        plan = plan_clips(
            {f"t{i}": v for i, v in enumerate(q.T)}, count=k, step_ns=h, tolerance_ns=limit
        )
        expected = {}
        for start in range(n):
            if (raw[-1] - raw[start]).min() < (k - 1) * h:
                continue
            best = None
            for tail in itertools.combinations(range(start + 1, n), k - 1):
                rows = [start, *tail]
                error = abs(raw[rows] - raw[start] - h * np.arange(k)[:, None]).max()
                if best is None or error < best:
                    best = error
            if best is not None and best <= limit:
                expected[start] = best
        found = {}
        for w in plan.windows:
            rows = list(w.rows)
            assert len(rows) == k and rows == sorted(set(rows))
            assert np.max(abs(raw[rows] - raw[rows[0]] - h * np.arange(k)[:, None])) == w.peak_ns
            found[rows[0]] = w.peak_ns
        assert found == expected and set(plan.excluded) == set(range(n)) - set(expected)
        overlaps += sum(v == "distinct" for v in plan.excluded.values())
        wide += int(limit * 2 >= h and k > 1 and bool(expected))
    assert wide > 0 and overlaps > 0


def test_minimax_can_need_a_row_that_is_not_nearest_on_any_clock():
    clocks = {"a": [0, 50, 65, 95, 130], "b": [0, 105, 120, 180, 220]}
    plan = plan_clips(clocks, count=2, step_ns=100, tolerance_ns=40)
    assert plan.windows[0] == Window((0, 2), 35)
    assert [int(np.argmin(abs(np.array(v) - 100))) for v in clocks.values()] == [3, 1]


def test_repeated_nearest_can_use_other_valid_rows_in_order():
    t = {"single": [0, 14, 32, 40]}
    plan = plan_clips(t, count=4, step_ns=10, tolerance_ns=12)
    assert plan.windows == (Window((0, 1, 2, 3), 12),)
    assert plan_clips(t, count=4, step_ns=10, tolerance_ns=11).excluded[0] == "distinct"
    plan = plan_clips(t, count=4, step_ns=10, tolerance_ns=1)
    assert plan.excluded[0] == "timing"


def test_cannot_cross_episodes_clocks_or_invalid_rows():
    v = {"a": [0, 10, 20, 30, 40, 50, 60, 70], "b": [40, 50, 60, 70, 80, 90, 90, 100]}
    expected = (Window((0, 1), 0), Window((2, 3), 0), Window((6, 7), 0))
    p = plan_clips(
        v,
        count=2,
        step_ns=10,
        tolerance_ns=0,
        valid=[True] * 4 + [False, True, True, True],
        episodes=["first"] * 2 + ["second"] * 6,
    )
    assert p.windows == expected
    assert p.excluded[4] == "invalid" and p.excluded[5] == "short"
    assert plan_clips({"a": [0, 9]}, count=2, step_ns=10, tolerance_ns=10).windows == ()


@pytest.mark.parametrize(
    "clocks,options",
    [
        ({}, {}),
        ({"x": []}, {}),
        ({"": [1]}, {}),
        ({"a": 2}, {}),
        ({"a": [1], "b": [2, 3]}, {}),
        ({"x": [0, 1.0]}, {}),
        ({"x": [np.timedelta64(1, "ns")]}, {}),
        ({"a": [True]}, {}),
        ({"a": [1]}, dict(valid=[1])),
        ({"a": [1]}, dict(episodes=[""])),
        ({"a": [1]}, dict(step_ns=False)),
        ({"a": [1]}, dict(step_ns=-1)),
        ({"a": [1]}, dict(count=0)),
        ({"a": [1]}, dict(tolerance_ns=-1)),
    ],
)
def test_invalid_clock_options(clocks, options):
    with pytest.raises(ValueError):
        plan_clips(clocks, **dict(dict(count=2, step_ns=2, tolerance_ns=0), **options))


def test_windows_csv_and_parquet_agree_with_large_integer_ns(tmp_path):
    a = 1700000000000000011
    t = 250_000_000
    rows = [dict(episode=i // 4, ok=i != 3, front=a + i * t, arm=4 + i * t) for i in range(9)]
    lines = ["episode,ok,front,arm", *[",".join(map(str, r.values())) for r in rows]]
    src = tmp_path / "input.csv"
    src.write_text("\n".join(lines))
    table = tmp_path / "table.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table)
    opts = [
        "--clock",
        "front",
        "--clock",
        "arm",
        "--valid",
        "ok",
        "--episode-column",
        "episode",
        "--count",
        "3",
        "--within-ms",
        "0",
        "--strict",
    ]
    results = []
    for path in [src, table]:
        out = path.with_suffix(path.suffix + ".json")
        args = ["windows", str(path), *opts, "--out", str(out)]
        assert main(args) == 0
        results.append(json.loads(out.read_text()))
        assert main(args) == 2
    assert results[0] == results[1]
    assert [c["rows"] for c in results[0]["windows"]] == [[0, 1, 2], [4, 5, 6], [5, 6, 7]]
    assert (
        main(["windows", str(src), *opts, "--count", "20", "--out", str(tmp_path / "short.json")])
        == 3
    )
    for i, extra in enumerate(
        [[], ["--clock", "missing"], opts + ["--clock", "ok"], opts + ["--trajectory", "x"]]
    ):
        assert main(["windows", str(src), *extra, "--out", str(tmp_path / f"e{i}")]) == 2
    for raw in ["t,ok\n0,true\n1,a", "t,ok\n0,1,2", 't,ok\n"x,1\n', "t,ok,t\n0,1,0", "t,ok\n4.5,1"]:
        src.write_text(raw)
        assert (
            main(
                [
                    "windows",
                    str(src),
                    "--clock",
                    "t",
                    "--valid",
                    "ok",
                    "--out",
                    str(tmp_path / "bad"),
                ]
            )
            == 2
        )
