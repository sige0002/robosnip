"""Construct tiny synthetic clocks with the observed packet envelope."""

import csv
import json
import struct
from fractions import Fraction

import av
import numpy as np
import pytest

from robosnip.cli import main
from robosnip.svo import export_svo, scan, take
from robosnip.svo.snapshots import resolve
from robosnip.svo.stream import payloads
from robosnip.timing import audit_timing, read_trace

START = 1_700_000_000_123_756_789
TIMES = (START, START + 66_123_765, START + 11_000_000_000)


def _pack(times=TIMES, *, serial=123, footer=True, payload=None):
    def nal(t):
        return b"\0\0\0\1" + bytes([t << 1, 1, 99, 99])

    head = struct.pack("<iIIIf", -11, 1280, 720, serial, 60).ljust(276, b"\0")
    index = b""
    for i, t in enumerate(times):
        key = i == 0
        if payload is None:
            data = nal(32) + nal(33) + nal(34) + nal(19) if key else nal(1)
        else:
            data = payload[i]
        flag = 3 if key else 0
        # Nonzero padding also occurs in real recordings.
        index += struct.pack("<QII", len(head), flag, 0x87FF5570)
        head += (
            struct.pack("<IQII", i, t, flag, len(data))
            + data
            + struct.pack("<Q", t // 1000)
            + bytes(256)
        )
    return head + (index + struct.pack("<I", len(times)) if footer else b"")


def _h5(path, clocks, skip=None):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        g = f.create_group("observation/timestamp")
        q = np.array(next(iter(clocks.values())))
        g["control/policy_start"] = q + 5
        g["skip_action"] = np.zeros(len(q), dtype=bool) if skip is None else skip
        for camera, ms in clocks.items():
            t = np.array(ms)
            g[f"cameras/{camera}_frame_received"] = t
            g[f"cameras/{camera}_estimated_capture"] = t - 41
            g[f"cameras/{camera}_read_end"] = t + 2


def test_index_and_exact_timing_report(tmp_path):
    root = tmp_path / "raw"
    cams = root / "recordings" / "SVO"
    cams.mkdir(parents=True)
    ms = [t // 1_000_000 for t in TIMES]
    t = cams / "input.svo"
    t.write_bytes(_pack())
    indexed = scan(t)
    assert indexed.indexed and indexed.serial == "123"
    assert [f.stamp_ns for f in indexed.frames] == list(TIMES)
    _h5(root / "trajectory.h5", {"123": ms})
    out = tmp_path / "index"
    assert main(["svo", str(root), "--index-only", "--out", str(out), "--strict"]) == 0
    assert not (out / "raw").exists()
    with (out / "frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    assert int(frames[1]["pts_us"]) == TIMES[1] // 1000 - TIMES[0] // 1000
    sel, obs, _ = read_trace(out / "training.csv")
    assert audit_timing(sel, obs).summary["status"] == {"ok": 3}
    assert main(["svo", str(t), "--index-only", "--out", str(out)]) == 2
    assert t.read_bytes() == _pack()


def test_missing_footer_and_equal_counts_shift(tmp_path):
    t = tmp_path / "in.svo"
    t.write_bytes(_pack(footer=False))
    h = tmp_path / "trajectory.h5"
    ms = [s // 1_000_000 for s in TIMES[1:]] + [TIMES[-1] // 1_000_000 + 10]
    _h5(h, {"123": ms}, [True, False, False])
    out = tmp_path / "review"
    assert (
        main(["svo", str(t), "--trajectory", str(h), "--index-only", "--out", str(out), "--strict"])
        == 3
    )
    s = json.loads((out / "summary.json").read_text())
    assert s["active_decisions"] == 2 and s["active_incomplete"] == 1
    c = s["cameras"]["123"]
    assert c["frames"] == c["h5_rows"] == 3 and not c["indexed"]
    assert c["active_shifted"] == 1 and c["not_assigned_svo_frames"] == 1
    assert c["active_shifted_index_error_ms"] == {
        "comparable": 1,
        "index_read_after_policy": 0,
        "earlier": 1,
        "later": 0,
        "min": ms[0] - ms[1],
        "max": ms[0] - ms[1],
        "median_abs": ms[1] - ms[0],
    }
    with (out / "alignment.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["sample_id"] for r in rows] == ["1", "2", ""]
    assert int(rows[1]["index_minus_received_ms"]) == ms[0] - ms[1]
    assert [r["status"] for r in rows] == ["shifted", "shifted", "missing"]
    sel, obs, _ = read_trace(out / "training.csv")
    assert audit_timing(sel, obs).summary["status"] == {"ok": 1, "unknown": 1}


def test_ambiguous_millisecond_or_duplicate_h5_held_back(tmp_path):
    ms = START // 1_000_000
    for n, (timestamps, targets) in enumerate(
        [
            ([START, START + 18_000], [ms]),
            ([START], [ms, ms]),
        ]
    ):
        t = tmp_path / "camera.svo"
        t.write_bytes(_pack(timestamps))
        h = tmp_path / "trajectory.h5"
        _h5(h, {"123": targets, "234": targets})
        r = export_svo(t, tmp_path / f"job{n}", trajectory=h, index_only=True)
        assert r["omitted_cameras"] == ["234"]
        assert r["cameras"]["123"]["status"] == {"ambiguous": len(targets)}
        assert r["active_incomplete"] == len(targets)


def test_broken_packets_and_wrong_serial_are_not_guessed(tmp_path):
    out = tmp_path / "out"
    path = tmp_path / "partial.svo"
    full = _pack()
    for blob in [
        b"",
        _pack([]),
        _pack([START, START]),
        _pack([START, START - 50_000]),
        full[:-1],
        full[:-4] + struct.pack("<I", 33),
        full[:310],
        _pack(footer=False)[:-1],
        _pack(payload=[b"broken"] * 3),
        full[:296] + b"\0\0\0\1\x02\x01" + full[302:],
        full[:-36] + bytes(8) + full[-28:],
        full[:328] + bytes(8) + full[336:],
        full[:292] + struct.pack("<I", 2**30) + full[296:],
        b"bad!" + full[4:],
    ]:
        path.write_bytes(blob)
        with pytest.raises(ValueError):
            export_svo(path, out, index_only=True)
        assert not out.exists()
    path.write_bytes(full)
    h = tmp_path / "wrong.h5"
    _h5(h, {"456": [START // 1_000_000]})
    with pytest.raises(ValueError, match="no timing column"):
        export_svo(path, out, trajectory=h, index_only=True)
    (tmp_path / "other.svo").write_bytes(full)
    with pytest.raises(ValueError, match="multiple SVO"):
        export_svo(tmp_path, out, index_only=True)
    with pytest.raises(ValueError, match="requires video export"):
        export_svo(path, out, index_only=True, pixels=True)
    original = scan(path)
    path.write_bytes(full[:302] + b"\x25" + full[303:])
    with pytest.raises(ValueError, match="changed"):
        list(payloads(original))


@pytest.fixture()
def encoded():
    if "libx265" not in av.codecs_available:
        pytest.skip("synthetic HEVC test requires the libx265 encoder")
    ctx = av.CodecContext.create("libx265", "w")
    ctx.pix_fmt = "yuv420p"
    ctx.width, ctx.height = 2560, 720
    ctx.time_base, ctx.framerate = Fraction(1, 15), 15
    ctx.options = {
        "preset": "ultrafast",
        "tune": "zerolatency",
        "x265-params": "log-level=error:bframes=0:info=0:repeat-headers=1:pools=none:frame-threads=1:keyint=30",
    }
    data = []
    for i in range(3):
        raw = np.full((1080, 2560), 128, dtype=np.uint8)
        raw[:720] = 32 + i
        data.extend(bytes(p) for p in ctx.encode(av.VideoFrame.from_ndarray(raw, format="yuv420p")))
    data.extend(bytes(p) for p in ctx.encode(None))
    return data


def test_decoded_yuv_and_packet_copy(tmp_path, encoded):
    path = tmp_path / "recording.svo"
    path.write_bytes(_pack(payload=encoded))
    out = tmp_path / "export"
    report = export_svo(path, out, pixels=True)
    assert report["verified"] == "packets_and_pixels"
    assert json.loads((out / "raw/123_timestamps.json").read_text()) == [
        t // 1_000_000 for t in TIMES
    ]
    with av.open(str(out / "raw/123.mp4")) as f:
        assert [p.pts * p.time_base for p in f.decode(video=0)] == [
            Fraction(t // 1000 - START // 1000, 1_000_000) for t in TIMES
        ]


def test_take_both_cameras_at_policy_start(tmp_path, encoded):
    import h5py
    from PIL import Image

    root = tmp_path / "example"
    root.mkdir()
    (root / "a.svo").write_bytes(_pack(payload=encoded))
    (root / "b.svo").write_bytes(_pack(payload=encoded, serial=234, footer=False))
    ms = [t // 1_000_000 for t in TIMES]
    h = root / "trajectory.h5"
    _h5(h, {"123": [ms[1], ms[2], ms[2] + 70], "234": ms})
    with h5py.File(h, "a") as f:
        f["action/joint_position"] = np.arange(21).reshape(3, 7)
        f["observation/robot_state/ok"] = [True, False, True]
        f["action/grip"] = [1.1, 2.2, 3.3]
    dest = tmp_path / "snap"
    t = ms[2] - ms[1]
    code = main(
        [
            "take",
            str(root),
            "--at-ms",
            str(t + 2),
            "--at-ms",
            "0",
            "--within-ms",
            "2",
            "--out",
            str(dest),
        ]
    )
    assert code == 0
    report = json.loads((dest / "rows.json").read_text())
    assert report["sources"]["123"]["indexed"]
    assert not report["sources"]["234"]["indexed"]
    first, second = report["rows"]
    assert [first["frame_index"], second["frame_index"]] == [1, 0]
    assert first["offset_ms"] == t and first["request_minus_start_ms"] == 2
    assert first["action"]["joint_position"] == list(range(7, 14))
    assert first["action"]["grip"] == 2.2
    assert not first["observation/robot_state"]["ok"]
    assert first["cameras"]["123"]["sample_id"] == "2"
    assert first["cameras"]["234"]["sample_id"] == "1"
    for cam in first["cameras"].values():
        for side in ("left", "right"):
            with Image.open(dest / cam[side]) as png:
                assert png.mode == "RGB" and png.size == (1280, 720)
    again = tmp_path / "again"
    assert (
        main(
            ["take", str(root / "a.svo"), "--trajectory", str(h), "--row", "1", "--out", str(again)]
        )
        == 0
    )
    assert take(root / "a.svo", tmp_path / "one", trajectory=h, rows=[1])["omitted_cameras"] == [
        "234"
    ]
    with pytest.raises(FileExistsError):
        take(root, dest, rows=[1])
    conflict = tmp_path / "bad"
    with pytest.raises(ValueError, match="missing"):
        take(root, conflict, rows=[0, 2])
    assert not conflict.exists()
    with h5py.File(h, "a") as f:
        f["action/grip"][0] = float("nan")
    with pytest.raises(ValueError, match="[Cc]ompliant"):
        take(root, conflict, rows=[0])
    assert not conflict.exists()


def test_time_resolution_boundaries():
    decisions = [111, 222, 333, 345]
    skip = [True, False, False, False]
    assert list(resolve(decisions, skip, (), [111, 223], 1)) == [1, 2]
    assert list(resolve(decisions, skip, [3, 1], (), 0)) == [3, 1]
    for rows, offsets, within, why in [
        ([], [], 0, "either"),
        ([1], [0], 0, "either"),
        ([True], [], 0, "nonnegative"),
        ([0], [], 0, "skip_action"),
        ([1], [], 1, "tolerance"),
        ([4], [], 0, "outside"),
        ([], [-1], 0, "nonnegative"),
        ([], [110], 110, "skip_action"),
        ([], [221], 109, "earlier"),
        ([], [111, 112], 2, "more than one"),
    ]:
        with pytest.raises(ValueError, match=why):
            resolve(decisions, skip, rows, offsets, within)
    for ticks in [[1, 1], [1, 0]]:
        with pytest.raises(ValueError, match="strictly"):
            resolve(ticks, [False] * 2, [], [0], 0)


def test_snapshot_rejects_missing_values(tmp_path):
    t = tmp_path / "in.svo"
    t.write_bytes(_pack())
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="trajectory.h5"):
        take(t, out, rows=[0])
    h = tmp_path / "trajectory.h5"
    _h5(h, {"123": [s // 1_000_000 for s in TIMES]})
    with pytest.raises(ValueError, match="missing DROID action"):
        take(t, out, trajectory=h, rows=[0])
    assert not out.exists()


def test_preview_clock_conflict_and_timestamp_report(tmp_path, encoded):
    import h5py

    t = tmp_path / "input.svo"
    t.write_bytes(_pack(payload=encoded))
    h = tmp_path / "trajectory.h5"
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="requires trajectory"):
        export_svo(t, out, preview=True)
    ms = [s // 1_000_000 for s in TIMES]
    times = [ms[0] - 66, *ms[:2]]
    _h5(h, {"123": times})
    with h5py.File(h, "a") as f:
        f["observation/timestamp/cameras/123_read_start"] = times
    assert main(["svo", str(t), "--out", str(out), "--preview", "--trajectory", str(h)]) == 0
    stats = json.loads((out / "summary.json").read_text())["cameras"]["123"]
    assert stats["active_index_read_after_policy"] == 2
    assert stats["active_shifted_index_error_ms"]["index_read_after_policy"] == 1
    with (out / "alignment.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[1]["index_h5_row"] == "2"
    assert int(rows[1]["index_read_start_minus_policy_ms"]) == times[2] - times[1] - 5
    assert not rows[2]["index_h5_row"] and not rows[2]["index_read_start_minus_policy_ms"]
    html = (out / "index.html").read_text()
    payload = json.loads(html.split('id="data">')[1].split("</script>")[0])
    assert len(payload["123"]["photos"]) == 3
    assert payload["123"]["rows"][1]["sample"] == 0
    assert "Private report" in html and str(tmp_path) not in html
    assert "default-src 'none'" in html and "<!--DATA-->" not in html
    with pytest.raises(ValueError, match="requires trajectory"):
        export_svo(t, tmp_path / "no", trajectory=h, preview=True, index_only=True)


def test_image_grid_uses_nearest_raw_stamp_then_unique_hdf5_row(tmp_path, encoded):
    import h5py

    from robosnip.svo import sample_frames

    t = tmp_path / "view.svo"
    stamps = [START + i * 1_000_000 for i in (0, 80, 160)]
    t.write_bytes(_pack(stamps, payload=encoded))
    recording = scan(t)
    assert [
        p.index
        for p in sample_frames(recording, 0, step_ns=120_000_000, count=2, tolerance_ns=40_000_000)
    ] == [0, 1]
    assert [p.index for p in sample_frames(recording, 1, step_ns=80_000_000, count=2)] == [1, 2]
    for start, step, count, tol, reason in [
        (1, 80_000_001, 2, 50_000_000, "beyond"),
        (0, 120_000_000, 2, 39_999_999, "within tolerance"),
        (0, 40_000_000, 2, 40_000_000, "repeats"),
        (-1, 1, 2, 1, "outside"),
        (True, 1, 2, 1, "outside"),
        (0, 1, 0, 1, "count"),
        (0, 0, 1, 1, "interval"),
        (0, 1, 1, -1, "nonnegative"),
    ]:
        with pytest.raises(ValueError, match=reason):
            sample_frames(recording, start, step_ns=step, count=count, tolerance_ns=tol)
    h = tmp_path / "trajectory.h5"
    times = [v // 1_000_000 for v in stamps]
    _h5(h, {"123": times[1:] + [times[2] + 80]})
    with h5py.File(h, "a") as f:
        f["action/joint_position"] = np.arange(3)
        f["observation/robot_state/grip"] = np.array([0.0, 1.0, 0.0])
    dest = tmp_path / "clip"
    assert (
        main(
            [
                "take",
                str(tmp_path),
                "--image",
                "123:1",
                "--step-ms",
                "75",
                "--count",
                "2",
                "--within-ms",
                "5",
                "--out",
                str(dest),
            ]
        )
        == 0
    )
    first, last = json.loads((dest / "rows.json").read_text())["rows"]
    assert first["frame_index"] == 0 and first["cameras"]["123"]["sample_id"] == "1"
    assert last["image_error_ns"] == 5_000_000 and last["frame_index"] == 1
    assert last["image_target_ns"] == stamps[1] + 75_000_000
    assert last["action"]["joint_position"] == 1
    assert "request_minus_start_ms" not in first
    for args in [
        ["--row", "2", "--count", "2"],
        ["--image", "123:1"],
        ["--image", "123:a"],
        ["--image", "123:0", "--step-ms", "80", "--count", "2"],
        ["--image", "456:0", "--step-ms", "80", "--count", "2"],
    ]:
        assert main(["take", str(tmp_path), *args, "--out", str(tmp_path / "bad")]) == 2
        assert not (tmp_path / "bad").exists()


def test_image_grid_agrees_with_linear_nearest_with_dropouts(tmp_path):
    from robosnip.svo import sample_frames

    rng = np.random.default_rng(51122)
    times = [START + int(x) for x in np.cumsum(rng.integers(2000, 200000000, 250))]
    p = tmp_path / "synthetic.svo"
    p.write_bytes(_pack(times))
    r = scan(p)
    for initial in (0, 1, 10, 75, 92, 210):
        for gap in (12_000_000, 250_000_000, 1_500_000_000):
            for tol in (5_000_000, 60_000_000, 200_000_000):
                want = [times[initial] + k * gap for k in range(6)]
                expected = [min(range(len(times)), key=lambda n: abs(times[n] - t)) for t in want]
                valid = (
                    len(set(expected)) == len(want)
                    and want[-1] <= times[-1]
                    and all(abs(times[i] - t) <= tol for i, t in zip(expected, want, strict=True))
                )
                options = dict(step_ns=gap, count=len(want), tolerance_ns=tol)
                if valid:
                    assert [f.index for f in sample_frames(r, initial, **options)] == expected
                else:
                    with pytest.raises(ValueError):
                        sample_frames(r, initial, **options)


def test_droid_clips_never_pair_shifted_rows_by_number(tmp_path, encoded):
    import h5py

    from robosnip.svo import DroidClips

    root = tmp_path / "data"
    root.mkdir()
    times = [START + i * 50_000_000 for i in range(3)]
    ms = [x // 1_000_000 for x in times]
    for serial in [123, 456]:
        (root / f"{serial}.svo").write_bytes(
            _pack(times, serial=serial, payload=encoded, footer=serial == 123)
        )
    with pytest.raises(ValueError, match="trajectory"):
        DroidClips(root)
    h5 = root / "trajectory.h5"
    _h5(h5, {"123": [ms[1], ms[2], ms[2] + 50], "456": ms, "777": ms})
    with pytest.raises(ValueError, match="missing"):
        DroidClips(root)
    with h5py.File(h5, "a") as h:
        h["action/joint_position"] = np.arange(21).reshape(3, 7)
        h["observation/robot_state/status"] = [1, 2, 3]
    opts = dict(count=2, step_ms=50, within_ms=0, size=(60, 40))
    dataset = DroidClips(root, **opts)
    assert len(dataset) == 1 and dataset.omitted_cameras == ("777",)
    assert dataset.unindexed == ("456",)
    assert dataset.sample_ids(0) == {"123": [1, 2], "456": [0, 1]}
    assert dataset.__getitems__([]) == []
    batch = dataset.__getitems__([0, 0])
    assert batch[0]["rgb"]["123"].shape == (2, 40, 60, 3)
    assert batch[0]["clocks_ns"]["123"].tolist() == times[1:]
    assert batch[1]["clocks_ns"]["456"].tolist() == times[:2]
    assert dataset.between(0)["sample_offsets"].tolist() == [0, 1]
    first = dataset[0]
    streamed = list(dataset)
    assert len(streamed) == 1
    for k in ("123", "456"):
        np.testing.assert_array_equal(batch[1]["rgb"][k], first["rgb"][k])
        np.testing.assert_array_equal(streamed[0]["rgb"][k], first["rgb"][k])
        assert not np.shares_memory(batch[0]["rgb"][k], batch[1]["rgb"][k])
    right = DroidClips(root / "123.svo", trajectory=h5, eye="right", **opts)
    assert right[0]["rgb"]["123"].shape == (2, 40, 60, 3)
    assert right[0]["action"]["joint_position"][1].tolist() == list(range(7, 14))
    out = tmp_path / "index.json"
    assert (
        main(
            [
                "windows",
                str(root),
                "--count",
                "2",
                "--step-ms",
                "50",
                "--within-ms",
                "0",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["windows"] == [
        dict(rows=[0, 1], peak_ns=0, sample_ids=dataset.sample_ids(0))
    ]
    assert main(["windows", str(root), "--clock", "bad", "--out", str(tmp_path / "bad")]) == 2
    for kw in [
        dict(eye="center"),
        dict(size=10),
        dict(size=(0, 1)),
        dict(size=(2560, 720)),
        dict(count=True),
    ]:
        with pytest.raises(ValueError):
            DroidClips(root, **kw)
    for i in [-1, 1]:
        with pytest.raises(IndexError):
            dataset[i]
    with h5py.File(h5, "a") as h:
        h["action/grip"] = [float("nan"), 0.0, 0.0]
    with pytest.raises(ValueError, match="changed"):
        dataset[0]
    with pytest.raises(ValueError, match="finite"):
        DroidClips(root, **opts)
