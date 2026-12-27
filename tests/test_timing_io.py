import csv
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robosnip.cli import main
from robosnip.timing import audit_timing
from robosnip.timing.inputs import read_trace
from robosnip.timing.mcap import _nearest, _stamp, read_mcap

HEAD = "episode_index,frame_index,decision_ns,stream,sample_id"
INLINE = HEAD + ",capture_ns,available_ns"
EPOCH = 1_710_111_222_123_456_789


def invoke(path, out, *flags):
    return main(["timing", str(path), "--out", str(out), *flags])


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_atomic_trace_review_and_unsafe_html_labels(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text(
        INLINE + f"\n0,4,{EPOCH},arm</script>,123,{EPOCH - 1},{EPOCH}\n", encoding="utf-8"
    )
    orig = path.read_bytes()
    out = tmp_path / "out"
    assert invoke(path, out, "--lead-ms", "0.000001", "--strict") == 3
    assert read(out / "rows.csv")[0]["cutoff_ns"] == str(EPOCH - 1)
    assert read(out / "choices.csv")[0]["availability"] == "arrived_after_cutoff"
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "arm</script>" not in html and r"arm\u003c/script>" in html
    assert "<!--SOURCE-->" not in html and f'"{EPOCH}"' in html
    assert invoke(path, out) == 2
    assert path.read_bytes() == orig
    assert invoke(path, tmp_path / "pass", "--strict", "--no-html") == 0
    assert not (tmp_path / "pass/index.html").exists()
    with pytest.raises(SystemExit):
        invoke(path, out, "--lead-ms", "0.0000001")


def test_parquet_catalog_preserves_integer_ids_and_skips_payload(tmp_path):
    path = tmp_path / "decisions.parquet"
    pq.write_table(
        pa.table(
            {
                "episode_index": [1],
                "frame_index": [1],
                "decision_ns": [EPOCH],
                "stream": ["eye"],
                "sample_id": [100],
                "rgb": [b"unused"],
            }
        ),
        path,
    )
    src = tmp_path / "full.csv"
    src.write_text(
        "episode_index,stream,sample_id,capture_ns,available_ns\n"
        f"1,eye,100,{EPOCH - 3},{EPOCH + 1}\n1,eye,17,{EPOCH - 4},{EPOCH - 1}\n"
    )
    out = tmp_path / "repair"
    assert (
        invoke(
            path, out, "--observations", str(src), "--max-age-ms", "0.000004", "--max-skew-ms", "0"
        )
        == 0
    )
    assert read(out / "choices.csv")[0]["suggested_id"] == "17"
    assert json.loads((out / "summary.json").read_text())["source"]["kind"] == "catalog"
    assert invoke(path, tmp_path / "invalid") == 2
    assert not (tmp_path / "invalid").exists()
    assert invoke(src, tmp_path / "invalid", "--stream", "test") == 2


def test_inline_repeat_with_unknown_arrival_and_missing(tmp_path):
    path = tmp_path / "inline.csv"
    path.write_text(INLINE + "\n1,0,3,wrist,w0,1,\n1,1,5,wrist,w0,1,\n1,2,7,wrist,,,\n")
    rows, obs, _ = read_trace(path)
    assert len(rows) == 3 and len(obs) == 1 and rows[-1].sample_id is None
    assert audit_timing(rows, obs).summary["reused_inputs"] == 1
    assert invoke(path, tmp_path / "plan", "--strict") == 3


@pytest.mark.parametrize(
    "data",
    [
        INLINE + ",stream\n",
        INLINE + "\n1,2,3,e,x,1,2,4\n",
        INLINE + "\n1,2,3,e,x,1\n",
        INLINE + "\n1,2,3,e,x,1,2\n1,3,5,e,x,2,3\n",
        INLINE + "\n1,2,3.0,e,x,1,2\n",
        INLINE + '\n1,2,3,"unclosed\n',
        "index,timestamp\n0,0.000\n",
    ],
)
def test_invalid_csv(tmp_path, data):
    f = tmp_path / "log.csv"
    f.write_text(data)
    with pytest.raises(ValueError):
        read_trace(f)


def test_reject_unsupported_file(tmp_path):
    with pytest.raises(ValueError, match="CSV"):
        read_trace(tmp_path / "dataset.bin")
    with pytest.raises(ValueError, match="raw DROID"):
        read_trace(tmp_path / "raw.h5", Path("other.csv"))
    f = tmp_path / "float.parquet"
    pq.write_table(
        pa.table(
            {
                "episode_index": [1],
                "frame_index": [1],
                "decision_ns": [1],
                "stream": ["eye"],
                "sample_id": [100.0],
                "capture_ns": [0],
                "available_ns": [1],
            }
        ),
        f,
    )
    with pytest.raises(ValueError, match="sample_id"):
        read_trace(f)


def test_droid_late_interval_and_skips(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "trajectory.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("observation/timestamp")
        g["control/policy_start"] = [50, 100, 130]
        g["skip_action"] = [False, True, False]
        g["cameras/42_estimated_capture"] = [18, 90, 120]
        g["cameras/42_read_end"] = [45, 98, 127]
    rows, sources, meta = read_trace(path)
    assert [r.frame_index for r in rows] == [0, 2]
    assert meta["skipped"] == 1 and sources[1].earliest == 127_000_000
    assert invoke(path, tmp_path / "test", "--lead-ms", "4") == 0
    assert [c["availability"] for c in read(tmp_path / "test/choices.csv")] == [
        "unknown",
        "arrived_after_cutoff",
    ]
    with h5py.File(path, "r+") as f:
        del f["observation/timestamp/cameras/42_read_end"]
    assert invoke(path, tmp_path / "error") == 2
    with h5py.File(path, "r+") as f:
        del f["observation/timestamp/cameras"]
    assert invoke(path, tmp_path / "error") == 2
    with h5py.File(path, "r+") as f:
        del f["observation"]
    assert invoke(path, tmp_path / "error") == 2


def _cdr(t):
    return b"\0\1\0\0" + struct.pack("<iII", 0, t, 1) + b"\0"


def test_mcap_reference(tmp_path):
    writer = pytest.importorskip("mcap.writer")
    path = tmp_path / "episode.mcap"
    with path.open("wb") as f:
        w = writer.Writer(f)
        w.start(profile="ros2")
        schema = w.register_schema(name="sensor_msgs/msg/JointState", encoding="ros2msg", data=b"")
        c = w.register_channel(topic="sensor", message_encoding="cdr", schema_id=schema)
        t = w.register_channel(topic="cmd", message_encoding="cdr", schema_id=schema)
        for channel, stamp, log in [(c, 8, 10), (t, 18, 20), (c, 19, 25), (t, 29, 30)]:
            w.add_message(channel, log, _cdr(stamp), log)
        w.finish()
    flags = ["--ticks", "cmd", "--stream", "sensor", "--reference", "nearest"]
    assert invoke(path, tmp_path / "example", *flags, "--strict") == 3
    picks = read(tmp_path / "example/choices.csv")
    assert [c["sample_id"] for c in picks] == ["1", "1"]
    assert [c["suggested_id"] for c in picks] == ["0", "1"]
    rows, _, _ = read_mcap(path, "cmd", ["sensor"], "latest")
    assert [r.sample_id for r in rows] == ["0", "1"]
    for bad in [
        [],
        ["--observations", "x"],
        flags + ["--stream", "sensor"],
        flags + ["--stream", "other"],
    ]:
        assert invoke(path, tmp_path / "unused", *bad) == 2
    path.write_bytes(b"broken")
    assert invoke(path, tmp_path / "bad", *flags) == 2


def test_cdr_envelope_and_nearest():
    schema = SimpleNamespace(name="sensor_msgs/Image")
    channel = SimpleNamespace(topic="/a", message_encoding="cdr")
    big = b"\0" * 4 + struct.pack(">iII", 2, 3, 1) + b"\0"
    assert _stamp(schema, channel, big) == 2_000_000_003
    for bad in [b"", _cdr(0), _cdr(10**9), big[:-1] + b"X"]:
        with pytest.raises(ValueError):
            _stamp(schema, channel, bad)
    assert _nearest([4, 5, 5, 9], 7) == 1


@pytest.mark.parametrize("reference", ["latest", "nearest"])
def test_mcap_reset_is_visible_across_chunks(tmp_path, reference):
    writer = pytest.importorskip("mcap.writer")
    path = tmp_path / "rewind.mcap"
    with path.open("wb") as f:
        w = writer.Writer(f, chunk_size=1)
        w.start(profile="ros2")
        schema = w.register_schema(name="sensor_msgs/msg/JointState", encoding="ros2msg", data=b"")
        c = w.register_channel(topic="sensor", message_encoding="cdr", schema_id=schema)
        t = w.register_channel(topic="cmd", message_encoding="cdr", schema_id=schema)
        for channel, log in [(c, 4), (t, 8), (c, 11), (t, 17), (c, 8), (t, 9)]:
            w.add_message(channel, log, _cdr(log - 1), log)
        w.finish()
    flags = ["--ticks", "cmd", "--stream", "sensor", "--reference", reference]
    assert invoke(path, tmp_path / "out", *flags, "--strict") == 3
    rows = read(tmp_path / "out/rows.csv")
    assert [int(r["decision_ns"]) for r in rows] == [8, 17, 9]
    assert {r["status"] for r in rows} == {"clock_conflict"}
    assert {r["proposal"] for r in rows} == {"clock_conflict"}


def test_mcap_latest_reports_individual_arrivals_even_before_complete_set(tmp_path):
    writer = pytest.importorskip("mcap.writer")
    path = tmp_path / "startup.mcap"
    with path.open("wb") as f:
        w = writer.Writer(f)
        w.start(profile="ros2")
        schema = w.register_schema(name="sensor_msgs/msg/JointState", encoding="ros2msg", data=b"")
        for topic, log in [("a", 6), ("cmd", 7), ("z", 8)]:
            ch = w.register_channel(topic=topic, message_encoding="cdr", schema_id=schema)
            w.add_message(ch, log, _cdr(log - 1), log)
        w.finish()
    decisions, obs, _ = read_mcap(path, "cmd", ["a", "z"], "latest")
    report = audit_timing(decisions, obs)
    assert report.rows[0]["proposal"] == "missing_ready_input"
    assert [r["sample_id"] for r in report.choices] == ["0", None]
    assert [r["latest_id"] for r in report.choices] == ["0", None]
    assert [r["availability"] for r in report.choices] == ["ready", "missing"]
    assert all(r["suggested_id"] is None for r in report.choices)
