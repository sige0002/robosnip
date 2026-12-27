import base64
import hashlib
import io
import json

import av
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from robosnip import capture
from robosnip.demo import FPS, LENGTHS, VIEWS
from robosnip.reader import DATA, META, VIDEO, _select


def alter(root, pattern, edit):
    path = root / pattern.format(file_index=0, chunk_index=0)
    data = pq.read_table(path).to_pylist()
    edit(data)
    pq.write_table(pa.Table.from_pylist(data), path)


def test_all_rows_and_decoded_rgb_against_sequential(dataset):
    doc = capture(dataset, 1, start=11, stop=41, focus=21, width=None)
    first = LENGTHS[0] + 11
    expected = pq.read_table(dataset / DATA.format(file_index=0, chunk_index=0)).to_pylist()
    assert doc["rows"] == expected[first : first + 30]
    for track in doc["cameras"]:
        with av.open(str(dataset / track["path"])) as video:
            frames = list(video.decode(video=0))
            for i, picture in enumerate(track["frames"], first):
                frame = frames[i]
                raw = frame.to_image().tobytes()
                data = Image.open(io.BytesIO(base64.b64decode(picture["image"])))
                assert data.format == "PNG" and data.tobytes() == raw
                assert hashlib.sha256(raw).hexdigest() == picture["rgb_sha256"]
                assert picture["time"] == float(frame.pts * frame.time_base)
                assert picture["time"] == pytest.approx(i / FPS)


def test_default_window_and_at_boundaries(dataset):
    a = capture(dataset, 0)
    assert a["start"] == 0 and a["stop"] == LENGTHS[0]
    for f, x, y in ((0, 0, 24), (42, 18, 66), (83, 59, 84)):
        d = capture(dataset, 1, focus=f, width=200, cameras=["wrist"])
        assert (d["start"], d["stop"], d["focus"]) == (x, y, f)
        assert len(d["cameras"]) == 1
        img = Image.open(io.BytesIO(base64.b64decode(d["cameras"][0]["frames"][0]["image"])))
        assert img.format == "WEBP" and max(img.size) == 200


@pytest.mark.parametrize(
    "opts",
    [
        dict(start=2, stop=2),
        dict(start=-1),
        dict(stop=100),
        dict(focus=90),
        dict(start=6, stop=8, focus=8),
        dict(stop=False),
        dict(width=90),
        dict(width=0),
        dict(cameras=["nope"]),
        dict(cameras=["wrist", VIEWS[1]]),
        dict(focus=1.5),
        dict(start=3.5),
        dict(max_bytes=0),
    ],
)
def test_bad_options(dataset, opts):
    with pytest.raises(ValueError):
        capture(dataset, 0, **opts)


@pytest.mark.parametrize(
    "field,value",
    [
        ("codebase_version", "v2.1"),
        ("video_path", "../extraneous"),
        ("fps", 0),
        ("total_episodes", 0),
        ("chunks_size", 0),
        ("features", {}),
    ],
)
def test_schema(clone, field, value):
    path = clone / "meta/info.json"
    info = json.loads(path.read_text())
    info[field] = value
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        capture(clone, 1)


def test_suffix():
    assert _select(["wrist", "observation.wrist"], ["wrist"]) == ["wrist"]
    with pytest.raises(ValueError, match="ambiguous"):
        _select(["left.wrist", "right.wrist"], ["wrist"])


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.pop(3),
        lambda r: r.insert(3, r[3]),
        lambda r: r[4].update(timestamp=3.2),
        lambda r: r[4].update(index=40),
        lambda r: r[4].update(action=None),
        lambda r: r[4].update(action=[1.0, 2.0]),
        lambda r: r[4].update(action=[1.0, float("nan"), 0.0]),
        lambda r: r[4].update(action=[1.0, float("inf"), 0.0]),
        lambda r: r.reverse(),
    ],
)
def test_refuse_inconsistent_data(clone, change):
    alter(clone, DATA, change)
    with pytest.raises(ValueError):
        capture(clone, 0, start=3, stop=6)


def test_checks_decoded_pts_and_length(clone):
    key = "videos/" + VIEWS[1]

    def change(rows):
        for field in ("/from_timestamp", "/to_timestamp"):
            rows[0][key + field] += 0.38 / FPS

    alter(clone, META, change)
    with pytest.raises(ValueError, match="video time"):
        capture(clone, 0, cameras=["wrist"])


def test_reject_incomplete_clip_even_at_final_frame(clone):
    key = "videos/" + VIEWS[0]

    def change(rows):
        for field in ("/from_timestamp", "/to_timestamp"):
            rows[-1][key + field] += 2 / FPS

    alter(clone, META, change)
    with pytest.raises(ValueError, match="incomplete.*file-000.mp4.*needs PTS"):
        capture(clone, 1, start=80, cameras=["overhead"])


def test_video_path_must_exist(clone):
    p = clone / VIDEO.format(video_key=VIEWS[0], chunk_index=0, file_index=0)
    p.rename(p.with_suffix(".missing"))
    with pytest.raises(FileNotFoundError):
        capture(clone, 0)


def test_episode_in_second_metadata_shard(clone):
    p = clone / META.format(chunk_index=0, file_index=0)
    table = pq.read_table(p)
    pq.write_table(table.slice(1), clone / META.format(chunk_index=0, file_index=1))
    pq.write_table(table.slice(0, 1), p)
    doc = capture(clone, 1, start=25, stop=26)
    assert doc["rows"][0]["index"] == 25 + LENGTHS[0]
