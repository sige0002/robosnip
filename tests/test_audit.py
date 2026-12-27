from __future__ import annotations

import json
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robosnip import audit
from robosnip.cli import main
from robosnip.demo import FPS, VIEWS
from robosnip.reader import META, VIDEO
from robosnip.source import Source
from robosnip.witness import V2

EPMETA = META.format(chunk_index=0, file_index=0)
KEY = VIEWS[0]
PREFIX = "videos/" + KEY + "/"


def video(root, index, cam=KEY):
    return root / VIDEO.format(chunk_index=0, file_index=index, video_key=cam)


def roll(root, *, orphan=False, duplicate=False):
    """Build the two observed rollover shapes. Each complete file holds 103 frames."""
    info = root / "meta/info.json"
    table = pq.read_table(root / EPMETA).to_pylist()
    table = table[:1] * (2 if orphan else 3)
    table = [dict(row) for row in table]
    for ep, row in enumerate(table):
        row.update(episode_index=ep, length=103)
        row[PREFIX + "file_index"] = 1 if ep == 2 else 0
        row[PREFIX + "from_timestamp"] = 0 if not ep else 103 / FPS
        row[PREFIX + "to_timestamp"] = (103 if not ep else 206) / FPS
    pq.write_table(pa.Table.from_pylist(table), root / EPMETA)
    info.write_text(json.dumps(dict(json.loads(info.read_text()), total_episodes=len(table))))
    if not orphan:
        # Adjust the third episode to cover the end of a second larger file.
        # Use a 19-frame overrun plus 84 assigned frames, identical offset arithmetic.
        table[1].update(length=19)
        table[1][PREFIX + "to_timestamp"] = 122 / FPS
        table[2].update(length=84)
        table[2][PREFIX + "from_timestamp"] = 19 / FPS
        table[2][PREFIX + "to_timestamp"] = 103 / FPS
        pq.write_table(pa.Table.from_pylist(table), root / EPMETA)
    if duplicate or not orphan:
        shutil.copyfile(video(root, 0), video(root, 1))


@pytest.mark.parametrize("orphan,available", [(True, True), (False, True), (True, False)])
def test_rollover_forms(clone, orphan, available, tmp_path):
    roll(clone, orphan=orphan, duplicate=available)
    report = audit(clone, cameras=["overhead"])
    assert report["excluded_episodes"] == [1]
    finding = report["findings"][0]
    assert finding["reasons"] == ["past_end"]
    if available:
        c = finding["candidate"]
        assert c["path"].endswith("/file-001.mp4")
        assert c["unassigned_prefix"] == (103 if orphan else 19)
        assert c.get("unreferenced", False) == orphan
    else:
        assert "candidate" not in finding
    out = tmp_path / "summary.json"
    assert main(["audit", str(clone), "--camera", "overhead", "--strict", "--out", str(out)]) == 3
    assert json.loads(out.read_text()) == report


def test_overlap_and_clock(clone):
    rows = pq.read_table(clone / EPMETA).to_pylist()
    rows[1][PREFIX + "from_timestamp"] -= 1 / FPS
    pq.write_table(pa.Table.from_pylist(rows), clone / EPMETA)
    report = audit(clone, cameras=["overhead"])
    assert report["within_header_bounds"] == []
    assert report["findings"][0]["reasons"] == ["overlap"]
    assert report["findings"][1]["reasons"] == ["clock_or_length", "overlap"]
    assert audit(clone, cameras=["wrist"])["within_header_bounds"] == [0, 1]


def test_invalid_metadata_and_options(clone):
    with pytest.raises(ValueError, match="compare-v2"):
        audit(clone, episodes=[1])
    with pytest.raises(ValueError, match="public"):
        audit(clone, compare_v2="v2.1")
    rows = pq.read_table(clone / EPMETA).to_pylist()
    pq.write_table(pa.Table.from_pylist([rows[0], rows[0]]), clone / EPMETA)
    with pytest.raises(ValueError, match="repeated"):
        audit(clone)


def test_missing_referenced_file_is_error(clone):
    video(clone, 0).rename(clone / "withheld")
    with pytest.raises(FileNotFoundError):
        audit(clone)


@pytest.mark.parametrize("match", [True, False])
def test_witness_decodes_all_frames(monkeypatch, clone, tmp_path, match):
    roll(clone, orphan=True, duplicate=True)
    old = tmp_path / "old"
    (old / "meta").mkdir(parents=True)
    info = dict(codebase_version="v2.1", fps=FPS, total_episodes=2, chunks_size=1000, video_path=V2)
    (old / "meta/info.json").write_text(json.dumps(info))
    test_path = old / V2.format(video_key=KEY, episode_chunk=0, episode_index=1)
    test_path.parent.mkdir(parents=True)
    shutil.copyfile(video(clone, 0, VIEWS[int(not match)]), test_path)

    # Resolve fixture paths under two immutable simulated snapshots.
    def local_open(self, name):
        return ((old if self.revision == "v2.1" else clone) / name).open("rb")

    monkeypatch.setattr(Source, "open", local_open)
    args = dict(cameras=["overhead"], compare_v2="v2.1")
    doc = audit("test/rec", episodes=[1], **args)
    summary = doc["findings"][0]["comparison"]
    assert summary["compared"] == 103
    assert summary["identical"] is match
    assert summary["equal_rgb"] == (103 if match else 0)
    assert doc["excluded_episodes"] == [1]
    with pytest.raises(ValueError, match="select episodes"):
        audit("test/rec", episodes=[0], **args)


def test_export_compared_entries_only(clone, tmp_path, monkeypatch):
    roll(clone, orphan=True, duplicate=True)
    # Use the first camera's video as the reference. The other variant uses
    # the same number of frames but visibly different pixels.
    ref = tmp_path / "ref"
    (ref / "meta").mkdir(parents=True)
    (ref / "meta/info.json").write_text(
        json.dumps(
            dict(
                codebase_version="v2.1", fps=FPS, total_episodes=2, chunks_size=1000, video_path=V2
            )
        )
    )
    ref_cam = ref / V2.format(video_key=KEY, episode_chunk=0, episode_index=1)
    ref_cam.parent.mkdir(parents=True)
    shutil.copyfile(video(clone, 0), ref_cam)

    def local_open(self, name):
        return ((ref if self.revision == "v2.1" else clone) / name).open("rb")

    monkeypatch.setattr(Source, "open", local_open)
    edited = tmp_path / "corrected"
    before = (clone / EPMETA).read_bytes()
    result = audit("fake/recording", cameras=["overhead"], compare_v2="v2.1", overlay=edited)
    assert (clone / EPMETA).read_bytes() == before
    assert len(result["overlay"]) == 1
    assert (edited / "changes.json").is_file()
    original = pq.read_table(clone / EPMETA)
    corrected = pq.read_table(edited / EPMETA)
    assert corrected.schema.equals(original.schema, check_metadata=True)
    prev, current = original.to_pylist(), corrected.to_pylist()
    assert current[0] == prev[0]
    assert current[1] == {
        **prev[1],
        PREFIX + "file_index": 1,
        PREFIX + "from_timestamp": 0.0,
        PREFIX + "to_timestamp": 103 / FPS,
    }
    with pytest.raises(FileExistsError):
        audit("fake/recording", cameras=["overhead"], compare_v2="v2.1", overlay=edited)
    miss = tmp_path / "no"
    shutil.copyfile(video(clone, 0, VIEWS[1]), ref_cam)
    with pytest.raises(ValueError, match="no fully matched"):
        audit("fake/recording", cameras=["overhead"], compare_v2="v2.1", overlay=miss)
    assert not miss.exists()
    with pytest.raises(ValueError, match="requires"):
        audit(clone, overlay=miss)
