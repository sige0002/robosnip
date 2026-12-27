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


def _encoded(path, *, mismatch=False):
    """Encode deterministic all-intra frames, with a possible last-frame change."""
    import av
    from PIL import Image

    with av.open(str(path), "w", format="mp4") as output:
        stream = output.add_stream("mpeg4", rate=FPS)
        codec = stream.cctx if hasattr(stream, "cctx") else stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 64, "yuv420p"
        codec.gop_size = 1
        for i in range(103):
            bright = 255 if mismatch and i == 102 else i
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), (bright,) * 3))
            frame.pts = i
            output.mux(stream.encode(frame))
        output.mux(stream.encode())


@pytest.fixture
def proposal(clone, tmp_path, monkeypatch):
    roll(clone, orphan=True, duplicate=True)
    # Leave one view for the all-camera clean case. The partial test restores the other.
    info = clone / "meta/info.json"
    metadata = json.loads(info.read_text())
    metadata["features"].pop(VIEWS[1])
    info.write_text(json.dumps(metadata))
    ref = tmp_path / "previous"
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
    _encoded(video(clone, 1))
    shutil.copyfile(video(clone, 1), ref_cam)
    current, previous = "a" * 40, "b" * 40

    def virtual_repo(self, name):
        return ({previous: ref, current: clone}[self.revision] / name).open("rb")

    monkeypatch.setattr(Source, "open", virtual_repo)
    folder = tmp_path / "overlay"
    audit("test/rec", revision=current, compare_v2=previous, overlay=folder)
    return folder, clone, ref_cam


def test_review_matches_pins_and_clears_corrected_boundaries(proposal, tmp_path):
    from robosnip import review

    folder, clone, _ = proposal
    untouched = (clone / EPMETA).read_bytes()
    assert main(["review", "test/rec", str(folder), "--out", str(folder / "report")]) == 2
    assert not (folder / "report").exists()
    report = tmp_path / "review.json"
    assert main(["review", "test/rec", str(folder), "--out", str(report)]) == 0
    verified = json.loads(report.read_text())
    assert verified == review("test/rec", folder)
    assert verified["original_findings"] == 1
    assert verified["compared_frames"] == 103
    assert verified["findings"] == [] and verified["excluded_episodes"] == []
    assert (clone / EPMETA).read_bytes() == untouched
    with pytest.raises(ValueError, match="dataset"):
        review("other/rec", folder)
    with pytest.raises(ValueError, match="headers"):
        review("test/rec", folder, headers="unknown")


def test_review_checks_other_cameras_even_when_manifest_omits_them(proposal, tmp_path):
    folder, clone, _ = proposal
    info = clone / "meta/info.json"
    metadata = json.loads(info.read_text())
    metadata["features"][VIEWS[1]] = metadata["features"][VIEWS[0]]
    info.write_text(json.dumps(metadata))
    output = tmp_path / "after.json"
    assert main(["review", "test/rec", str(folder), "--out", str(output)]) == 3
    refs = json.loads(output.read_text())["findings"]
    assert refs and all(r["camera"] == VIEWS[1] for r in refs)
    assert "length" in refs[0]


def test_one_wrong_frame_prevents_export_and_review(proposal, tmp_path):
    from robosnip import review

    folder, _, ref_cam = proposal
    _encoded(ref_cam, mismatch=True)
    kwargs = dict(revision="a" * 40, compare_v2="b" * 40)
    summary = audit("test/rec", **kwargs)["findings"][0]["comparison"]
    assert summary["equal_rgb"] == 102 and summary["compared"] == 103
    assert not summary["identical"]
    new = tmp_path / "unverified"
    with pytest.raises(ValueError, match="no fully matched"):
        audit("test/rec", overlay=new, **kwargs)
    assert not new.exists()
    with pytest.raises(ValueError, match="pixels differ"):
        review("test/rec", folder)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("digest", "inventory"),
        ("extra", "inventory"),
        ("tracking", "comparison"),
        ("duplicate", "unique"),
        ("unpin", "pinned"),
        ("other_cell", "regenerated"),
        ("link", "regular files"),
    ],
)
def test_review_rejects_edits_even_after_rehash(proposal, change, reason):
    import hashlib

    from robosnip import review

    folder, _, _ = proposal
    manifest = folder / "changes.json"
    doc = json.loads(manifest.read_text())
    if change == "digest":
        doc["files"][0]["original_sha256"] = "0" * 64
    elif change == "extra":
        (folder / "unrelated").touch()
    elif change == "tracking":
        doc["changes"][0]["comparison"]["equal_rgb"] -= 1
    elif change == "duplicate":
        doc["changes"].append(doc["changes"][0])
    elif change == "unpin":
        doc["revision"] = "main"
    elif change == "link":
        (folder / "link").symlink_to(manifest)
    else:
        table = folder / EPMETA
        rows = pq.read_table(table).to_pylist()
        rows[0]["tasks"] = ["another recording"]
        pq.write_table(pa.Table.from_pylist(rows), table)
        doc["files"][0]["updated_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=reason):
        review("test/rec", folder)


def offline_pair(clone, tmp_path):
    roll(clone, orphan=True, duplicate=True)
    info = clone / "meta/info.json"
    metadata = json.loads(info.read_text())
    metadata["features"].pop(VIEWS[1])
    info.write_text(json.dumps(metadata))
    ref = tmp_path / "original"
    (ref / "meta").mkdir(parents=True)
    (ref / "meta/info.json").write_text(
        json.dumps(
            dict(
                codebase_version="v2.1", fps=FPS, total_episodes=2, chunks_size=1000, video_path=V2
            )
        )
    )
    old = ref / V2.format(video_key=KEY, episode_chunk=0, episode_index=1)
    old.parent.mkdir(parents=True)
    _encoded(video(clone, 1))
    shutil.copyfile(video(clone, 1), old)
    return ref, old


def test_private_local_pair_and_joint_substitution(clone, tmp_path):
    from robosnip import review

    ref, old = offline_pair(clone, tmp_path)
    out = tmp_path / "changes"
    raw = (clone / EPMETA).read_bytes()
    doc = audit(clone, local_v2=ref, overlay=out)
    assert doc["source"]["requests"] == doc["reference"]["requests"] == 0
    assert (clone / EPMETA).read_bytes() == raw
    assert str(tmp_path) not in (out / "changes.json").read_text()
    checked = review(clone, out, local_v2=ref)
    assert checked["compared_frames"] == 103 and checked["findings"] == []
    with pytest.raises(ValueError, match="local-v2"):
        review(clone, out)
    _encoded(old, mismatch=True)
    with pytest.raises(ValueError, match="pixels differ"):
        review(clone, out, local_v2=ref)
    shutil.copyfile(old, video(clone, 1))
    with pytest.raises(ValueError, match="evidence"):
        review(clone, out, local_v2=ref)


def test_local_cli_metadata_edits_and_paths(clone, tmp_path):
    ref, _ = offline_pair(clone, tmp_path)
    dest = tmp_path / "proposal"
    args = [str(clone), "--local-v2", str(ref)]
    assert main(["audit", *args, "--overlay", str(dest), "--out", str(tmp_path / "a.json")]) == 0
    assert (
        main(["review", str(clone), str(dest), *args[1:], "--out", str(tmp_path / "r.json")]) == 0
    )
    (ref / "meta/info.json").write_text("{}")
    assert (
        main(["review", str(clone), str(dest), *args[1:], "--out", str(tmp_path / "r2.json")]) == 2
    )
    for kwargs in [{"compare_v2": "main"}, {"overlay": ref / "writes"}, {"overlay": clone / "new"}]:
        with pytest.raises(ValueError):
            audit(clone, local_v2=ref, **kwargs)
    for root in ["missing/root", clone]:
        with pytest.raises(ValueError):
            audit(root, local_v2=clone)


def test_detect_signed_clock_error_and_layout_contracts(clone):
    path = clone / EPMETA
    rows = pq.read_table(path).to_pylist()
    for key in ("from_timestamp", "to_timestamp"):
        rows[0][PREFIX + key] += 0.005
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert audit(clone)["findings"] == []
    issue = audit(clone, clock_ms=1)["findings"][0]
    assert issue["clock_error_ms"] == pytest.approx(5)
    assert issue["reasons"] == ["clock_tolerance"]
    with pytest.raises(ValueError):
        audit(clone, clock_ms=float("nan"))
    for row, begin, end in zip(rows, [84, 0], [103, 84], strict=True):
        row[PREFIX + "from_timestamp"] = begin / FPS
        row[PREFIX + "to_timestamp"] = end / FPS
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert not audit(clone)["findings"]
    issues = audit(clone, check_layout=True)["findings"]
    assert [r["reasons"] for r in issues] == [["assignment_order"]] * 2
    assert {r["order_with"][0] for r in issues} == {0, 1}
    shutil.copyfile(path, clone / META.format(chunk_index=0, file_index=1))
    with pytest.raises(ValueError, match="unexpected metadata"):
        audit(clone, check_layout=True)
