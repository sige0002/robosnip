"""Exercise independent sample tables, conservative fallback and the read cap."""

import io
import struct

import pytest

from robosnip import audit
from robosnip.cli import main
from robosnip.demo import FPS
from robosnip.mp4 import WINDOW, WINDOWS, Unsupported, sample_count


def video(root):
    return next((root / "videos").rglob("*.mp4"))


def rewrite(blob, tag, offset, value):
    at = blob.index(tag) + offset
    return blob[:at] + struct.pack(">I", value) + blob[at + 4 :]


def test_counts_match_demuxer(dataset):
    auto = audit(dataset)
    sparse = audit(dataset, headers="sparse")
    demuxed = audit(dataset, headers="pyav")
    assert sparse == auto
    assert all(f["reader"] == "sparse" and f["frames"] == 103 for f in sparse["files"])
    assert demuxed["files"] == [dict(f, reader="pyav") for f in sparse["files"]]
    with pytest.raises(ValueError, match="headers"):
        audit(dataset, headers="invalid")


@pytest.mark.parametrize(
    "tag,offset,bad",
    [
        (b"stts", 12, 102),  # decode-time entry count
        (b"stsz", 12, 104),  # sample-size entry count
        (b"mdhd", 20, 1),  # media duration
    ],
)
def test_reject_conflicting_counts_even_in_auto(clone, tag, offset, bad):
    p = video(clone)
    p.write_bytes(rewrite(p.read_bytes(), tag, offset, bad))
    with pytest.raises(ValueError, match="inconsistent MP4"):
        audit(clone)


def test_bad_box_and_wrong_rate(dataset):
    data = video(dataset).read_bytes()
    with pytest.raises(ValueError, match="extends past"):
        sample_count(io.BytesIO(data[:-1]), FPS)
    with pytest.raises(ValueError, match="fps"):
        sample_count(io.BytesIO(data), FPS + 1)


@pytest.mark.parametrize("tag,offset,value", [(b"elst", 16, 1), (b"stts", 8, 2), (b"mdhd", 4, 1)])
def test_unfamiliar_clocks_require_demuxer(dataset, tag, offset, value):
    blob = rewrite(video(dataset).read_bytes(), tag, offset, value)
    with pytest.raises(Unsupported):
        sample_count(io.BytesIO(blob), FPS)


def test_auto_uses_fallback_for_unrecognized_box(clone, tmp_path):
    p = video(clone)
    # Valid skippable box, outside the deliberately small sparse profile.
    with p.open("ab") as fd:
        fd.write(struct.pack(">I4s", 8, b"skip"))
    doc = audit(clone)
    assert sorted(f["reader"] for f in doc["files"]) == ["pyav", "sparse"]
    assert not doc["findings"]
    with pytest.raises(ValueError, match="unsupported sparse"):
        audit(clone, headers="sparse")
    out = tmp_path / "check.json"
    assert main(["audit", str(clone), "--headers", "sparse", "--out", str(out)]) == 2
    assert not out.exists()


def test_probe_does_not_walk_payload(dataset):
    class CountReads(io.BytesIO):
        sizes = []

        def read(self, n=-1):
            self.sizes.append(n)
            return super().read(n)

    file = CountReads(video(dataset).read_bytes())
    assert sample_count(file, FPS) == 103
    assert 1 <= len(file.sizes) <= WINDOWS
    assert max(file.sizes) <= WINDOW
    assert sum(file.sizes) < len(file.getvalue()) // 10
