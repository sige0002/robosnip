import copy
import csv
import json

import pytest

from robosnip import capture, check_source, load, trim, unpack, write
from robosnip.cli import main
from robosnip.report import encode


@pytest.fixture(scope="module")
def sample(dataset):
    return capture(dataset, 1, start=37, stop=51, focus=43)


def test_offline_trim_removes_source_paths(dataset, sample, tmp_path):
    doc = copy.deepcopy(sample)
    doc["tasks"] = ["never-export"]
    doc["source"]["files"] = {"private/path": {"size": 100, "bytes": 10}}
    new = trim(doc, start=40, stop=48, cameras=["wrist"], hide_tasks=True)
    assert new["rows"] == sample["rows"][3:11]
    assert len(new["cameras"]) == 1 and new["focus"] == 43
    assert new["cameras"][0]["frames"] == sample["cameras"][1]["frames"][3:11]
    assert doc["tasks"] and len(doc["cameras"]) == 2
    f = write(new, tmp_path / "clip.html")
    for secret in ("never-export", "overhead", "private/path", str(dataset)):
        assert secret not in f.read_text()
    assert load(f) == new
    check_source(new, dataset)
    with pytest.raises(FileExistsError):
        write(new, f)


def test_untrusted_text_cannot_terminate_inert_json(sample, tmp_path):
    doc = copy.deepcopy(sample)
    value = "</script><script>alert(1)</script>🔥"
    doc["tasks"] = [value]
    doc["signals"]["action"][1] = value
    file = write(doc, tmp_path / "saved.html")
    actual = file.read_text()
    assert value not in actual and "default-src 'none'" in actual
    assert load(file) == doc


def test_verify_detects_script_and_payload_changes(tmp_path, sample):
    p = write(sample, tmp_path / "clip.html")
    content = p.read_bytes()
    p.write_bytes(content.replace(b'"start":37', b'"start":38'))
    with pytest.raises(ValueError, match="checksum"):
        load(p)
    p.write_bytes(content + b"\n<script></script>")
    with pytest.raises(ValueError, match="viewer"):
        load(p)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(schema="unknown"),
        lambda d: d.update(focus=43.25),
        lambda d: d["rows"][0].update(timestamp=True),
        lambda d: d["rows"][0]["action"].__setitem__(1, False),
        lambda d: d["rows"][0]["action"].__setitem__(1, "=1+1"),
        lambda d: d["rows"][0]["action"].__setitem__(1, float("nan")),
        lambda d: d["signals"].clear(),
        lambda d: d["cameras"][0]["frames"][0].update(time=0),
        lambda d: d["cameras"][0]["frames"][0].update(image="bad!"),
        lambda d: d["cameras"][0]["frames"][0].update(rgb_sha256="bad"),
        lambda d: d["cameras"][0].update(key="../file"),
        lambda d: d["cameras"][0]["frames"].pop(),
    ],
)
def test_malformed_documents(sample, change):
    doc = copy.deepcopy(sample)
    change(doc)
    with pytest.raises(ValueError):
        encode(doc)


def test_provenance_and_diagnostic(dataset, sample):
    with pytest.raises(ValueError, match="original public"):
        check_source(sample, "someone/else")
    changed = copy.deepcopy(sample)
    changed["rows"][0]["action"][1] += 0.2
    with pytest.raises(ValueError, match="rows"):
        check_source(changed, dataset)
    changed = copy.deepcopy(sample)
    changed["cameras"][0]["frames"][1]["rgb_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="native YUV matches"):
        check_source(changed, dataset)


@pytest.mark.parametrize("lossless", [True, False])
def test_unpack_files(dataset, lossless, tmp_path):
    clip = capture(dataset, 1, start=42, stop=44, width=None if lossless else 170)
    root = tmp_path / "files"
    unpack(clip, root)
    doc = json.loads((root / "clip.json").read_text())
    name = doc["cameras"][1]["frames"][1]["image"]
    assert name == "camera-01/000043." + ("png" if lossless else "webp")
    assert (root / name).stat().st_size > 0
    rows = list(csv.DictReader((root / "rows.csv").read_text().splitlines()))
    assert len(rows) == 2
    assert float(rows[1]["camera-01.pts_s"]) == clip["cameras"][1]["frames"][1]["time"]
    with pytest.raises(FileExistsError):
        unpack(clip, root)


def test_cli_end_to_end(dataset, tmp_path, capsys):
    data = str(dataset)
    f = str(tmp_path / "evidence.html")
    short = str(tmp_path / "s.html")
    cmd = ["clip", data, "--episode", "1", "--at", "43", "--camera", "overhead", "--out", f]
    assert main(cmd) == 0
    assert main(cmd) == 2 and "already exists" in capsys.readouterr().err
    assert main(["trim", f, "--frames", "42:45", "--hide-tasks", "--out", short]) == 0
    assert load(short)["tasks"] == []
    assert main(["verify", short, "--against", data]) == 0
    assert main(["unpack", short, "--out", str(tmp_path / "u")]) == 0
    assert main(["clip", data, "--camera", "bogus", "--out", str(tmp_path / "bad")]) == 2
    with pytest.raises(SystemExit) as err:
        main(["clip", data, "--frames", "20:10"])
    assert err.value.code == 2
