import io
import os
import random
from types import SimpleNamespace

import pytest
import requests
from mp4_cases import movie

from robosnip import audit, capture
from robosnip.audit import _header
from robosnip.source import BLOCK, Source

PIN = "3" * 40


class Response:
    def __init__(self, payload, start=0, stop=None, pin=PIN):
        self.history = [SimpleNamespace(headers={"X-Repo-Commit": pin})] if pin else []
        end = min(len(payload), stop or len(payload))
        self.headers = {"Content-Range": f"bytes {start}-{end - 1}/{len(payload)}"}
        self.payload = payload[start:end]
        self.status_code = 206

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def iter_content(self, chunk_size):
        for i in range(0, len(self.payload), chunk_size):
            yield self.payload[i : i + chunk_size]


def connection(monkeypatch, payload):
    calls = []

    def fetch(self, url, headers, **kwargs):
        assert headers["Accept-Encoding"] == "identity"
        rev, name = url.split("resolve/", 1)[1].split("/", 1)
        left, right = map(int, headers["Range"][6:].split("-"))
        calls.append((rev, name, left, right))
        body = payload if isinstance(payload, bytes) else (payload / name).read_bytes()
        return Response(body, left, right + 1)

    monkeypatch.setattr(requests.Session, "get", fetch)
    return calls


def test_remote_capture_pinned_and_budgeted(monkeypatch, dataset):
    calls = connection(monkeypatch, dataset)
    d = capture("test/data", 1, start=35, stop=45, focus=42)
    assert calls[0][0] == "main" and all(c[0] == PIN for c in calls[1:])
    ref = capture(dataset, 1, start=35, stop=45, focus=42)
    assert d == {**ref, "source": d["source"]}
    assert d["source"]["revision"] == PIN
    total = d["source"]["received_bytes"]
    assert total == sum(x["bytes"] for x in d["source"]["files"].values())
    assert total == sum(p.stat().st_size for p in dataset.rglob("*") if p.is_file())
    assert capture("test/data", 1, start=35, stop=45, focus=42, max_bytes=total) == d
    with pytest.raises(ValueError, match="budget"):
        capture("test/data", 1, max_bytes=230)


def test_audit_does_not_need_data_tables(monkeypatch, dataset):
    calls = connection(monkeypatch, dataset)
    assert audit("test/data")["excluded_episodes"] == []
    assert not any(row[1].startswith("data/") for row in calls)


def test_seek_matches_bytesio(monkeypatch):
    payload = random.Random(128).randbytes(4 * BLOCK + 44)
    calls = connection(monkeypatch, payload)
    ref = io.BytesIO(payload)
    with Source("test/data", PIN) as src, src.open("v.mp4") as f:
        rng = random.Random(25)
        for _ in range(70):
            offset = rng.randint(0, len(payload) + 1)
            count = rng.randint(0, BLOCK * 2)
            assert f.seek(offset) == ref.seek(offset)
            assert f.read(count) == ref.read(count)
            assert f.tell() == ref.tell()
        assert f.seek(-4, os.SEEK_END) == len(payload) - 4
        buf = bytearray(9)
        assert f.readinto(buf) == 4 and buf[:4] == payload[-4:]
        assert f.seek(-5, os.SEEK_CUR) == len(payload) - 5
        assert f.read() == payload[-5:]
        with pytest.raises(ValueError):
            f.seek(-1)
        with pytest.raises(ValueError):
            f.seek(0, 9)
        assert len(calls) == 5 and src.received == len(payload)
    with pytest.raises(ValueError, match="closed"):
        f.read()


@pytest.mark.parametrize(
    "status,message",
    [(401, "public"), (403, "public"), (404, "missing"), (418, "HTTP"), (416, "HTTP")],
)
def test_errors(status, message, monkeypatch):
    r = Response(b"abc")
    r.status_code = status
    monkeypatch.setattr(requests.Session, "get", lambda *a, **k: r)
    with Source("test/data") as src, pytest.raises((OSError, ValueError), match=message):
        src.open("meta/info.json").read()


@pytest.mark.parametrize(
    "attack", ["short", "long", "offset", "range", "encoding", "pin", "whole", "missing"]
)
def test_reject_inconsistent_responses(attack, monkeypatch):
    r = Response(b"abc")
    if attack == "short":
        r.payload = b"x"
    if attack == "long":
        r.payload = b"abcd"
    if attack == "offset":
        r.headers["Content-Range"] = "bytes 1-3/4"
    if attack == "range":
        r.headers = {}
    if attack == "encoding":
        r.headers["Content-Encoding"] = "gzip"
    if attack == "pin":
        r.history[0].headers["X-Repo-Commit"] = "a" * 40
    if attack == "whole":
        r.status_code = 200
        r.headers = {"Content-Length": str(BLOCK + 1)}
    if attack == "missing":
        r.history = []
    monkeypatch.setattr(requests.Session, "get", lambda *a, **k: r)
    with Source("test/data", PIN if attack == "pin" else "main") as src, pytest.raises(ValueError):
        src.open("meta/info.json").read()
    assert src.received <= src.limit


def test_interrupted_response_is_charged(monkeypatch):
    r = Response(b"1234567890")

    def broken(chunk_size):
        yield b"1234"
        raise requests.ConnectionError

    r.iter_content = broken
    monkeypatch.setattr("time.sleep", lambda n: None)
    monkeypatch.setattr(requests.Session, "get", lambda *a, **k: r)
    with Source("test/data", PIN, 10) as src, pytest.raises(ValueError, match="budget"):
        src.open("meta/info.json").read()
    assert src.received == 4 and src.requests == 1


def test_small_file_and_retry(monkeypatch):
    ok = Response(b"one")
    ok.status_code = 200
    ok.headers = {"Content-Length": "3"}
    limited = Response(b"")
    limited.status_code = 429
    responses = iter([limited, ok])
    monkeypatch.setattr("time.sleep", lambda n: None)
    monkeypatch.setattr(requests.Session, "get", lambda *a, **k: next(responses))
    with Source("test/data") as src:
        assert src.open("meta/info.json").read() == b"one"
    assert src.requests == 2


def test_confined_paths_and_invalid_options(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    other = tmp_path / "other.txt"
    other.write_text("secret")
    (root / "link").symlink_to(other)
    with Source(root) as src:
        for path in ("../other.txt", "link", "/absolute", "./a", "prefix//name", "file?q=bad"):
            with pytest.raises(ValueError):
                src.open(path)
    with Source("test/data") as src, pytest.raises(ValueError, match="pin"):
        src.open("other")
    for bad in (("x",), ("test/data", "../"), ("test/data", "main", 0), (root, PIN)):
        with pytest.raises(ValueError):
            Source(*bad)


def test_video_errors_surface_once_outside_decoder(monkeypatch):
    calls = connection(monkeypatch, b"0123456789")
    with Source("test/data", PIN, 5) as src:
        with pytest.raises(ValueError, match="budget"), src.video("test.mp4") as stream:
            assert stream.read(6) == b""
            assert stream.read(6) == b""
            assert stream.seek(0) == -1
        assert src.received == 5 and len(calls) == 1


def test_tiny_header_budget_and_fallback_accounting(monkeypatch, dataset):
    calls = connection(monkeypatch, dataset)
    result = audit("test/data", headers="sparse")
    ranges = [(i, j) for _, path, i, j in calls if path.endswith(".mp4")]
    assert ranges and max(j - i + 1 for i, j in ranges) <= 1024
    total = result["source"]["received_bytes"]
    assert total == sum(f["bytes"] for f in result["source"]["files"].values())
    assert audit("test/data", max_bytes=total)["files"] == result["files"]
    with pytest.raises(ValueError, match="budget"):
        audit("test/data", max_bytes=total - 1)
    with pytest.raises(ValueError, match="budget"):
        audit("test/data", headers="pyav", max_bytes=total)


def test_reordered_video_cannot_overrun_the_http_budget(monkeypatch):
    calls = connection(monkeypatch, movie(241))
    with Source("test/data", PIN) as src:
        assert _header(src, "test.mp4", 30, "auto") == (241, "sparse")
        total = src.received
    assert 1 == sum(right - left + 1 > 1024 for _, _, left, right in calls)
    with Source("test/data", PIN, total - 1) as src:
        with pytest.raises(ValueError, match="budget"):
            _header(src, "test.mp4", 30, "auto")
        assert src.received == total - 1
