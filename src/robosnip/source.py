"""Seekable local and Hub inputs, with a hard limit on accepted response bytes."""

from __future__ import annotations

import io
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import requests

BLOCK = 256 * 1024
REVISION = re.compile(r"[a-fA-F0-9]{40}")
PART = re.compile(r"[a-zA-Z0-9_.-]{1,150}")
BOUNDARY = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def _parts(name: str) -> list[str]:
    parts = name.split("/")
    if any(not PART.fullmatch(p) or p in (".", "..") for p in parts):
        raise ValueError("invalid dataset path, expected plain names")
    return parts


class Source:
    """A local dataset root or a public Hugging Face dataset at one commit."""

    def __init__(self, where: str | Path, revision: str = "main", budget: int = 64 * 1024**2):
        self.root = None
        self.repo = None
        self.revision = None
        self.limit = budget
        self.received = 0
        self.requests = 0
        self.transfers: dict[str, dict[str, int]] = {}
        self.session = requests.Session()
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive byte count")
        if Path(where).is_dir():
            if revision != "main":
                raise ValueError("a local directory cannot be pinned by --revision")
            self.root = Path(where).resolve()
        else:
            if isinstance(where, Path) or len(_parts(str(where))) != 2:
                raise ValueError("give a local LeRobot root or public Hub owner/dataset")
            if not PART.fullmatch(revision) or revision in (".", ".."):
                raise ValueError("use a revision name or the full commit hash")
            self.repo = str(where)
            self.revision = revision

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.session.close()

    def open(self, name: str):
        parts = _parts(name)
        if self.root is not None:
            path = self.root.joinpath(*parts)
            # Require a self-contained local copy. Hub cache links can escape the root.
            if not path.resolve().is_relative_to(self.root):
                raise ValueError("dataset paths must stay inside the local directory")
            return path.open("rb")
        if name != "meta/info.json" and not REVISION.fullmatch(self.revision):
            raise ValueError("read meta/info.json first to pin the dataset")
        return RangeFile(self, name)

    @contextmanager
    def video(self, name: str, *, block_size: int = BLOCK):
        """Surface a single transport error outside FFmpeg's retry callbacks."""
        with self.open(name) as f:
            if not isinstance(f, RangeFile):
                yield f
                return
            f.block_size = block_size
            stream = _VideoReader(f)
            try:
                yield stream
            finally:
                if stream.error is not None:
                    raise stream.error from None

    def summary(self):
        return dict(
            dataset=self.repo or "local",
            revision=self.revision,
            received_bytes=self.received,
            requests=self.requests,
            files=self.transfers,
        )

    def fetch(self, name: str, start: int, stop: int) -> tuple[bytes, int]:
        """Return the requested half-open slice, potentially shortened at EOF."""
        if self.received >= self.limit:
            raise ValueError(
                "transfer budget exhausted, increase --max-mib or choose fewer cameras"
            )
        stop = min(stop, start + self.limit - self.received)
        url = f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{name}"
        for attempt in range(3):
            if stop - start > self.limit - self.received:
                raise ValueError("transfer budget exhausted after an interrupted request")
            self.requests += 1
            try:
                with self.session.get(
                    url,
                    headers={"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(10, 40),
                ) as r:
                    if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                        time.sleep(0.5 * (2**attempt))
                        continue
                    if r.status_code == 404:
                        raise FileNotFoundError(f"missing {name} at {self.repo}@{self.revision}")
                    if r.status_code in (401, 403):
                        raise ValueError(
                            "only public datasets are supported remotely, use a local copy"
                        )
                    if r.status_code not in (200, 206):
                        raise ValueError(f"Hub HTTP {r.status_code} for {name}")
                    commit = next(
                        (
                            x.headers["X-Repo-Commit"]
                            for x in [*r.history, r]
                            if "X-Repo-Commit" in x.headers
                        ),
                        None,
                    )
                    if REVISION.fullmatch(self.revision):
                        if commit and commit.lower() != self.revision.lower():
                            raise ValueError("Hub resolved a different dataset revision")
                    elif commit and REVISION.fullmatch(commit):
                        self.revision = commit
                    else:
                        raise ValueError(
                            "could not pin the dataset, pass --revision with its full SHA"
                        )
                    if r.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise ValueError("expected an uncompressed HTTP byte range")
                    bounds = BOUNDARY.fullmatch(r.headers.get("Content-Range", ""))
                    if r.status_code == 206 and bounds:
                        left, right, size = map(int, bounds.groups())
                        if left != start or right != min(size, stop) - 1 or right < left:
                            raise ValueError("unexpected Content-Range")
                    elif (
                        r.status_code == 200
                        and start == 0
                        and 0 < int(r.headers.get("Content-Length", 0)) <= stop
                    ):
                        size = int(r.headers["Content-Length"])
                    else:
                        raise ValueError("server did not honor a bounded range request")
                    want = min(stop, size) - start
                    body = bytearray()
                    for block in r.iter_content(chunk_size=65536):
                        if len(body) + len(block) > want:
                            raise ValueError("response exceeded its declared range")
                        self.received += len(block)
                        body.extend(block)
                    if len(body) != want:
                        raise ValueError(f"short range read for {name}")
                    entry = self.transfers.setdefault(name, dict(bytes=0, size=size))
                    if entry["size"] != size:
                        raise ValueError("remote file changed during replay")
                    entry["bytes"] += len(body)
                    return bytes(body), size
            except requests.RequestException:
                if attempt == 2:
                    raise OSError(f"could not read {name} after three network attempts") from None
                time.sleep(0.5 * (2**attempt))
        raise OSError("range request failed")


class RangeFile(io.RawIOBase):
    """Small seekable block cache shared by the Parquet and MP4 readers."""

    def __init__(self, source: Source, name: str):
        super().__init__()
        self.source = source
        self.name = name
        self.pos = 0
        self.block_size = BLOCK
        self.blocks: dict[int, bytes] = {}
        self._size = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    @property
    def size(self) -> int:
        if self._size is None:
            self._block(0)
        return self._size

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_CUR:
            offset += self.pos
        elif whence == os.SEEK_END:
            offset += self.size
        elif whence != os.SEEK_SET:
            raise ValueError("unsupported seek mode")
        if offset < 0:
            raise ValueError("cannot seek before start")
        self.pos = offset
        return offset

    def _block(self, index: int) -> bytes:
        if index not in self.blocks:
            start = index * self.block_size
            data, self._size = self.source.fetch(self.name, start, start + self.block_size)
            self.blocks[index] = data
        return self.blocks[index]

    def read(self, size=-1):
        if self.closed:
            raise ValueError("read from closed source")
        end = self.size if size is None or size < 0 else min(self.pos + size, self.size)
        result = bytearray()
        while self.pos < end:
            index, offset = divmod(self.pos, self.block_size)
            page = self._block(index)
            part = page[offset : offset + end - self.pos]
            if not part:
                raise ValueError(
                    "transfer budget exhausted, increase --max-mib or choose fewer cameras"
                )
            result.extend(part)
            self.pos += len(part)
        return bytes(result)

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


class _VideoReader:
    """FFmpeg may call read several more times after a transport failure.

    Stop retrying on the first error. Source.video always re-raises it, even
    when FFmpeg would accept a partial stream.
    """

    def __init__(self, handle: RangeFile):
        self.handle = handle
        self.error = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def read(self, size=-1):
        if self.error is None:
            try:
                return self.handle.read(size)
            except (OSError, ValueError) as exc:
                self.error = exc
        return b""

    def tell(self):
        return self.handle.tell()

    def seek(self, offset, whence=0):
        if self.error is None:
            try:
                return self.handle.seek(offset, whence)
            except (OSError, ValueError) as exc:
                self.error = exc
        return -1
