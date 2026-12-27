"""Independently reproduce an overlay from pinned inputs, without installing it."""

from __future__ import annotations

import json
from pathlib import Path

from .audit import _scan
from .overlay import _patches
from .reader import Document, _index, _metadata
from .source import REVISION, Source
from .witness import compare


def _key(change):
    return _index(change["episode"], "episode"), change["camera"]


def _inventory(root):
    """Inspect local files without following links or trusting manifest paths."""
    if not root.is_dir() or root.is_symlink():
        raise ValueError("expected a regular overlay directory")
    paths = set()
    for item in root.rglob("*"):
        if item.is_symlink() or not (item.is_dir() or item.is_file()):
            raise ValueError("overlay must contain only regular files and directories")
        if item.is_file():
            paths.add(item.relative_to(root).as_posix())
    return paths


def review(
    dataset: str,
    overlay: str | Path,
    *,
    max_bytes: int = 64 * 1024**2,
    headers: str = "auto",
) -> Document:
    """Repeat every claimed RGB match, regenerate the Parquets and check all cameras.

    The caller names the public Hub dataset explicitly. The manifest selects two
    immutable revisions and which changes to reproduce. Source paths, video times,
    frame counts and replacement bytes are derived afresh from those revisions.
    """
    root = Path(overlay)
    inventory = _inventory(root)
    doc = json.loads((root / "changes.json").read_text(encoding="utf-8"))
    if (
        doc.get("schema") != "robosnip-overlay/1"
        or dataset != doc.get("dataset")
        or not REVISION.fullmatch(doc["revision"])
        or not REVISION.fullmatch(doc["compared_revision"])
        or not doc.get("changes")
    ):
        raise ValueError("expected a nonempty overlay for this dataset with two pinned revisions")
    if headers not in ("auto", "sparse", "pyav"):
        raise ValueError("headers must be auto, sparse or pyav")
    wanted = {_key(entry) for entry in doc["changes"]}
    with Source(dataset, doc["revision"], max_bytes) as src:
        if not src.repo:
            raise ValueError("review requires an explicit public Hub dataset ID")
        meta, fps, cameras = _metadata(src, None)
        before, counted = _scan(src, meta, fps, cameras, headers)
        updates = [r for r in before if _key(r) in wanted and "candidate" in r]
        if len(updates) != len(doc["changes"]):
            raise ValueError("overlay changes do not match unique source candidates")
        ref = compare(src, doc["compared_revision"], updates, None, meta)
        if any(not r["comparison"]["identical"] for r in updates):
            raise ValueError("reference and candidate pixels differ")
        if sorted(updates, key=_key) != sorted(doc["changes"], key=_key):
            raise ValueError("claimed comparison or assignment differs from observed evidence")

        tables = {}
        verified = []
        for entry, data in _patches(src, meta, updates):
            path = entry["path"]
            if (
                path not in inventory
                or (root / path).stat().st_size != len(data)
                or (root / path).read_bytes() != data
            ):
                raise ValueError(
                    f"{path} differs from the regenerated table. Check the file and PyArrow version"
                )
            verified.append(entry)
            tables[path] = data
        if verified != doc["files"] or inventory != {"changes.json", *tables}:
            raise ValueError("overlay inventory or checksums differ from the regenerated tables")

        after, _ = _scan(src, meta, fps, cameras, headers, overrides=tables, counted=counted)
        if any(_key(r) in wanted for r in after):
            raise ValueError("a changed assignment still fails the header checks")
        return dict(
            schema="robosnip-review/1",
            source=src.summary(),
            reference=ref,
            cameras=cameras,
            total_episodes=meta["total_episodes"],
            checked_files=verified,
            compared_frames=sum(r["comparison"]["compared"] for r in updates),
            verified_changes=updates,
            original_findings=len(before),
            findings=after,
            excluded_episodes=sorted({r["episode"] for r in after}),
        )
