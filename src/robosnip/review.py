"""Independently reproduce an overlay from pinned inputs, without installing it."""

from __future__ import annotations

import json
from pathlib import Path

from .audit import _scan
from .overlay import _local_info, _patches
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
    dataset: str | Path,
    overlay: str | Path,
    *,
    max_bytes: int = 64 * 1024**2,
    headers: str = "auto",
    local_v2: str | Path | None = None,
    check_layout: bool = False,
    clock_ms: float | None = None,
) -> Document:
    """Repeat every claimed RGB match, regenerate the Parquets and check all cameras.

    With local_v2, both input paths are provided by the caller. Recompare
    RGB content and metadata fingerprints without contacting the Hub.
    Otherwise the caller names the public Hub dataset explicitly. The manifest selects two
    immutable revisions and which changes to reproduce. Source paths, video times,
    frame counts and replacement bytes are derived afresh from those revisions.
    """
    root = Path(overlay)
    inventory = _inventory(root)
    doc = json.loads((root / "changes.json").read_text(encoding="utf-8"))
    if local_v2 is not None:
        dataset = Path(dataset)
        if (
            doc.get("schema") != "robosnip-local-overlay/1"
            or doc.get("dataset") != "local"
            or doc.get("revision") is not None
            or doc.get("compared_revision") is not None
            or not doc.get("changes")
            or not dataset.is_dir()
            or not Path(local_v2).is_dir()
            or dataset.resolve() == Path(local_v2).resolve()
            or doc.get("info_sha256") != _local_info(dataset)
            or doc.get("compared_info_sha256") != _local_info(Path(local_v2))
        ):
            raise ValueError("expected a matching local overlay and two explicit input roots")
        revision = "main"
    else:
        if (
            doc.get("schema") != "robosnip-overlay/1"
            or dataset != doc.get("dataset")
            or not REVISION.fullmatch(doc["revision"])
            or not REVISION.fullmatch(doc["compared_revision"])
            or not doc.get("changes")
        ):
            raise ValueError(
                "expected a nonempty overlay for this dataset with two pinned revisions. For local overlays pass --local-v2"
            )
        revision = doc["revision"]
    if headers not in ("auto", "sparse", "pyav"):
        raise ValueError("headers must be auto, sparse or pyav")
    wanted = {_key(entry) for entry in doc["changes"]}
    with Source(dataset, revision, max_bytes) as src:
        if local_v2 is None and not src.repo:
            raise ValueError("review requires an explicit public Hub dataset ID")
        meta, fps, cameras = _metadata(src, None)
        checks = dict(check_layout=check_layout, clock_ms=clock_ms)
        before, counted = _scan(src, meta, fps, cameras, headers, **checks)
        updates = [r for r in before if _key(r) in wanted and "candidate" in r]
        if len(updates) != len(doc["changes"]):
            raise ValueError("overlay changes do not match unique source candidates")
        ref = compare(src, doc["compared_revision"], updates, None, meta, local_v2=local_v2)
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

        after, _ = _scan(
            src, meta, fps, cameras, headers, overrides=tables, counted=counted, **checks
        )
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
            **{k: v for k, v in checks.items() if v is not False and v is not None},
            findings=after,
            excluded_episodes=sorted({r["episode"] for r in after}),
        )
