"""Emit reviewable copies of changed episode tables. The input stays intact."""

from __future__ import annotations

import hashlib
import io
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .reader import META, VIDEO


def _revision_hash(payload):
    return hashlib.sha256(payload).hexdigest()


def _patched(raw, updates, fps):
    table = pq.read_table(io.BytesIO(raw))
    positions = {x: i for i, x in enumerate(table["episode_index"].to_pylist())}
    changes = defaultdict(dict)
    for rec in updates:
        row = positions[rec["episode"]]
        key = rec["camera"]
        prefix = f"videos/{key}/"
        old = VIDEO.format(
            video_key=key,
            chunk_index=table[prefix + "chunk_index"][row].as_py(),
            file_index=table[prefix + "file_index"][row].as_py(),
        )
        candidate = rec["candidate"]
        count = table["length"][row].as_py()
        if (
            old != rec["path"]
            or count != rec["comparison"]["equal_rgb"]
            or count != candidate["unassigned_prefix"]
            or rec["reasons"] != ["past_end"]
        ):
            raise ValueError(f"episode evidence no longer matches {old}")
        target = candidate["path"]
        match = re.fullmatch(
            r"videos/" + re.escape(key) + r"/chunk-([0-9]+)/file-([0-9]+)\.mp4", target
        )
        if not match:
            raise ValueError("invalid candidate path")
        chunk, file = map(int, match.groups())
        for name, value in dict(
            chunk_index=chunk, file_index=file, from_timestamp=0.0, to_timestamp=count / fps
        ).items():
            changes[prefix + name][row] = value
    for key, replacements in changes.items():
        col = table.schema.get_field_index(key)
        field = table.schema.field(col)
        seq = table.column(col).to_pylist()
        for row, new in replacements.items():
            seq[row] = new
        table = table.set_column(col, field, pa.array(seq, type=field.type))
    out = io.BytesIO()
    pq.write_table(table, out)
    result = out.getvalue()
    roundtrip = pq.read_table(io.BytesIO(result))
    if not roundtrip.equals(table, check_metadata=True):
        raise ValueError("metadata round-trip check failed")
    return result


def _patches(source, meta, updates):
    """Derive each replacement from pinned bytes and newly compared frames."""
    todo = defaultdict(list)
    for entry in updates:
        todo[entry["episode"]].append(entry)
    group = meta.get("chunks_size", 1000)
    for i in range(meta["total_episodes"]):
        name = META.format(chunk_index=i // group, file_index=i % group)
        with source.open(name) as f:
            ids = pq.ParquetFile(f).read(columns=["episode_index"]).column(0).to_pylist()
            relevant = [change for episode in ids for change in todo.pop(episode, [])]
            if not relevant:
                continue
            f.seek(0)
            original = f.read()
        result = _patched(original, relevant, meta["fps"])
        yield (
            dict(
                path=name,
                original_sha256=_revision_hash(original),
                updated_sha256=_revision_hash(result),
            ),
            result,
        )
        if not todo:
            break
    if todo:
        raise ValueError("missing episode metadata while exporting")


def _local_info(root: Path) -> str:
    """Bind the proposal to the input info file without disclosing the local path."""
    info = (root / "meta/info.json").resolve()
    if not info.is_relative_to(root.resolve()):
        raise ValueError("metadata must stay inside the local dataset")
    return _revision_hash(info.read_bytes())


def _write_overlay(source, reference, meta, findings, output, *, local_v2=None):
    """Read only files from the current audit, never a user-edited manifest."""
    updates = [e for e in findings if e.get("comparison", {}).get("identical")]
    if not updates:
        raise ValueError("no fully matched candidate to export")
    root = Path(output)
    if root.exists():
        raise FileExistsError(f"{root} already exists, choose a new overlay directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        schema="robosnip-overlay/1",
        dataset=source.repo,
        revision=source.revision,
        compared_revision=reference["revision"],
        pyarrow=pa.__version__,
        files=[],
        changes=updates,
        unresolved=[x for x in findings if x not in updates],
    )
    if local_v2 is not None:
        manifest.update(
            schema="robosnip-local-overlay/1",
            dataset="local",
            info_sha256=_local_info(source.root),
            compared_info_sha256=_local_info(Path(local_v2)),
        )
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        stage = Path(scratch) / "metadata"
        for entry, result in _patches(source, meta, updates):
            output_file = stage / entry["path"]
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_bytes(result)
            manifest["files"].append(entry)
        (stage / "changes.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(root)
    return manifest["files"]
