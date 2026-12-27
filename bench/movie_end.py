"""Simple duration-based control for the 13 public datasets with known overruns."""

import argparse
import csv
import json
import struct
import sys
from pathlib import Path

import pyarrow.parquet as pq
from boundaries import pins

from robosnip.reader import META
from robosnip.source import Source


def duration(source, video):
    """Read the movie header, without looking at the individual tracks."""
    with source.open(video) as f:
        f.block_size = 1024
        end = f.seek(0, 2)
        f.seek(0)
        while f.tell() < end:
            offset = f.tell()
            size, kind = struct.unpack(">I4s", f.read(8))
            if size == 1:
                (size,) = struct.unpack(">Q", f.read(8))
            if size < f.tell() - offset or offset + size > end:
                raise ValueError("Unsupported top-level box")
            if kind == b"moov":
                header = f.read(40)
                if header[4:8] != b"mvhd" or header[8] not in {0, 1}:
                    raise ValueError("Expected mvhd first inside moov")
                if header[8]:
                    scale, ticks = struct.unpack_from(">IQ", header, 28)
                else:
                    scale, ticks = struct.unpack_from(">II", header, 20)
                return ticks / scale
            f.seek(offset + size)
    raise ValueError("No movie header")


def inspect_movie(pin):
    """Replicate only the simple end-time rule using the same HTTP transport."""
    with Source(pin["repo"], pin["revision"]) as source:
        with source.open("meta/info.json") as f:
            meta = json.load(f)
        cameras = [k for k, spec in meta["features"].items() if spec["dtype"] == "video"]
        group = meta["chunks_size"]
        fps = meta["fps"]
        keys = ["episode_index", "length"] + [
            f"videos/{cam}/{field}"
            for cam in cameras
            for field in ("chunk_index", "file_index", "to_timestamp")
        ]
        durations, issues, seen = {}, [], set()
        for i in range(meta["total_episodes"]):
            path = META.format(chunk_index=i // group, file_index=i % group)
            with source.open(path) as f:
                rows = (
                    pq.ParquetFile(f, pre_buffer=False)
                    .read(columns=keys, use_threads=False)
                    .to_pylist()
                )
            for row in rows:
                ep = row["episode_index"]
                if ep in seen:
                    raise ValueError("Unexpected duplicate")
                seen.add(ep)
                for key in cameras:
                    prefix = f"videos/{key}/"
                    video = meta["video_path"].format(
                        video_key=key,
                        chunk_index=row[prefix + "chunk_index"],
                        file_index=row[prefix + "file_index"],
                    )
                    if video not in durations:
                        durations[video] = duration(source, video)
                    if round(row[prefix + "to_timestamp"] * fps) > round(durations[video] * fps):
                        # Predict the next file without checking whether that
                        # prefix exists, is unclaimed, or has the right pixels.
                        chunk, number = divmod(row[prefix + "file_index"] + 1, group)
                        prediction = meta["video_path"].format(
                            video_key=key,
                            chunk_index=row[prefix + "chunk_index"] + chunk,
                            file_index=number,
                        )
                        issues.append([ep, key, prediction, row["length"]])
            if len(seen) == meta["total_episodes"]:
                break
        if seen != set(range(meta["total_episodes"])):
            raise ValueError("Incomplete episode table")
        return {
            "dataset": pin["repo"],
            "revision": pin["revision"],
            "assignments": len(seen) * len(cameras),
            "mp4s": len(durations),
            "findings": sorted(issues),
            "bytes": source.received,
            "requests": source.requests,
        }


COLUMNS = [
    "dataset",
    "assignments",
    "mp4s",
    "movie_end",
    "verified",
    "in_both",
    "movie_bytes",
    "movie_requests",
    "same_next_prefix",
]


def row(pin, obs, review):
    if (review["source"]["dataset"], review["source"]["revision"]) != (
        pin["repo"],
        pin["revision"],
    ):
        raise ValueError("Unexpected review source")
    confirmed = {(x["episode"], x["camera"]) for x in review["verified_changes"]}
    predicted = {(x[0], x[1]) for x in obs["findings"]}
    verified_prefixes = {
        (x["episode"], x["camera"], x["candidate"]["path"], x["comparison"]["compared"])
        for x in review["verified_changes"]
    }
    return [
        obs["dataset"],
        obs["assignments"],
        obs["mp4s"],
        len(predicted),
        len(confirmed),
        len(confirmed & predicted),
        obs["bytes"],
        obs["requests"],
        len(verified_prefixes.intersection(tuple(x) for x in obs["findings"])),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="review JSON from recovery.py --all-known")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    for pin in pins():
        if pin["suite"] == "known":
            path = args.reports / (pin["repo"].split("/")[1] + ".json")
            report = json.loads(path.read_text(encoding="utf-8"))
            writer.writerow(row(pin, inspect_movie(pin), report))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
