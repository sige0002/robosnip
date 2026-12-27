"""Reproduce the comparison tables from pinned public files. See METHODS.md."""

from __future__ import annotations

import argparse
import csv
import json
import re
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from types import ModuleType

import h5py

HERE = Path(__file__).resolve().parent
UPSTREAM = {
    "planner": "c052699e2a4f9070f9a6c259607d5a35e4aad73047a0a41ed18769034a14e3a7",
    "reader": "b62bd9c6bb7771d4a33f9698567d0a9d138ee30c51fd3ce91ac3697c279b27dd",
}
CHECK_FRAMES = {
    "PennPAL-success-13-0-25455306.svo",
    "RAIL-success-68-1-20521388.svo",
    "RPL-failure-17-0-17225336.svo",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verified(path, pin, fetch=False):
    if not path.exists() and fetch:
        import requests

        url = pin["source"]
        require(
            url.startswith("https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/")
            and "?generation=" in url,
            "unexpected source",
        )
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(url, timeout=90, allow_redirects=False)
            response.raise_for_status()
            body = response.content
        require(sha256(body).hexdigest() == pin["sha256"], f"download mismatch for {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(body)
    require(sha256(path.read_bytes()).hexdigest() == pin["sha256"], f"input mismatch for {path}")
    return path


def load_upstream(path, expected):
    # Run only the bytes checked here, without consulting a sibling bytecode cache.
    body = path.read_bytes()
    require(sha256(body).hexdigest() == expected, f"unexpected upstream source at {path}")
    module = ModuleType("reference_adapter")
    module.__file__ = str(path)
    exec(compile(body, str(path), "exec"), module.__dict__)
    return module


def timeline(data, serial):
    """Start from the final count and offsets. Walk record lengths if there is no index."""
    require(struct.unpack_from("<iIII", data) == (-11, 1280, 720, int(serial)), "header")
    (count,) = struct.unpack_from("<I", data, len(data) - 4)
    start = len(data) - 16 * count - 4
    indexed = count > 0 and start > 276 and struct.unpack_from("<Q", data, start)[0] == 276
    if indexed:
        records = list(struct.iter_unpack("<QI4x", data[start:-4]))
        offsets = [p for p, _ in records] + [start]
    else:
        offsets = [276]
        while offsets[-1] < len(data):
            p = offsets[-1]
            require(p + 284 <= len(data), "short header")
            (length,) = struct.unpack_from("<I", data, p + 16)
            offsets.append(p + length + 284)
        require(offsets[-1] == len(data), "partial record")
    require(len(offsets) >= 2, "no video records")
    stamps = []
    idr = 0
    for i, (p, stop) in enumerate(pairwise(offsets)):
        require(276 <= p < stop <= len(data), "offset")
        index, ns, flag, length = struct.unpack_from("<IQII", data, p)
        require(index == i and stop - p == length + 284 and length >= 6, "record extent")
        require(not indexed or records[i][1] == flag, "flag")
        require(flag in (0, 3), "keyframe type")
        (us,) = struct.unpack_from("<Q", data, stop - 264)
        require(ns // 1000 == us, "clock mismatch")
        require(not stamps or ns > stamps[-1], "non-increasing SVO time")
        require(data[p + 20 : p + 24] == b"\x00\x00\x00\x01", "start code")
        nal = (data[p + 24] >> 1) & 63
        require(nal in ((19, 32) if flag else (1,)), "NAL type")
        require(i or nal == 32, "initial parameters")
        idr += int(nal == 19)
        stamps.append(ns)
    return stamps, ("indexed" if indexed else "no_footer"), idr, offsets


def compact(data):
    p, times, packets = 276, [], []
    while len(data) - p not in (0, 16 * len(times) + 4):
        i, stamp, _, n = struct.unpack_from("<IQII", data, p)
        if i != len(times) or p + 284 + n > len(data):
            raise ValueError(i)
        times.append(stamp)
        packets.append(data[p + 20 : p + 20 + n])
        p += 284 + n
    return times, packets


def compare_compact(path, negative):
    """Separate extraction alone from MP4 conversion and timestamp matching."""
    from robosnip.svo import scan

    data = path.read_bytes()
    short_error = scan_error = ""
    try:
        times, packets = compact(data)
    except (ValueError, struct.error) as exc:
        short_error = str(exc)
    try:
        checked = scan(path)
    except ValueError as exc:
        scan_error = str(exc)
    n = exact_times = exact_packets = 0
    if negative:
        require(bool(short_error and scan_error), f"accepted truncated stream {path}")
    else:
        require(not (short_error or scan_error), f"unexpected rejection of {path}")
        stamps, _, _, offsets = timeline(data, path.stem.rsplit("-", 1)[1])
        n = len(stamps)
        for short, frame, stamp, packet, (p, stop) in zip(
            times, checked.frames, stamps, packets, pairwise(offsets), strict=True
        ):
            exact_times += int(short == frame.stamp_ns == stamp)
            exact_packets += int(
                packet == data[p + 20 : stop - 264]
                and frame.offset == p
                and frame.size == len(packet)
            )
        require(exact_times == exact_packets == n, f"extraction mismatch in {path}")
    return {
        "file": path.name,
        "frames": n,
        "exact_ns": exact_times,
        "exact_payloads": exact_packets,
        "short_rejected_at": short_error,
        "scan_error": scan_error,
    }


def unique_pairs(h5, ms):
    """Map only unique integer milliseconds on both sides."""
    hcounts, vcounts = Counter(h5), Counter(ms)
    by_time = {t: j for j, t in enumerate(ms)}
    return {i: by_time[t] for i, t in enumerate(h5) if hcounts[t] == vcounts[t] == 1}


def stream_row(path, group, stamps, layout, idr, h, active):
    ms = [stamp // 1_000_000 for stamp in stamps]
    matches = unique_pairs(h, ms)
    hcounts, vcounts = Counter(h), Counter(ms)
    shifted = {i: j for i, j in matches.items() if i != j}
    unresolved = [i for i in range(len(h)) if i not in matches]
    mismatches = [i for i, (x, y) in enumerate(zip(h, ms, strict=False)) if x != y]
    pkt = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-f",
            "hevc",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=60,
    )
    packets = pkt.stdout.splitlines()
    return {
        "group": group,
        "file": path.name,
        "bytes": path.stat().st_size,
        "h5_rows": len(h),
        "active_rows": sum(active),
        "status": layout,
        "malformed": 0,
        "frames": len(stamps),
        "same_index": min(len(h), len(ms)) - len(mismatches),
        "same_index_unique": len(matches) - len(shifted),
        "wrong_index": len(mismatches),
        "wrong_index_active": sum(active[i] for i in mismatches),
        "unique": len(matches),
        "shifted": len(shifted),
        "shifted_active": sum(active[i] for i in shifted),
        "row_after_frame": sum(i > j for i, j in shifted.items()),
        "unresolved": len(unresolved),
        "unresolved_active": sum(active[i] for i in unresolved),
        "missing_rows": sum(vcounts[t] == 0 for t in h),
        "ambiguous_rows": sum(vcounts[h[i]] > 0 for i in unresolved),
        "unmatched_frames": sum(hcounts[t] == 0 for t in ms),
        "ambiguous_frames": sum(hcounts[t] > 0 and not (hcounts[t] == vcounts[t] == 1) for t in ms),
        "duplicate_h5_rows": sum(hcounts[t] > 1 for t in h),
        "duplicate_svo_ms": sum(vcounts[t] > 1 for t in ms),
        "bare_idr": idr,
        "span_ns": stamps[-1] - stamps[0],
        "max_gap_ns": max((b - a for a, b in pairwise(stamps)), default=0),
        "first_wrong": mismatches[0] if mismatches else "",
        "ffprobe_exit": pkt.returncode,
        "ffprobe_packets": len(packets),
        "ffprobe_pts": sum(t != "N/A" for t in packets),
        "ffprobe_errors": len(pkt.stderr.splitlines()),
    }


def ffmpeg(path, *, hashes=False):
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-f",
        "hevc",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
    ]
    if hashes:
        command += [
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "rawvideo",
            "-threads",
            "1",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "-",
        ]
    else:
        command += ["-c:v", "wrapped_avframe", "-f", "null", "-", "-progress", "pipe:1"]
    start = time.perf_counter()
    run = subprocess.run(command, check=False, text=True, capture_output=True, timeout=300)
    elapsed = time.perf_counter() - start
    errors = len(run.stderr.splitlines())
    if hashes:
        run.check_returncode()
        return [
            s.rsplit(",", 1)[1].strip()
            for s in run.stdout.splitlines()
            if s and not s.startswith("#")
        ], errors
    fields = dict(re.findall(r"^(\w+)=([^\n]*)", run.stdout, re.MULTILINE))
    return {
        "file": path.name,
        "ffmpeg_exit": run.returncode,
        "ffmpeg_frames": fields.get("frame"),
        "ffmpeg_span_us": fields.get("out_time_us"),
        "ffmpeg_duplicates": fields.get("dup_frames"),
        "ffmpeg_drops": fields.get("drop_frames"),
        "error_lines": errors,
        "elapsed_seconds": round(elapsed, 6),
    }


def verify_loss(path, data, offsets):
    with tempfile.TemporaryDirectory() as folder:
        elementary = Path(folder) / "extracted.hevc"
        with elementary.open("wb") as out:
            for p, stop in pairwise(offsets):
                out.write(data[p + 20 : stop - 264])
        direct, first_errors = ffmpeg(path, hashes=True)
        clean, second_errors = ffmpeg(elementary, hashes=True)
    require(len(clean) == len(offsets) - 1, "incomplete extracted decode")
    direct_set = set(direct)
    missing = [i for i, h in enumerate(clean) if h not in direct_set]
    order_matches = [h for i, h in enumerate(clean) if i not in missing] == direct
    return {
        "file": path.name,
        "direct": len(direct),
        "extracted": len(clean),
        "direct_errors": first_errors,
        "extracted_errors": second_errors,
        "matched": sum((Counter(direct) & Counter(clean)).values()),
        "missing_indices": " ".join(map(str, missing)),
        "order_matches": order_matches,
    }


def compare_adapter(args, upstream, path, trajectory, serial, ns, times, refs):
    from adapters import planner, reader

    from robosnip.svo import export_svo

    ms = [t // 1_000_000 for t in ns]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        output = root / "export"
        export_svo(path, output, trajectory=trajectory)
        movie = output / "raw" / f"{serial}.mp4"
        sidecar = movie.with_name(f"{serial}_timestamps.json")
        check = json.loads(sidecar.read_bytes())
        require(check == ms and all(type(t) is int for t in check), "exported clock mismatch")
        correspondence = unique_pairs(times, ms)
        with (output / "alignment.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        require(
            len(rows) == len(times)
            and all(
                int(r["frame_index"]) == i
                and r["stream"] == serial
                and r["sample_id"] == str(correspondence.get(i, ""))
                for i, r in enumerate(rows)
            ),
            f"alignment mismatch for {path.name}",
        )
        if args.table == "sidecars":
            original = verified(
                args.cache / "references" / (path.stem + "_timestamps.json"),
                refs["sidecars"][path.name],
                args.fetch,
            )
            reference = json.loads(original.read_bytes())
            require(
                reference == ms and all(type(t) is int for t in reference),
                f"reference mismatch {path}",
            )
            return {
                "file": path.name,
                "native_ms": len(reference),
                "matching_ms": len(ms),
                "unique_rows": len(correspondence),
            }
        if args.table == "planner":
            return planner(upstream, path.name, trajectory, movie, times, ms)
        original = None
        if path.name in refs["published"]:
            original = verified(
                args.cache / "references" / (path.stem + ".mp4"),
                refs["published"][path.name],
                args.fetch,
            )
            if path.name in refs["sidecars"]:
                verified(
                    args.cache / "references" / (path.stem + "_timestamps.json"),
                    refs["sidecars"][path.name],
                    args.fetch,
                )
            else:
                require(
                    not original.with_name(original.stem + "_timestamps.json").exists(),
                    f"unexpected local sidecar for {original}",
                )
        return reader(upstream, path.name, original, movie, times, correspondence)


def compare(args):
    upstream = load_upstream(args.upstream, UPSTREAM[args.table]) if args.upstream else None
    pins = {p["file"]: p for p in json.loads((HERE / "pins.json").read_bytes())}
    refs = json.loads((HERE / "references.json").read_bytes())
    names = list(pins)
    if args.table == "compact":
        names.extend(refs["truncated"])
    if args.table == "hashes":
        names = sorted(CHECK_FRAMES)
    if args.table in ("reader", "sidecars"):
        names = (
            list(refs["sidecars"])
            if args.table == "sidecars"
            else sorted(
                {name for name, p in pins.items() if p["group"] == "pilot"}
                | refs["published"].keys()
            )
        )
    h5s = {
        g: {p["file"]: p for p in json.loads((HERE.parent / "timing" / (g + ".json")).read_bytes())}
        for g in ("holdout", "droid")
    }
    for name in names:
        extra = name not in pins
        extra_group = "truncated" if args.table == "compact" else "additional"
        pin = refs[extra_group][name] if extra else pins[name]
        location = args.cache / ("references" if extra else "svo") / name
        path = verified(location, pin, extra and args.fetch)
        if args.table == "compact":
            yield compare_compact(path, extra)
            continue
        if args.table == "ffmpeg":
            yield ffmpeg(path)
            continue
        camera = path.stem.rsplit("-", 1)[1]
        cohort, log = pin["cohort"], pin["trajectory"]
        h5pin = h5s[cohort][log]
        h5file = args.cache / cohort / log
        if extra and not h5file.exists():
            h5file = args.cache / "references" / log
        trajectory = verified(h5file, h5pin, extra and args.fetch)
        with h5py.File(trajectory, "r") as h5:
            t = h5["observation/timestamp"]
            times = [int(v) for v in t["cameras/" + camera + "_frame_received"][:]]
            active = [not bool(v) for v in t["skip_action"][:]]
        require(len(active) == len(times), "invalid H5 lengths")
        data = path.read_bytes()
        try:
            stamps, layout, idr, offsets = timeline(data, camera)
        except (ValueError, struct.error) as exc:
            if args.table != "streams":
                raise
            yield {
                "file": name,
                "group": pin["group"],
                "status": str(exc),
                "malformed": 1,
                "h5_rows": len(times),
                "active_rows": sum(active),
                "unresolved": len(times),
                "unresolved_active": sum(active),
            }
            continue
        if args.table == "streams":
            yield stream_row(path, pin["group"], stamps, layout, idr, times, active)
        elif args.table == "hashes":
            yield verify_loss(path, data, offsets)
        else:
            yield compare_adapter(args, upstream, path, trajectory, camera, stamps, times, refs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "table", choices=("streams", "ffmpeg", "hashes", "compact", "planner", "sidecars", "reader")
    )
    parser.add_argument(
        "--fetch", action="store_true", help="download missing additional reference files"
    )
    parser.add_argument(
        "--upstream", type=Path, help="execute the specified local, hash-checked upstream adapter"
    )
    args = parser.parse_args()
    if (args.table in UPSTREAM) != (args.upstream is not None):
        parser.error("--upstream is required only for planner and reader")
    if args.fetch and args.table not in ("reader", "sidecars", "compact"):
        parser.error("--fetch is used only by reader, sidecars and compact")
    rows = list(compare(args))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(max(rows, key=len)), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
