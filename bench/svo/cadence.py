"""Compare three clocks for offline clip sampling on the held-out camera set."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import av
import h5py
from heldout import object_name
from independent import timeline
from reproduce import ROOT, cache

from robosnip.svo import export_svo, sample_frames, scan

SECOND = 1_000_000_000
TARGETS = [i * SECOND // 4 for i in range(8)]


def times(path):
    with av.open(str(path)) as f:
        st = f.streams.video[0]
        stamps = sorted(round(p.pts * p.time_base * SECOND) for p in f.demux(st) if p.size)
        assert st.frames == len(stamps) == len(set(stamps))
        return stamps, str(st.average_rate), st.codec_context.width


def select(clock, start):
    result = []
    for dt in TARGETS:
        target = clock[start] + dt
        k = bisect_left(clock, target, start)
        if k == len(clock):
            return []
        if k > start and target - clock[k - 1] <= clock[k] - target:
            k -= 1
        result.append(k)
    return result


def measure(job):
    root, raw, pub = job

    def path(pin):
        return root / pin["file"]

    assert object_name(pub) == object_name(raw["svo"])[:-4].replace("/SVO/", "/MP4/") + ".mp4"
    src = path(raw["svo"])
    serial = Path(object_name(raw["svo"])).stem
    dist, rate, width = times(path(pub))
    ns, _, _, _ = timeline(src.read_bytes(), serial)
    recording = scan(src)
    with h5py.File(path(raw["trajectory"]), "r") as f:
        stamp = f["observation/timestamp/cameras/" + serial + "_frame_received"][: len(ns)].tolist()
        skip = f["observation/timestamp/skip_action"][: len(ns)].tolist()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / "export"
        export_svo(src, dest)
        remux, _, _ = times(dest / "raw" / (serial + ".mp4"))
    assert remux == [(t // 1000 - ns[0] // 1000) * 1000 for t in ns]
    assert len(stamp) == len(ns)
    spans = ns[-1] - ns[0]
    result = dict(
        id=raw["id"],
        source_frames=len(ns),
        public_frames=len(dist),
        public_rate=rate,
        width=width,
        source_span_ns=spans,
        public_span_ns=dist[-1] - dist[0],
        remux_span_ns=remux[-1] - remux[0],
        h5_prefix_exact=int(stamp == [t // 1_000_000 for t in ns]),
    )
    clocks = {
        "public": dist,
        "nominal15": [round(i * SECOND / 15) for i in range(len(ns))],
        "endpoint_fit": [round(i * spans / (len(ns) - 1)) for i in range(len(ns))],
        "h5": [t * 1_000_000 for t in stamp],
        "remux": remux,
    }
    spans_by_clock = {k: [] for k in clocks}
    for name in clocks:
        result[name + "_pass"] = 0
        for tol in (40, 60, 100):
            result[f"{name}_within_{tol}"] = 0
    starts = 0
    result.update(raw_pass=0, raw_pass_active=0)
    # Interpret index i in the distributed video as source frame i only
    # for this timing control. This is an explicit, unverified assumption.
    if len(dist) == len(ns):
        for start in range(len(ns)):
            samples = {k: select(clock, start) for k, clock in clocks.items()}
            if not all(samples.values()):
                continue
            starts += 1
            oracle = select(ns, start)
            valid = len(set(oracle)) == 8 and all(
                abs(ns[j] - ns[start] - dt) <= 50_000_000
                for j, dt in zip(oracle, TARGETS, strict=True)
            )
            try:
                frames = sample_frames(
                    recording, start, step_ns=250_000_000, count=8, tolerance_ns=50_000_000
                )
            except ValueError:
                assert not valid
            else:
                assert valid and [f.index for f in frames] == oracle
                result["raw_pass"] += 1
                assert result["h5_prefix_exact"] and len(set(stamp)) == len(stamp)
                if not any(skip[i] for i in oracle):
                    result["raw_pass_active"] += 1
            for name, indices in samples.items():
                errors = [
                    abs(ns[i] - ns[start] - dt) for i, dt in zip(indices, TARGETS, strict=True)
                ]
                spans_by_clock[name].append(ns[indices[-1]] - ns[start])
                if len(set(indices)) == len(indices):
                    result[name + "_pass"] += int(max(errors) <= 50_000_000)
                    for tol in (40, 60, 100):
                        result[f"{name}_within_{tol}"] += int(max(errors) <= tol * 1_000_000)
    result["shared_starts"] = starts
    for k, values in spans_by_clock.items():
        result[k + "_median_span_ms"] = round(median(values) / 1e6, 3) if values else ""
    return result


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    raw = json.loads((ROOT / "heldout.json").read_text())
    released = json.loads((ROOT / "distributed.json").read_text())
    jobs = []
    for pair, pub in zip(raw, released, strict=True):
        assert pair["id"] == pub["id"]
        for pin in [pair["svo"], pair["trajectory"], pub["mp4"]]:
            cache(args.cache, pin, args.download)
        jobs.append((args.cache, pair, pub["mp4"]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(measure, jobs))
    with args.out.open("x") as f:
        writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Equal counts", sum(r["source_frames"] == r["public_frames"] for r in results))
    print(
        "Median recording span ratio",
        median(r["source_span_ns"] / r["public_span_ns"] for r in results),
    )
    print(
        {
            k: sum(r[k] for r in results)
            for k in list(results[0])
            if k.endswith("_pass") or k == "shared_starts"
        }
    )
    print(
        {
            k: median(r[k] for r in results if r[k] != "")
            for k in list(results[0])
            if k.endswith("median_span_ms")
        }
    )


if __name__ == "__main__":
    main()
