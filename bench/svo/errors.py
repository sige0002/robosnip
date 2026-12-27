"""Compare the frame selected by position with the unique clock match on active rows."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

import h5py
from independent import HERE, require, timeline, unique_pairs, verified


def errors(cache):
    h5s = {
        g: {p["file"]: p for p in json.loads((HERE.parent / "timing" / (g + ".json")).read_bytes())}
        for g in ("holdout", "droid")
    }
    pins = json.loads((HERE / "pins.json").read_bytes())
    with (HERE / "streams.csv").open(newline="") as f:
        expected = {r["file"]: int(r["shifted_active"]) for r in csv.DictReader(f)}
    for pin in pins:
        name = pin["file"]
        path = verified(cache / "svo" / name, pin)
        camera = path.stem.rsplit("-", 1)[1]
        ns, _, _, _ = timeline(path.read_bytes(), camera)
        ms = [t // 1_000_000 for t in ns]
        cohort, log = pin["cohort"], pin["trajectory"]
        with h5py.File(verified(cache / cohort / log, h5s[cohort][log]), "r") as h5:
            root = h5["observation/timestamp"]
            camera_key = "cameras/" + camera
            times = root[camera_key + "_frame_received"][:].tolist()
            start = root[camera_key + "_read_start"][:].tolist()
            end = root[camera_key + "_read_end"][:].tolist()
            policy = root["control/policy_start"][:].tolist()
            skip = root["skip_action"][:].tolist()
        matched = unique_pairs(times, ms)
        row_for_frame = {j: i for i, j in matched.items()}
        selected = [i for i, j in matched.items() if not skip[i] and i != j]
        require(len(selected) == expected[name], f"unexpected shifted count in {name}")
        for i in selected:
            # On these data, the same-index frame also has a unique HDF5 partner.
            require(i in row_for_frame, f"cannot identify the same-index frame on {name} row {i}")
            k, j = row_for_frame[i], matched[i]
            yield {
                "file": name,
                "h5_row": i,
                "matched_frame": j,
                "indexed_frame_h5_row": k,
                "image_error_ms": ms[i] - ms[j],
                "indexed_image_minus_policy_ms": ms[i] - policy[i],
                "matched_image_minus_policy_ms": ms[j] - policy[i],
                "indexed_read_start_minus_policy_ms": start[k] - policy[i],
                "indexed_read_end_minus_policy_ms": end[k] - policy[i],
                "matched_read_end_minus_policy_ms": end[i] - policy[i],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    rows = list(errors(args.cache))
    absolute = [abs(r["image_error_ms"]) for r in rows]
    print(
        f"{len(rows)} shifted active rows. Absolute image time difference in ms. "
        f"Median {median(absolute):g}, maximum {max(absolute)}, "
        f"{sum(t > 50 for t in absolute)} over 50, {sum(t > 100 for t in absolute)} over 100.",
        file=sys.stderr,
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
