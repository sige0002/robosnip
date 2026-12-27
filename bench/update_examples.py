"""Bind the inspector's saved case IDs to pinned, successfully reviewed RGB results."""

import argparse
import csv
import json
import re
from pathlib import Path

from boundaries import pins

SCRIPT = Path(__file__).resolve().parents[1] / "web/site/cases.js"


def update(dataset, review, pin, controls):
    repo = dataset["repo"]
    if (dataset["revision"], review["source"]["dataset"], review["source"]["revision"]) != (
        pin["revision"],
        repo,
        pin["revision"],
    ) or (review["reference"]["dataset"], review["reference"]["revision"]) != (
        repo,
        pin["compare_v2"],
    ):
        raise ValueError("Source mismatch")
    entries = review["verified_changes"]
    if review["findings"] or len(entries) != review["original_findings"]:
        raise ValueError("Unresolved findings")
    changes = {(r["episode"], r["camera"]): r for r in entries}
    if len(changes) != len(entries):
        raise ValueError("Duplicate evidence")
    for hit in dataset["hits"]:
        ep = hit["episode"]
        camera = "observation.images." + hit["camera"]
        change = changes.pop((ep, camera))
        test = controls.pop((repo, ep, camera))
        comparison = change["comparison"]
        n = hit["end"] - hit["first"]
        if (
            not comparison["identical"]
            or n != comparison["equal_rgb"]
            or n != comparison["compared"]
            or n != int(test["frames"])
            or (hit["first"], hit["end"]) != (change["first"], change["end"])
        ):
            raise ValueError("Frame counts or positions disagree")
        for key, path in [("file", change["path"]), ("nextFile", change["candidate"]["path"])]:
            match = re.fullmatch(r"videos/(.+)/chunk-(\d+)/file-(\d+)[.]mp4", path)
            if not match or match[1] != camera or [int(match[2]), int(match[3])] != hit[key]:
                raise ValueError("File mismatch")
        hit["matched"] = n
        hit["control"] = [int(test["chosen"]), int(test["equal_rgb"])] if test["chosen"] else None
        if hit["control"] and hit["control"][0] == ep:
            raise ValueError("Same episode used as a negative control")
    if changes:
        raise ValueError("Evidence missing in inspector")
    dataset.pop("study", None)
    dataset["reference"] = pin["compare_v2"]
    dataset["reviewed"] = len(entries)
    dataset["reviewBytes"] = sum(review[k]["received_bytes"] for k in ("source", "reference"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="output from recovery.py --all-known")
    parser.add_argument("controls", type=Path, help="CSV from same_length.py")
    parser.add_argument("--write", action="store_true", help="update the examples in place")
    args = parser.parse_args()
    content = SCRIPT.read_text(encoding="utf-8")
    prefix, payload = content.split(" = ", 1)
    datasets = json.loads(payload.strip().removesuffix(";"))
    known = {p["repo"]: p for p in pins() if p["suite"] == "known"}
    with args.controls.open(encoding="utf-8") as f:
        controls = {(r["dataset"], int(r["episode"]), r["camera"]): r for r in csv.DictReader(f)}
    for d in datasets:
        pin = known.pop(d["repo"])
        path = args.reports / (d["repo"].split("/")[1] + ".json")
        update(d, json.loads(path.read_text(encoding="utf-8")), pin, controls)
    if known or controls:
        raise ValueError("Extra pins or trials")
    text = prefix + " = " + json.dumps(datasets, ensure_ascii=False, separators=(",", ":")) + ";\n"
    if args.write:
        SCRIPT.write_text(text, encoding="utf-8")
    elif content != text:
        raise ValueError("Inspector data differs from these reports. Inspect before using --write.")


if __name__ == "__main__":
    main()
