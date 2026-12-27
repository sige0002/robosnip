"""Run where hfjs.json lives, in a RoboSnip environment."""

import json
from pathlib import Path

from robosnip.reader import capture

for case in json.loads(Path("hfjs.json").read_text()):
    snip = capture(
        case["repo"],
        case["episode"],
        revision=case["revision"],
        start=case["start"],
        stop=case["stop"],
    )
    src = snip["source"]
    files = src["files"]
    numeric = sum(record["bytes"] for key, record in files.items() if not key.endswith(".mp4"))
    assert len(snip["rows"]) == len(case["rows"])
    assert all(
        row[k] == v
        for row, ref in zip(snip["rows"], case["rows"], strict=True)
        for k, v in ref.items()
    )
    offsets = {v["cameraKey"]: v["fromSec"] for v in case["videos"]}
    assert {cam["key"] for cam in snip["cameras"]} == set(offsets)
    assert all(abs(cam["offset_s"] - offsets[cam["key"]]) < 1e-8 for cam in snip["cameras"])
    print(case["repo"], len(case["rows"]), "rows exact, per-camera offsets match", flush=True)
    print(
        "js bytes",
        case["received_bytes"],
        "js requests",
        case["requests"],
        "rs numeric bytes",
        numeric,
        "rs all bytes",
        src["received_bytes"],
        "rs all requests",
        src["requests"],
        flush=True,
    )
