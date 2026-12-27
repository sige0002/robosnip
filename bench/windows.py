"""Replay four public windows. Pass --sequential to download full OpenArm sim MP4s."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile

import av
import requests

from robosnip.reader import capture

CASES = {
    "aloha": (
        "lerobot/aloha_mobile_cabinet",
        "7a752b39f7e69de7e38aee485a6bab07528a061a",
        15,
        240,
        340,
    ),
    "sim": (
        "enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot",
        "c37b77992de5004bf0f6f582cbe2e369fc8f9fe4",
        12,
        40,
        100,
    ),
    "so101": (
        "lerobot/svla_so101_pickplace",
        "f641879e22172be7e8161d5e6c1503c2d2feb657",
        15,
        80,
        140,
    ),
    "openarm": (
        "anvil-robotics/openarm-pick-and-place-ikea-red-block",
        "1e79c38034872b73e29fc033654d0bb21705a879",
        118,
        230,
        270,
    ),
}


def sequential(doc):
    """Decode from the start, no seek or ranges, compare every timestamp and pixel hash."""
    source = doc["source"]
    url = f"https://huggingface.co/datasets/{source['dataset']}/resolve/{source['revision']}"
    matches = 0
    for camera in doc["cameras"]:
        path = camera["path"]
        with tempfile.TemporaryFile(suffix=".mp4") as temp:
            with requests.get(f"{url}/{path}", stream=True, timeout=90) as response:
                response.raise_for_status()
                for part in response.iter_content(262144):
                    temp.write(part)
            if temp.tell() != source["files"][path]["size"]:
                raise ValueError("expected a full video for sequential comparison")
            temp.seek(0)
            with av.open(temp, format="mp4") as clip:
                first = round(camera["offset_s"] * doc["fps"]) + doc["start"]
                for i, frame in enumerate(clip.decode(video=0)):
                    if i < first:
                        continue
                    ref = camera["frames"][i - first]
                    digest = hashlib.sha256(frame.to_image().tobytes()).hexdigest()
                    if ref["rgb_sha256"] != digest or ref["time"] != float(
                        frame.pts * frame.time_base
                    ):
                        raise ValueError(f"mismatch at video index {i} of {path}")
                    matches += 1
                    if i - first == len(camera["frames"]) - 1:
                        break
    if matches != len(doc["rows"]) * len(doc["cameras"]):
        raise ValueError("incomplete sequential comparison")
    return matches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=list(CASES), action="append")
    p.add_argument("--sequential", action="store_true")
    args = p.parse_args()
    for name in args.case or CASES:
        repo, revision, episode, start, stop = CASES[name]
        doc = capture(repo, episode, start=start, stop=stop, revision=revision)
        s = doc["source"]
        full = sum(f["size"] for f in s["files"].values())
        video = sum(f["bytes"] for k, f in s["files"].items() if k.endswith(".mp4"))
        rec = dict(
            case=name,
            cameras=len(doc["cameras"]),
            rows=len(doc["rows"]),
            payload=s["received_bytes"],
            video=video,
            requests=s["requests"],
            full_files=full,
            percent=round(s["received_bytes"] * 100 / full, 3),
        )
        if args.sequential and name == "sim":
            rec["equal_rgb_and_pts"] = sequential(doc)
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
