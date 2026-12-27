"""Verify the reader comparison against eight live public DROID object listings."""

import argparse
import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

HERE = Path(__file__).resolve().parent
ENDPOINT = "https://storage.googleapis.com/storage/v1/b/gresearch/o"


def listing(session, pin, expected):
    path = unquote(urlparse(pin["source"]).path)
    prefix = path.removeprefix("/gresearch/").split("recordings/SVO/")[0] + "recordings/"
    if not prefix.startswith("robotics/droid_raw/1.0.1/"):
        raise ValueError("unexpected prefix")
    query = {"prefix": prefix, "fields": "nextPageToken,items(name,generation,size)"}
    response = session.get(ENDPOINT, params=query, timeout=30, allow_redirects=False)
    response.raise_for_status()
    body = response.json()
    if "nextPageToken" in body:
        raise ValueError(f"partial listing at {prefix}")
    objects = {
        r["name"].removeprefix(prefix): (r["generation"], int(r["size"])) for r in body["items"]
    }
    canonical = (json.dumps(objects, sort_keys=True) + "\n").encode()
    if sha256(canonical).hexdigest() != expected:
        raise ValueError(f"public listing has changed at {prefix}")
    return objects


def verify(objects, obj, pin):
    if pin is None:
        if obj in objects:
            raise ValueError(f"unexpected file {obj}")
        return 0
    generation = pin["source"].split("?generation=")[1]
    if objects.get(obj) != (generation, pin.get("bytes", pin.get("size"))):
        raise ValueError(f"inconsistent generation or size for {obj}")
    return 1


def inventory(session):
    refs = json.loads((HERE / "references.json").read_bytes())
    pins = {r["file"]: r for r in json.loads((HERE / "pins.json").read_bytes())}
    pins.update(refs["additional"])
    for episode, digest in refs["listings"].items():
        files = {n: p for n, p in pins.items() if p["trajectory"] == episode + ".h5"}
        objects = listing(session, next(iter(files.values())), digest)
        svo = mono = stereo = timestamps = stereo_timestamps = 0
        for name, pin in files.items():
            cam = Path(name).stem.rsplit("-", 1)[1]
            svo += verify(objects, f"SVO/{cam}.svo", pin)
            mono += verify(objects, f"MP4/{cam}.mp4", refs["published"].get(name))
            timestamps += verify(objects, f"MP4/{cam}_timestamps.json", refs["sidecars"].get(name))
            stereo += int(f"MP4/{cam}-stereo.mp4" in objects)
            stereo_timestamps += int(f"MP4/{cam}-stereo_timestamps.json" in objects)
        yield {
            "episode": episode,
            "svo": svo,
            "serial_mp4": mono,
            "serial_timestamps": timestamps,
            "stereo_mp4": stereo,
            "stereo_timestamps": stereo_timestamps,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="query public GCS")
    parser.parse_args()
    with requests.Session() as session:
        session.trust_env = False
        rows = list(inventory(session))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
