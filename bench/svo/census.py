"""Count matching public DROID 1.0.1 filenames without fetching recordings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = "robotics/droid_raw/1.0.1/"
ENDPOINT = "https://storage.googleapis.com/storage/v1/b/gresearch/o"
CAMERA = re.compile(r"recordings/(SVO|MP4)/([0-9]+)(-stereo)?(\.svo|\.mp4|_timestamps\.json)")
COLUMNS = [
    "folders",
    "trajectory",
    "svo",
    "mp4",
    "json",
    "stereo",
    "stereo_json",
    "mp4_missing_json",
    "mp4_missing_json_with_svo_h5",
    "svo_missing_mp4",
    "svo_missing_mp4_with_h5",
    "folders_mp4_missing_json",
    "folders_mp4_with_all_json",
    "folders_svo_without_any_mp4",
    "folders_svo_without_h5",
    "other_media_names",
]


def object_names(cache, live):
    next_page = None
    retry = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    with requests.Session() as client:
        client.mount("https://", HTTPAdapter(max_retries=retry))
        for page in range(10000):
            path = cache / f"{page:05d}.json"
            if not path.exists():
                if not live:
                    raise FileNotFoundError(
                        f"{path} missing, use --live to request the public listing"
                    )
                q = {"prefix": ROOT, "fields": "nextPageToken,items(name)", "maxResults": 1000}
                if next_page is not None:
                    q["pageToken"] = next_page
                time.sleep(0.40)
                r = client.get(ENDPOINT, params=q, timeout=(10, 60))
                r.raise_for_status()
                result = {"query": next_page, "response": r.json()}
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(result), encoding="utf-8")
                temp.rename(path)
            obj = json.loads(path.read_text(encoding="utf-8"))
            if obj["query"] != next_page:
                raise ValueError(f"listing chain broke at page {page}")
            body = obj["response"]
            for item in body.get("items", []):
                yield item["name"]
            if (page + 1) % 100 == 0:
                print(page + 1, "pages", file=sys.stderr, flush=True)
            next_page = body.get("nextPageToken")
            if not next_page:
                print(page + 1, "pages complete", file=sys.stderr)
                return
    raise ValueError("page limit exceeded")


def folders(names, digest, totals):
    previous = None
    for s in names:
        if not s.startswith(ROOT) or (previous is not None and s <= previous):
            raise ValueError("unexpected object prefix, duplicate or order")
        digest.update(s.encode("utf-8") + b"\0")
        previous = s
        totals["objects"] += 1
        parts = s[len(ROOT) :].split("/", 4)
        if len(parts) == 5 and parts[1] in ("success", "failure"):
            yield tuple(parts[:4]), parts[-1]
        else:
            totals["outside_episode_layout"] += 1


def row_for_folder(items):
    cams = defaultdict(set)
    h5 = False
    other = 0
    for _, file in items:
        if file == "trajectory.h5":
            h5 = True
        elif match := CAMERA.fullmatch(file):
            sub, camera, stereo, suffix = match.groups()
            if sub == "SVO" and suffix == ".svo" and not stereo:
                cams["svo"].add(camera)
            elif sub == "MP4" and suffix in (".mp4", "_timestamps.json"):
                if stereo:
                    group = "stereo" if suffix == ".mp4" else "stereo_json"
                else:
                    group = "mp4" if suffix == ".mp4" else "json"
                cams[group].add(camera)
            else:
                other += 1
        elif file.startswith(("recordings/MP4/", "recordings/SVO/")):
            other += 1
    missing = cams["mp4"] - cams["json"]
    svo = cams["svo"]
    extra = svo - cams["mp4"]
    return Counter(
        folders=1,
        trajectory=int(h5),
        svo=len(svo),
        mp4=len(cams["mp4"]),
        json=len(cams["json"]),
        stereo=len(cams["stereo"]),
        stereo_json=len(cams["stereo_json"]),
        mp4_missing_json=len(missing),
        mp4_missing_json_with_svo_h5=len(missing & svo) if h5 else 0,
        svo_missing_mp4=len(extra),
        svo_missing_mp4_with_h5=len(extra) if h5 else 0,
        folders_mp4_missing_json=int(bool(missing)),
        folders_mp4_with_all_json=int(bool(cams["mp4"]) and not missing),
        folders_svo_without_any_mp4=int(bool(svo) and not cams["mp4"]),
        folders_svo_without_h5=int(bool(svo) and not h5),
        other_media_names=other,
    )


def summarize(names):
    digest = hashlib.sha256()
    totals = Counter()
    groups = defaultdict(Counter)
    for prefix, items in groupby(folders(names, digest, totals), key=lambda x: x[0]):
        g = prefix[:2]
        groups[g].update(row_for_folder(items))
    totals["names_sha256"] = digest.hexdigest()
    rows = [
        dict(lab=lab, outcome=outcome, **dict(v)) for (lab, outcome), v in sorted(groups.items())
    ]
    combined = Counter()
    for g in groups.values():
        combined.update(g)
    rows.append(dict(lab="all", outcome="both", **dict(combined)))
    return rows, dict(totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="private cache for public object names")
    p.add_argument("--live", action="store_true", help="list the whole release one page at a time")
    p.add_argument(
        "--out", type=Path, required=True, help="new directory for aggregate CSV and name hash"
    )
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    rows, stats = summarize(object_names(args.cache, args.live))
    args.out.mkdir(parents=True)
    with (args.out / "census.csv").open("x") as f:
        out = csv.DictWriter(f, ["lab", "outcome", *COLUMNS], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    (args.out / "census.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
    print(rows[-1])


if __name__ == "__main__":
    main()
