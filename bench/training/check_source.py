# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==27.0.0", "zarr==3.5.0"]
# ///
"""Optional source audit. Compare the pinned LeRobot file to Stanford's original PushT archive."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import zarr
from pusht import DIGEST

ARCHIVE = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"
ARCHIVE_SHA = "63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9"


def compare(data, archive):
    if hashlib.sha256(data.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected LeRobot input")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected Stanford input")
    table = pq.ParquetFile(data).read()
    ends = np.cumsum(np.bincount(np.asarray(table["episode_index"])))
    with zarr.storage.ZipStore(archive, mode="r") as store:
        root = zarr.open_group(
            store,
            path="pusht/pusht_cchi_v7_replay.zarr",
            mode="r",
            zarr_format=2,
            use_consolidated=False,
        )
        state = root["data/state"][:]
        np.testing.assert_array_equal(root["meta/episode_ends"][:], ends)
        np.testing.assert_array_equal(root["data/action"][:], table["action"].to_pylist())
        np.testing.assert_array_equal(state[:, :2], table["observation.state"].to_pylist())
    edge = np.array(table["observation.environment_state"].to_pylist())[:, :4].reshape(-1, 2, 2)
    np.testing.assert_allclose(edge.mean(axis=1), state[:, 2:4], atol=2e-5, rtol=0)
    direction = np.column_stack((np.cos(state[:, 4]), np.sin(state[:, 4])))
    np.testing.assert_allclose((edge[:, 1] - edge[:, 0]) / 120, direction, atol=1e-6, rtol=0)
    print(f"Matched {len(ends)} episodes and {len(state)} commands, agent positions and T poses.")
    for name in ("next.done", "next.success"):
        print(name, int(np.count_nonzero(np.asarray(table[name]))), "true rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "parquet", type=Path, help="pusht-keypoints.parquet from the preparation step"
    )
    parser.add_argument("--archive", type=Path, help="local pusht.zip for an offline check")
    args = parser.parse_args()
    if not args.parquet.is_file():
        parser.error("missing parquet file, run the preparation step first")
    if args.archive:
        compare(args.parquet, args.archive)
    else:
        with TemporaryDirectory() as folder:
            target = Path(folder) / "pusht.zip"
            with urlopen(ARCHIVE, timeout=120) as response:
                target.write_bytes(response.read(32_000_000))
            compare(args.parquet, target)
