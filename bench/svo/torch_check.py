"""Check a real PyTorch DataLoader with reordered, repeated raw DROID windows."""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from robosnip.svo import DroidClips


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode")
    args = p.parse_args()
    clips = DroidClips(args.episode)
    if len(clips) < 2:
        raise ValueError("use a folder with two or more complete clips")
    ids = [len(clips) - 1, 0, len(clips) - 1, 1]
    direct = clips.__getitems__(ids)
    for workers in [0, 2]:
        loader = DataLoader(
            clips,
            batch_size=2,
            sampler=ids,
            num_workers=workers,
            multiprocessing_context="spawn" if workers else None,
        )
        n = 0
        for batch in loader:
            for i, row in enumerate(batch["rows"]):
                item = direct[n]
                np.testing.assert_array_equal(row.numpy(), item["rows"])
                if int(batch["peak_ns"][i]) != item["peak_ns"]:
                    raise ValueError("peak timing error mismatch")
                for key in ("rgb", "sample_ids", "clocks_ns", "action", "observation/robot_state"):
                    for name, values in item[key].items():
                        np.testing.assert_array_equal(batch[key][name][i].numpy(), values)
                n += 1
        if n != len(ids):
            raise ValueError("missing windows")
        print(f"PyTorch {torch.__version__}, workers={workers}, matched {n}/{len(ids)}")


if __name__ == "__main__":
    main()
