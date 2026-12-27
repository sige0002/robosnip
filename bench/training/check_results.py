"""Verify the full PushT tables against paired trial records. Python stdlib only."""

import argparse
import csv
import gzip
from itertools import product
from pathlib import Path
from statistics import mean

POLICIES = ("bc", "flow")
MODES = ("fresh", "delayed")
ARMS = ("clean", "future", "bursts", "fixed", "stale", "arrival", "corrected")
TRAIN = range(100, 105)
ENVS = range(100000, 100128)


def read(path, fields, keys):
    records = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            key = tuple(row[name] for name in fields.split())
            if key in records:
                raise ValueError(f"Repeated {path.name} key {key}")
            records[key] = row
    if records.keys() != {tuple(map(str, key)) for key in keys}:
        raise ValueError(f"Unexpected key set in {path.name}")
    return records


def compare(row, **numbers):
    for name, value in numbers.items():
        if not abs(value - float(row[name])) < 0.00000051:
            raise ValueError(f"{name} mismatch. Expected {value} in {row}")


def main(folder):
    summaries = read(
        folder / "summary.csv", "policy deployment training", product(POLICIES, MODES, ARMS)
    )
    validation = read(
        folder / "validation.csv", "policy arm train_seed", product(POLICIES, ARMS, TRAIN)
    )
    differences = read(
        folder / "comparisons.csv",
        "policy deployment corrected_minus",
        product(POLICIES, MODES, ARMS[:-1]),
    )
    trials = read(
        folder / "trials.csv.gz",
        "policy deployment arm train_seed environment_seed",
        product(POLICIES, MODES, ARMS, TRAIN, ENVS),
    )
    for key, row in trials.items():
        peak, success, steps = float(row["peak"]), int(row["success"]), int(row["steps"])
        if not (0 <= peak <= 1.000000001 and success in (0, 1) and 1 <= steps <= 300):
            raise ValueError(f"Invalid trial {key}")
        if (not success and steps < 300) or (success != int(peak > 0.95) and peak != 0.95):
            raise ValueError(f"Inconsistent terminal event in trial {key}")
    pairs = [(str(seed), str(env)) for seed, env in product(TRAIN, ENVS)]
    for (policy, mode, arm), row in summaries.items():
        group = [trials[(policy, mode, arm, *key)] for key in pairs]
        flags = [int(r["success"]) for r in group]
        rates = [mean(flags[i : i + len(ENVS)]) for i in range(0, len(flags), len(ENVS))]
        errors = [validation[policy, arm, str(s)] for s in TRAIN]
        compare(
            row,
            trials=len(pairs),
            successes=sum(flags),
            success_rate=mean(flags),
            min_seed_rate=min(rates),
            max_seed_rate=max(rates),
            mean_peak=mean(float(r["peak"]) for r in group),
            mean_steps=mean(int(r["steps"]) for r in group),
            validation_mae=mean(float(r["validation_mae"]) for r in errors),
            clean_mae=mean(float(r["clean_mae"]) for r in errors),
        )
        if arm == "corrected":
            continue
        other = [trials[(policy, mode, "corrected", *key)] for key in pairs]
        delta = [int(r["success"]) - v for r, v in zip(other, flags, strict=True)]
        gap = [float(r["peak"]) - float(q["peak"]) for r, q in zip(other, group, strict=True)]
        compare(
            differences[policy, mode, arm],
            wins=delta.count(1),
            losses=delta.count(-1),
            delta_pp=100 * mean(delta),
            peak_delta=mean(gap),
        )
    print(
        f"Verified {len(trials):,} trials, {len(summaries)} groups and {len(differences)} paired contrasts."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).with_name("results"))
    main(parser.parse_args().folder)
