"""Check the paired two-stream trial tables with the standard library."""

import argparse
import sys
from itertools import product
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from check_results import compare, read

REGIMES = ("agent-fast", "object-fast")
RULES = ("latest", "backoff", "window", "exact")
CONTRASTS = {
    "primary": ("latest", "latest", "window", "window"),
    "train_only": ("latest", "latest", "window", "latest"),
    "deploy_only": ("latest", "latest", "latest", "window"),
    "backoff": ("latest", "latest", "backoff", "backoff"),
    "exact": ("latest", "latest", "exact", "exact"),
    "vs_backoff": ("backoff", "backoff", "window", "window"),
    "vs_exact": ("exact", "exact", "window", "window"),
    "clean_switch": ("clean", "latest", "clean", "window"),
}


def verify(folder, smoke=False):
    train = [300] if smoke else range(200, 205)
    env = range(300000, 300002) if smoke else range(200000, 200096)
    groups = list(product(REGIMES, (*RULES, "clean"), RULES))
    pairs = [(str(s), str(e)) for s, e in product(train, env)]
    summary = read(folder / "summary.csv", "regime train_rule deploy_rule", groups)
    diffs = read(folder / "comparisons.csv", "regime contrast", product(REGIMES, CONTRASTS))
    trials = read(
        folder / "trials.csv.gz",
        "regime train_rule deploy_rule train_seed environment_seed",
        ((*k, *key) for k, key in product(groups, pairs)),
    )
    outcomes = {}
    for group, row in summary.items():
        items = [trials[(*group, *key)] for key in pairs]
        success = [int(r["success"]) for r in items]
        peak = [float(r["peak"]) for r in items]
        steps = [int(r["steps"]) for r in items]
        for done, coverage, n in zip(success, peak, steps, strict=True):
            if not (0 <= coverage <= 1.000000001 and done in (0, 1) and 1 <= n <= 300):
                raise ValueError(f"Invalid trial in {group}")
            if (not done and n < 300) or (done != int(coverage > 0.95) and coverage != 0.95):
                raise ValueError(f"Termination mismatch in {group}")
        rates = [mean(success[i : i + len(env)]) for i in range(0, len(success), len(env))]
        compare(
            row,
            trials=len(items),
            successes=sum(success),
            success_rate=mean(success),
            min_seed_rate=min(rates),
            max_seed_rate=max(rates),
            mean_peak=mean(peak),
            mean_steps=mean(steps),
        )
        outcomes[group] = success, peak
    for (role, name), row in diffs.items():
        a, b, c, d = CONTRASTS[name]
        if (row["ref_train"], row["ref_deploy"], row["new_train"], row["new_deploy"]) != (
            a,
            b,
            c,
            d,
        ):
            raise ValueError("Unexpected contrast")
        before, peak_before = outcomes[role, a, b]
        after, peak_after = outcomes[role, c, d]
        gap = [y - x for x, y in zip(before, after, strict=True)]
        compare(
            row,
            wins=gap.count(1),
            losses=gap.count(-1),
            delta_pp=100 * mean(gap),
            peak_delta=mean(peak_after) - mean(peak_before),
        )
    # The Exact rule assembles the very same state when stream roles swap.
    # A clean-trained model is shared. Exact-trained models also have identical inputs.
    for training, key in product(("clean", "exact"), pairs):
        original = trials[("agent-fast", training, "exact", *key)]
        reversed_roles = trials[("object-fast", training, "exact", *key)]
        if any(original[f] != reversed_roles[f] for f in ("success", "peak", "steps")):
            raise ValueError(f"Role-swap control failed for {training} at {key}")
    print(
        f"Verified {len(trials):,} trials, {len(summary)} groups and {len(diffs)} paired contrasts."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).with_name("results"))
    parser.add_argument("--smoke", action="store_true", help="check a short run")
    args = parser.parse_args()
    verify(args.folder, args.smoke)
