# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.5.5", "pyarrow==27.0.0", "scikit-learn==1.10.0",
#   "scipy==1.18.1", "threadpoolctl==3.8.0", "gym-pusht==0.1.8",
#   "gymnasium==1.4.0", "pymunk==6.11.1", "shapely==2.2.0",
#   "embodied-sync==0.1.3",
# ]
# ///
"""Train and deploy CPU PushT policies with different pose-pair selection rules."""

import argparse
import json
import multiprocessing
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
from pairing import (
    ENV_SEEDS,
    ROLES,
    RULES,
    SMOKE_SEEDS,
    build_plans,
    digest,
    make_clocks,
    validate,
    write_clock_metrics,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import pusht as bc

TRAINING = (*RULES, "clean")
CONTRASTS = (
    # Name, reference training and deployment rules, new training and deployment rules.
    ("primary", "latest", "latest", "window", "window"),
    ("train_only", "latest", "latest", "window", "latest"),
    ("deploy_only", "latest", "latest", "latest", "window"),
    ("backoff", "latest", "latest", "backoff", "backoff"),
    ("exact", "latest", "latest", "exact", "exact"),
    ("vs_backoff", "backoff", "backoff", "window", "window"),
    ("vs_exact", "exact", "exact", "window", "window"),
    ("clean_switch", "clean", "latest", "clean", "window"),
)


def paired_inputs(data, clocks, role, rule):
    anchor = data.arms["clean"]
    if rule == "clean":
        return data.state[anchor]
    starts = np.cumsum(np.bincount(data.ep)) - np.bincount(data.ep)
    selected = np.concatenate([start + clocks[e].ids[rule] for e, start in enumerate(starts)])
    if not np.all(data.ep[selected] == data.ep[anchor, None]):
        raise ValueError("Observation crossed an episode boundary")
    agent, obj = selected.T if role == "agent-fast" else selected.T[::-1]
    return np.column_stack((data.state[agent, :2], data.state[obj, 2:]))


def train(data, clocks, role, rule, model_seed, full):
    anchor = data.arms["clean"]
    now = paired_inputs(data, clocks, role, rule)
    previous = now[np.arange(len(now)) - (data.frame[anchor] > 0)]
    keep = data.ep[anchor] % 10 != 0
    if not full:
        keep &= np.arange(len(keep)) % 10 == 0
    x = bc.features(now, previous)[keep]
    y = bc.action_targets(data, now)[keep]
    return bc.fit(x, y, "bc", model_seed, full)


def rollout(env, net, schedule, seed):
    obs, _ = env.reset(seed=seed)
    truth = np.empty((len(schedule), 6), dtype=np.float32)
    observed = np.empty_like(truth)
    peak = 0.0
    rng = np.random.default_rng(seed)
    for t, (agent, obj) in enumerate(schedule):
        if not (0 <= agent <= t and 0 <= obj <= t):
            raise ValueError("Unexpected future or missing observation")
        truth[t] = [*obs[:4], np.cos(obs[4]), np.sin(obs[4])]
        observed[t, :2] = truth[agent, :2]
        observed[t, 2:] = truth[obj, 2:]
        if t % bc.EXECUTE == 0:
            previous = max(0, t - 1)
            chunk = bc.predict(
                net, "bc", observed[t : t + 1], observed[previous : previous + 1], rng
            )[0]
        obs, _, done, limit, info = env.step(chunk[t % bc.EXECUTE])
        peak = max(peak, info["coverage"])
        if done or limit:
            if bool(done) != (peak > 0.95) or not np.isfinite(peak):
                raise ValueError("Unexpected termination criterion")
            return int(done), round(peak, 9), t + 1
    raise RuntimeError("Expected a 300-step episode limit")


def run_model(data, clocks, job):
    import gym_pusht  # noqa: F401  Import registers the environment.
    import gymnasium as gym
    from threadpoolctl import threadpool_limits

    model_seed, train_rule, roles, full = job
    seeds = ENV_SEEDS if full else SMOKE_SEEDS
    with threadpool_limits(limits=1):
        net = train(data, clocks, roles[0], train_rule, model_seed, full)
        env = gym.make("gym_pusht/PushT-v0", obs_type="state")
        cells = []
        try:
            for role, deploy, seed in product(roles, RULES, seeds):
                ids = clocks[seed].ids[deploy]
                pair = ids if role == "agent-fast" else ids[:, ::-1]
                cells.append(
                    (role, train_rule, deploy, model_seed, seed, *rollout(env, net, pair, seed))
                )
        finally:
            env.close()
    return cells


def aggregate(folder, trials, train_seeds, env_seeds):
    m, n = len(train_seeds), len(env_seeds)
    rng = np.random.default_rng(777)
    weights_m = rng.multinomial(m, [1 / m] * m, size=4000)
    weights_n = rng.multinomial(n, [1 / n] * n, size=4000)

    def interval(gap):
        draws = ((weights_m @ gap) * weights_n).sum(axis=1) / (m * n)
        return (gap.mean(), *np.quantile(draws, [0.025, 0.975]))

    groups = []
    contrasts = []
    for role in ROLES:
        scores = {}
        for train_rule, deploy in product(TRAINING, RULES):
            group = [r for r in trials if r[:3] == (role, train_rule, deploy)]
            if [r[3:5] for r in group] != list(product(train_seeds, env_seeds)):
                raise ValueError("Unexpected or unpaired outcomes")
            score = np.array([r[5:] for r in group]).reshape(m, n, 3)
            scores[train_rule, deploy] = score
            success = score[:, :, 0]
            rate = success.mean(axis=1)
            groups.append(
                (
                    role,
                    train_rule,
                    deploy,
                    m * n,
                    int(success.sum()),
                    *np.round(
                        [
                            success.mean(),
                            rate.min(),
                            rate.max(),
                            *score[:, :, 1:].mean(axis=(0, 1)),
                        ],
                        6,
                    ),
                )
            )
        for name, a, b, c, d in CONTRASTS:
            delta = scores[c, d] - scores[a, b]
            success = delta[:, :, 0]
            contrasts.append(
                (
                    role,
                    name,
                    a,
                    b,
                    c,
                    d,
                    (success > 0).sum(),
                    (success < 0).sum(),
                    *np.round([*interval(success * 100), *interval(delta[:, :, 1])], 6),
                )
            )
    bc.write_csv(
        folder / "summary.csv",
        (
            "regime",
            "train_rule",
            "deploy_rule",
            "trials",
            "successes",
            "success_rate",
            "min_seed_rate",
            "max_seed_rate",
            "mean_peak",
            "mean_steps",
        ),
        groups,
    )
    bc.write_csv(
        folder / "comparisons.csv",
        (
            "regime",
            "contrast",
            "ref_train",
            "ref_deploy",
            "new_train",
            "new_deploy",
            "wins",
            "losses",
            "delta_pp",
            "lower_pp",
            "upper_pp",
            "peak_delta",
            "peak_lower",
            "peak_upper",
        ),
        contrasts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("pair-run"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--prepare", action="store_true", help="generate and validate the two RoboSnip plans"
    )
    action.add_argument("--check", action="store_true", help="validate the existing plans")
    action.add_argument("--full", action="store_true", help="run 45 fits and 19,200 rollouts")
    parser.add_argument("--robosnip", default="robosnip", help="CLI path for --prepare")
    parser.add_argument("--jobs", type=int, default=1, help="parallel CPU workers")
    args = parser.parse_args()
    root = args.out
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if args.prepare and any((root / p).exists() for p in ("window", "exact")):
        parser.error("choose a new --out for --prepare")
    if not args.prepare and not all(
        (root / p / "choices.csv").is_file() for p in ("window", "exact")
    ):
        parser.error("run --prepare for this output folder first")
    root.mkdir(parents=True, exist_ok=True)
    data = bc.prepare(root)
    clocks = make_clocks(data)
    if args.prepare:
        build_plans(root, clocks, args.robosnip)
    validate(root, clocks)
    write_clock_metrics(root / "clocks.csv", clocks)
    print(
        "Checked",
        sum(len(c.deadline) for c in clocks.values()),
        "scheduled pairs per rule",
        flush=True,
    )
    if args.prepare or args.check:
        return

    dest = root / ("full" if args.full else "smoke")
    dest.mkdir(exist_ok=True)
    packages = (
        "numpy",
        "pyarrow",
        "scikit-learn",
        "scipy",
        "gym-pusht",
        "gymnasium",
        "pymunk",
        "shapely",
        "embodied-sync",
    )
    metadata = dict(
        full=args.full,
        revision=bc.REV,
        parquet_sha256=bc.DIGEST,
        architecture=platform.machine(),
        python=platform.python_version(),
        dependencies={k: version(k) for k in packages},
        rule_sha256={r: digest(clocks, r) for r in RULES},
    )
    (dest / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    train_seeds = range(200, 205) if args.full else [300]
    jobs = []
    for seed in train_seeds:
        for regime, rule in product(ROLES, RULES):
            jobs.append((seed, rule, (regime,), args.full))
        jobs.append((seed, "clean", ROLES, args.full))
    results = []
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, cells in enumerate(
            pool.map(run_model, [data] * len(jobs), [clocks] * len(jobs), jobs), 1
        ):
            matched = [r[5] for r in cells if r[1] == r[2]]
            print(
                i,
                "/",
                len(jobs),
                *jobs[i - 1][:3],
                f"matched {sum(matched)} / {len(matched)}" if matched else "clean control",
                flush=True,
            )
            results.extend(cells)
    bc.write_csv(
        dest / "trials.csv.gz",
        (
            "regime",
            "train_rule",
            "deploy_rule",
            "train_seed",
            "environment_seed",
            "success",
            "peak",
            "steps",
        ),
        results,
    )
    aggregate(dest, results, train_seeds, ENV_SEEDS if args.full else SMOKE_SEEDS)
    print("Wrote", dest)


if __name__ == "__main__":
    main()
