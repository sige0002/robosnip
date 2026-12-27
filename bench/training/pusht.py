# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.5.5", "pyarrow==27.0.0", "scikit-learn==1.10.0",
#   "scipy==1.18.1", "threadpoolctl==3.8.0", "gym-pusht==0.1.8",
#   "gymnasium==1.4.0", "pymunk==6.11.1", "shapely==2.2.0",
# ]
# ///
"""Train small CPU policies with synthetic timing on public PushT state demonstrations."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq

REV = "ace8c161a68bc025c21a5f29f85b86a9a2c5e64b"
URL = f"https://huggingface.co/datasets/lerobot/pusht_keypoints/resolve/{REV}/data/chunk-000/file-000.parquet"
DIGEST = "8b4d978eeeb99254ddead01e79ee70d95a0416e27438ca9438c89a1682598ae0"
TICK = 100_000_000
CUTOFF = 20_000_000
HORIZON = 8
EXECUTE = 2
SCALE = 32 * np.sqrt(np.arange(1, HORIZON + 1))[:, None]
OBS = ("episode_index", "stream", "sample_id", "capture_ns", "available_ns")
SEL = ("episode_index", "frame_index", "decision_ns", "stream", "sample_id")


@dataclass
class Input:
    ep: np.ndarray
    frame: np.ndarray
    state: np.ndarray
    command: np.ndarray
    capture: np.ndarray
    arrival: np.ndarray
    arms: dict[str, np.ndarray]


def arrivals(frame, episode):
    delayed = (frame > 0) & ((frame + 5 * episode) % 17 < 4)
    return frame * TICK + np.where(delayed, 120_000_000, 5_000_000)


def prepare(out):
    path = out / "pusht-keypoints.parquet"
    if path.exists():
        body = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            body = response.read(3_000_000)
    if hashlib.sha256(body).hexdigest() != DIGEST:
        raise ValueError("Expected the pinned PushT data. Check the local file and download.")
    if not path.exists():
        path.write_bytes(body)
    table = pq.ParquetFile(io.BytesIO(body)).read(use_threads=False)
    ep = np.asarray(table["episode_index"])
    frame = np.asarray(table["frame_index"])
    lengths = np.bincount(ep)
    starts = np.cumsum(lengths) - lengths
    if (len(ep), len(lengths)) != (25650, 206) or not np.array_equal(
        frame + starts[ep], np.arange(len(ep))
    ):
        raise ValueError("Unexpected episode layout")
    corners = np.array(table["observation.environment_state"].to_pylist()).reshape(-1, 8, 2)
    # The T's first edge is 120 units long. Its midpoint is the simulator pose origin.
    state = np.column_stack(
        (
            table["observation.state"].to_pylist(),
            (corners[:, 0] + corners[:, 1]) / 2,
            (corners[:, 1] - corners[:, 0]) / 120,
        )
    ).astype(np.float32)
    command = np.array(table["action"].to_pylist(), dtype=np.float32)
    capture = frame * TICK
    ready = arrivals(frame, ep)
    anchor = np.flatnonzero(frame < lengths[ep] - 2)
    offset = np.array([0, 1, 2, 1])[((frame[anchor] + 3 * ep[anchor]) // 7) % 4]
    raw = anchor + offset
    start = starts[ep[anchor]]
    latest = []
    arrival = []
    # A direct independent scan is sufficient here because the episodes are short.
    for left, t in zip(start, anchor, strict=True):
        eligible = np.flatnonzero(ready[left : t + 1] <= capture[t] + CUTOFF) + left
        latest.append(eligible[-1])
        arrival.append(eligible[np.argmax(ready[eligible])])
    arms = {
        "clean": anchor,
        "future": anchor + 1,
        "bursts": raw,
        "fixed": np.maximum(raw - 1, start),
        "stale": np.maximum(anchor - 1, start),
        "arrival": np.array(arrival),
        "corrected": np.array(latest),
    }
    return Input(ep, frame, state, command, capture, ready, arms)


def write_csv(path, fields, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(rows)
    body = buf.getvalue().encode()
    if path.suffix == ".gz":
        body = gzip.compress(body, mtime=0)
    path.write_bytes(body)


def selections(d):
    for t, sample in zip(d.arms["clean"], d.arms["bursts"], strict=True):
        yield d.ep[t], d.frame[t], d.capture[t] + CUTOFF, "state", d.frame[sample]


def export_inputs(out, d):
    obs = ((d.ep[i], "state", d.frame[i], d.capture[i], d.arrival[i]) for i in range(len(d.frame)))
    write_csv(out / "observations.csv", OBS, obs)
    write_csv(out / "selections.csv", SEL, selections(d))


def check_choices(path, d):
    expected = {tuple(map(str, row)): i for i, row in enumerate(selections(d))}
    anchor = d.arms["clean"]
    corrected = np.empty_like(anchor)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in SEL)
            if key not in expected:
                raise ValueError(f"Unexpected or repeated choice {key!r}")
            i = expected.pop(key)
            if row["suggested_id"] != str(d.frame[d.arms["corrected"][i]]):
                raise ValueError(f"Unexpected suggestion at {key!r}")
            corrected[i] = anchor[i] - d.frame[anchor[i]] + int(row["suggested_id"])
    if expected:
        raise ValueError(f"Missing {len(expected)} decisions")
    d.arms["corrected"] = corrected


def timing_summary(out, d):
    anchor = d.arms["clean"]
    rows = []
    for arm, chosen in d.arms.items():
        if not np.array_equal(d.ep[anchor], d.ep[chosen]):
            raise ValueError("Choice crossed an episode boundary")
        after = d.capture[chosen] > d.capture[anchor] + CUTOFF
        late = d.arrival[chosen] > d.capture[anchor] + CUTOFF
        different = chosen != d.arms["corrected"]
        rows.append((arm, len(chosen), after.sum(), late.sum(), different.sum()))
    write_csv(
        out / "timing.csv",
        ("arm", "decisions", "future_capture", "unavailable", "diff_from_corrected"),
        rows,
    )
    ids = d.frame[d.arms["corrected"]].astype("<i8").tobytes()
    print(
        "Checked",
        len(anchor),
        "choices. SHA256 of local IDs (int64 LE)",
        hashlib.sha256(ids).hexdigest(),
    )


def rotate(points, heading, inverse=False):
    """World to object frame, or back with inverse=True."""
    x, y = points[..., 0], points[..., 1]
    c, s = heading[..., 0], heading[..., 1]
    if inverse:
        s = -s
    return np.stack((x * c + y * s, y * c - x * s), axis=-1)


def features(now, last):
    q = now[:, 4:]
    return np.column_stack(
        (
            rotate(now[:, 2:4] - 256, q) / 128,
            q,
            rotate(now[:, :2] - now[:, 2:4], q) / 96,
            rotate(now[:, :2] - last[:, :2], q) / 16,
            rotate(now[:, 2:4] - last[:, 2:4], q) / 8,
            (q - last[:, 4:]) * 10,
        )
    ).astype(np.float32)


def examples(d, arm):
    anchor = d.arms["clean"]
    chosen = d.arms[arm]
    previous = np.arange(len(chosen)) - (d.frame[anchor] > 0)
    return d.state[chosen], d.state[chosen[previous]]


def action_targets(d, state):
    anchor = d.arms["clean"]
    ends = np.cumsum(np.bincount(d.ep))[d.ep[anchor]] - 1
    idx = np.minimum(anchor[:, None] + np.arange(HORIZON), ends[:, None])
    delta = d.command[idx] - state[:, None, :2]
    local = rotate(delta, state[:, None, 4:])
    return (local / SCALE).astype(np.float32).reshape(len(state), -1)


def fit(x, y, policy, seed, full):
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor

    epochs = (120 if policy == "bc" else 180) if full else 2
    net = MLPRegressor(
        hidden_layer_sizes=(256,) * 3,
        batch_size=256,
        max_iter=epochs,
        n_iter_no_change=epochs + 1,
        tol=0,
        random_state=np.random.RandomState(seed),
    )
    if policy == "bc":
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            net.fit(x, y)
        if net.n_iter_ != epochs:
            raise RuntimeError("Unexpected epoch count")
    else:
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            z = rng.standard_normal(y.shape, dtype=np.float32)
            u = rng.random((len(y), 1), dtype=np.float32)
            inputs = np.column_stack((2 * x, 2 * u, (1 - u) * z + u * y))
            net.partial_fit(inputs, y - z)
    if not np.isfinite(net.loss_):
        raise ValueError("Training diverged")
    return net


def predict(net, policy, state, last, rng):
    def forward(a):
        for w, b in zip(net.coefs_[:-1], net.intercepts_[:-1], strict=True):
            a = np.maximum(a @ w + b, 0)
        return a @ net.coefs_[-1] + net.intercepts_[-1]

    x = features(state, last)
    if policy == "bc":
        y = forward(x)
    else:
        y = rng.standard_normal((len(x), 2 * HORIZON), dtype=np.float32)
        for step in range(8):
            time = np.full((len(x), 1), step / 4, dtype=np.float32)
            y += forward(np.column_stack((2 * x, time, y))) / 8
    local = y.reshape(-1, HORIZON, 2) * SCALE
    world = rotate(local, state[:, None, 4:], inverse=True) + state[:, None, :2]
    return np.clip(world, 0, 512)


def rollout(env, net, policy, seed, deployment):
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    ready = arrivals(np.arange(300), seed)
    past = []
    selected = []
    peak = 0.0
    for t in range(300):
        state = [*obs[:4], np.cos(obs[4]), np.sin(obs[4])]
        past.append(np.array([state], dtype=np.float32))
        # The newest eligible capture is at most one tick old in this schedule.
        late = deployment == "delayed" and ready[t] > t * TICK + CUTOFF
        selected.append(past[t - int(late)])
        if t % EXECUTE == 0:
            actions = predict(net, policy, selected[-1], selected[max(t - 1, 0)], rng)[0]
        obs, _, done, truncated, info = env.step(actions[t % EXECUTE])
        peak = max(peak, info["coverage"])
        if done or truncated:
            if bool(done) != (peak > 0.95) or not np.isfinite(peak):
                raise ValueError("Simulator termination mismatch")
            return seed, int(done), round(peak, 9), t + 1
    raise RuntimeError("Expected a 300-step time limit")


def run_job(d, spec):
    import gym_pusht  # noqa: F401  Import registers the environment.
    import gymnasium as gym
    from threadpoolctl import threadpool_limits

    policy, arm, seed, full = spec
    anchor = d.arms["clean"]
    train = d.ep[anchor] % 10 != 0
    valid = ~train
    if not full:
        train = train & (np.arange(len(train)) % 10 == 0)
    now, prev = examples(d, arm)
    x, y = features(now, prev), action_targets(d, now)
    with threadpool_limits(limits=1):
        net = fit(x[train], y[train], policy, seed, full)
        errors = []
        for rule in (arm, "clean"):
            states, last = examples(d, rule)
            pred = predict(net, policy, states[valid], last[valid], np.random.default_rng(30303))
            errors.append(np.abs(pred[:, 0] - d.command[anchor[valid]]).mean())
        env = gym.make("gym_pusht/PushT-v0", obs_type="state")
        env_seeds = range(100000, 100128) if full else range(4000, 4002)
        rows = []
        try:
            for mode in ("fresh", "delayed"):
                for env_seed in env_seeds:
                    rows.append(
                        (policy, arm, seed, mode, *rollout(env, net, policy, env_seed, mode))
                    )
        finally:
            env.close()
    return (policy, arm, seed, *errors), rows


def aggregate(out, offline, trials):
    means = []
    comparisons = []
    seeds = sorted({row[2] for row in trials})
    envs = sorted({row[4] for row in trials})
    rng = np.random.default_rng(776)
    # Paired, crossed bootstrap. Reuse both axes and draws across policies.
    m, n = len(seeds), len(envs)
    models = rng.multinomial(m, [1 / m] * m, size=4000)
    initial = rng.multinomial(n, [1 / n] * n, size=4000)

    def interval(delta):
        draws = ((models @ delta) * initial).sum(axis=1) / (m * n)
        return (delta.mean(), *np.quantile(draws, [0.025, 0.975]))

    for policy in ("bc", "flow"):
        for mode in ("fresh", "delayed"):
            scores = {}
            for arm in sorted({row[1] for row in trials}):
                group = [r for r in trials if r[0] == policy and r[3] == mode and r[1] == arm]
                if [(r[2], r[4]) for r in group] != [(s, e) for s in seeds for e in envs]:
                    raise ValueError("Mismatched evaluation trials")
                scores[arm] = np.array([r[5:] for r in group]).reshape(m, n, 3)
                success = scores[arm][:, :, 0]
                by_seed = success.mean(axis=1)
                mae = np.mean([r[3:] for r in offline if r[:2] == (policy, arm)], axis=0)
                means.append(
                    (
                        policy,
                        mode,
                        arm,
                        len(group),
                        int(success.sum()),
                        *np.round(
                            [
                                success.mean(),
                                by_seed.min(),
                                by_seed.max(),
                                *scores[arm][:, :, 1:].mean(axis=(0, 1)),
                                *mae,
                            ],
                            6,
                        ),
                    )
                )
            for arm, score in scores.items():
                if arm == "corrected":
                    continue
                delta = scores["corrected"] - score
                success = delta[:, :, 0]
                comparisons.append(
                    (
                        policy,
                        mode,
                        arm,
                        (success > 0).sum(),
                        (success < 0).sum(),
                        *np.round([*interval(100 * success), *interval(delta[:, :, 1])], 6),
                    )
                )
    write_csv(
        out / "summary.csv",
        (
            "policy",
            "deployment",
            "training",
            "trials",
            "successes",
            "success_rate",
            "min_seed_rate",
            "max_seed_rate",
            "mean_peak",
            "mean_steps",
            "validation_mae",
            "clean_mae",
        ),
        means,
    )
    write_csv(
        out / "comparisons.csv",
        (
            "policy",
            "deployment",
            "corrected_minus",
            "wins",
            "losses",
            "delta_pp",
            "lower_pp",
            "upper_pp",
            "peak_delta",
            "peak_lower",
            "peak_upper",
        ),
        comparisons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("pusht-run"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true", help="write clock inputs, then stop")
    action.add_argument("--check", action="store_true", help="check RoboSnip output, then stop")
    action.add_argument(
        "--full", action="store_true", help="run the full protocol instead of smoke"
    )
    parser.add_argument("--choices", type=Path, help="choices.csv from robosnip timing")
    parser.add_argument("--jobs", type=int, default=1, help="parallel CPU workers")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if args.check and not args.choices:
        parser.error("--check requires --choices")
    args.out.mkdir(parents=True, exist_ok=True)
    d = prepare(args.out)
    export_inputs(args.out, d)
    if args.choices:
        check_choices(args.choices, d)
    source = "RoboSnip and independent scan" if args.choices else "independent scan only"
    print("Source of corrections:", source, flush=True)
    timing_summary(args.out, d)
    if args.prepare or args.check:
        return

    out = args.out / ("full" if args.full else "smoke")
    out.mkdir(exist_ok=True)
    packages = [
        "numpy",
        "pyarrow",
        "scikit-learn",
        "scipy",
        "gym-pusht",
        "gymnasium",
        "pymunk",
        "shapely",
    ]
    metadata = dict(
        full=args.full,
        source=source,
        revision=REV,
        parquet_sha256=DIGEST,
        architecture=platform.machine(),
        python=platform.python_version(),
        dependencies={k: version(k) for k in packages},
        corrected_ids_sha256=hashlib.sha256(
            d.frame[d.arms["corrected"]].astype("<i8").tobytes()
        ).hexdigest(),
    )
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    seeds = range(100, 105) if args.full else [17]
    jobs = [
        (policy, arm, seed, args.full)
        for policy in ("bc", "flow")
        for seed in seeds
        for arm in d.arms
    ]
    trials, offline = [], []
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for metrics, results in pool.map(run_job, [d] * len(jobs), jobs):
            offline.append(metrics)
            trials.extend(results)
            delayed = [r[5] for r in results if r[3] == "delayed"]
            print(
                len(offline),
                "/",
                len(jobs),
                *metrics[:3],
                "delayed",
                sum(delayed),
                "/",
                len(delayed),
                flush=True,
            )
    write_csv(
        out / "trials.csv.gz",
        (
            "policy",
            "arm",
            "train_seed",
            "deployment",
            "environment_seed",
            "success",
            "peak",
            "steps",
        ),
        trials,
    )
    write_csv(
        out / "validation.csv",
        (
            "policy",
            "arm",
            "train_seed",
            "validation_mae",
            "clean_mae",
        ),
        offline,
    )
    aggregate(out, offline, trials)
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
