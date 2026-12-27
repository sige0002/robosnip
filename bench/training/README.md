# What if a policy trains on observations it could never receive in time?

When we paired commands with the next observation in PushT, the offline prediction error fell from 4.84 to 1.46. The model then succeeded in only **one of 640 fresh trials and none of 640 delayed trials**. We repeated the experiment with seven timestamp rules, two policies and 17,920 closed-loop simulation trials in total.

**The original demonstrations are the starting point. All arrival times and observation offsets are synthetic.** This experiment uses positions and object geometry. A camera, physical robot and GPU are unnecessary.

## Results

In the [predefined primary comparison](PROTOCOL.md), delayed deployment with deterministic behavioral cloning (BC), selecting the freshest available observation improved success from **44 to 225 of 640** paired trials (+28.28 pp [+18.59, +37.03]). The correction gained 204 trials and lost 23. Last arrival reached **243 of 640**. A more recent capture does not guarantee a better policy.

| Training observation | BC fresh | BC delayed | Flow fresh | Flow delayed |
| --- | ---: | ---: | ---: | ---: |
| Original pair | 29.53% | 14.38% | 15.16% | 8.28% |
| One frame ahead | 0.16% | 0.00% | 0.00% | 0.00% |
| Injected bursts | 9.69% | 6.88% | 2.97% | 1.56% |
| Bursts shifted back one frame | 37.50% | 31.41% | 17.19% | 14.69% |
| One frame behind | 14.53% | 18.59% | 6.72% | 9.22% |
| Last arrival | 46.72% | 37.97% | 23.59% | 14.06% |
| Freshest capture available | 36.88% | 35.16% | 18.44% | 13.91% |

Each cell uses five training seeds and the same 128 simulator starts. Success requires greater than 95% goal coverage within 300 steps. The two models predict eight position targets and execute two before replanning. Fresh deployment sees the current state. Delayed deployment supplies the freshest observation received by a known cutoff, with intermittent one-frame delays.

### What the controls tell us

- **Offline loss can mislead.** On held-out BC examples, the mean absolute first-action error was 1.46 coordinate units per axis for one-frame-ahead inputs versus 4.84 for original pairs. With the original inputs at evaluation, that future-trained model scored 6.58. Check the [validation rows](results/validation.csv).
- **A fixed shift leaves unavailable observations.** A one-frame correction left 9,314 of 25,238 selections unavailable at the cutoff, down from 20,392 injected errors. The BC success difference for the freshest-available rule versus the fixed shift was +3.75 pp [-8.75, +16.72].
- **A simple arrival baseline is competitive.** Last arrival used available observations throughout. It selected an older capture in 1,459 cases when messages arrived out of order. The corresponding BC success difference was -2.81 pp [-13.91, +7.50]. A direct scan for maximum capture time among eligible samples agreed with RoboSnip on all 25,238 selections. The evidence supports a timing audit. It does not establish a success-rate advantage over fixed shifts or ordering by arrival.
- **The effect depends on the policy.** For the small flow-matching model, the delayed success difference versus raw bursts was +12.34 pp [+8.44, +16.25]. These simulations do not establish a ranking for other tasks, clocks, policies or hardware.

Differences are percentage points (pp) with descriptive 95% intervals from 4,000 paired bootstrap draws over both training seeds and simulator starts. Five training seeds limit precision. Related trials share models and initial states. See the [timing counts](results/timing.csv), [success and peak coverage](results/summary.csv), [all comparisons](results/comparisons.csv) and [individual trials](results/trials.csv.gz).

## Reproduce

From this directory, check the published trial counts, rates, coverage, validation averages and paired point estimates offline using Python 3.10 or later.

```sh
python3 check_results.py
```

For a new run, install RoboSnip from this checkout and use [uv](https://docs.astral.sh/uv/). The benchmark declares separate dependencies inside its scripts. Use a fresh output folder. Preparation downloads a pinned 1.9 MiB [LeRobot PushT keypoint file](https://huggingface.co/datasets/lerobot/pusht_keypoints/tree/ace8c161a68bc025c21a5f29f85b86a9a2c5e64b) and checks the SHA-256 digest.

```sh
uv run pusht.py --out demo --prepare
robosnip timing demo/selections.csv --observations demo/observations.csv --out demo/plan
uv run pusht.py --out demo --choices demo/plan/choices.csv --check
uv run pusht.py --out demo --choices demo/plan/choices.csv --jobs 2
```

The last command is a smoke test with two training epochs and two simulator starts. The full CPU experiment took 11 minutes 32 seconds with seven workers on the recorded Linux ARM64 host. Reduce the worker count on smaller machines. Optimizer and physics trajectories can differ across numerical libraries and platforms. The [recorded environment](results/run.json) includes the source and corrected observation digest.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run pusht.py --out demo --choices demo/plan/choices.csv --full --jobs 7
python3 check_results.py demo/full
```

The script validates each input selection and each proposed ID against an independent scan, then trains with those proposed IDs. Without `--choices` it runs the independent reference alone. The 25,238 decisions include 22,517 training and 2,721 validation rows. Each label sequence stays in its own episode. All arms target the same world coordinates. The networks learn offsets relative to the selected pose, so changing that pose also changes the normalized targets. Validation errors use the first action transformed back to world coordinates.

## Source check

An optional check downloads Stanford's [original archive](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip) (30 MiB). Pass `--archive pusht.zip` to use a local copy.

```sh
uv run check_source.py demo/pusht-keypoints.parquet
```

All 206 episode boundaries and 25,650 agent positions and actions matched the original data exactly. The T poses reconstructed from keypoints also agreed within floating-point tolerance. The [collector](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/demo_pusht.py#L78-L102) saves observations before applying the command. This pinned Parquet has 412 rows with `next.done` and zero with `next.success` set. We use episode IDs for boundaries and the live [Gym PushT termination rule](https://github.com/huggingface/gym-pusht/blob/e49cf07fd32ad6e69443af2921dd8343b0f9ad7d/gym_pusht/envs/pusht.py#L244-L267) for task outcomes.
