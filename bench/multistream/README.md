# Does reducing observation skew help a policy?

Two streams carry the robot position and the T-shaped object's pose in [PushT](../training/README.md). We swapped which stream arrived faster and varied the rule used to select a pair. **These arrival schedules and packet gaps are synthetic.** The state and command demonstrations come from the public dataset.

**Smaller skew did not increase the observed success rate when applied at both stages.** With faster agent position, success fell from 105 to 92 of 480 trials. With faster object pose, it stayed at 60 of 480. Both uncertainty intervals include zero. The biggest loss came from switching only the inputs served to the existing policy. With faster agent position, successes fell from 105 to 17 of 480 trials.

## How old were the inputs?

At a 10 Hz control rate, one tick is 100 ms. After a common initial reading, the fast stream has a three-packet gap each 29-tick cycle. The slow stream samples on alternate ticks with variable arrival lag. See the [frozen schedules and evaluation plan](PROTOCOL.md).

| Pair rule | Mean fast age | Mean slow age | Mean skew | Over 100 ms skew | Oldest over 220 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Latest | 40.58 ms | 169.42 ms | 144.26 ms | 13,589 | 4,436 |
| Backoff | 102.70 ms | 177.10 ms | 82.10 ms | 0 | 4,804 |
| Window | 177.97 ms | 177.11 ms | 6.81 ms | 0 | 4,804 |
| Exact | 196.66 ms | 196.66 ms | 0 ms | 0 | 5,907 |

These [clock counts](results/clocks.csv) cover all 28,800 scheduled ticks per regime, including ticks after early success. The 220 ms line marks data older than two ticks plus the decision offset. No age cap rejects decisions here.

- **Latest** takes the newest available capture independently per stream. We verified its IDs against the [embodied-sync](https://pypi.org/project/embodied-sync/0.1.3/) online aligner.
- **Backoff** caps each capture at the older of the two latest times plus one tick. It held the previous valid pair on 488 ticks when a single pass failed.
- **Window** asks RoboSnip for a pair within 100 ms. It makes the older capture as recent as possible, then minimizes the gap. It changed 23,404 pairs. Of those, 9,815 already met the bound.
- **Exact** asks RoboSnip for the most recent available matching timestamps. Both RoboSnip rules matched exhaustive pair selection on every scheduled decision.

For example, episode 0 at 520 ms has a fast measurement from 500 ms and a slow one from 400 ms. Both have arrived. Latest and Backoff use the two together. Window uses 400 ms for both. The extra 100 ms of age on the fast stream is the cost of reducing skew from 100 ms to zero.

## Separate learning from deployment

Each cell shows the success rate over five training seeds and 96 paired simulation starts, 480 trials in total. Success requires more than 95% goal coverage within 300 steps. Rows select training inputs and columns select what the policy actually sees online. Bold cells use the same rule at both stages. Clean trains on unmodified simultaneous states. The held observations during evaluation come from the policy's own trajectory.

### Faster agent position

| Training ↓ / deployment → | Latest | Backoff | Window | Exact |
| --- | ---: | ---: | ---: | ---: |
| Latest | **21.88%** | 5.63% | 3.54% | 2.29% |
| Backoff | 27.29% | **18.33%** | 12.29% | 12.92% |
| Window | 30.21% | 24.38% | **19.17%** | 17.71% |
| Exact | 22.29% | 21.04% | 13.33% | **11.88%** |
| Clean | 7.71% | 0.00% | 0.00% | 0.00% |

### Faster object pose

| Training ↓ / deployment → | Latest | Backoff | Window | Exact |
| --- | ---: | ---: | ---: | ---: |
| Latest | **12.50%** | 7.71% | 6.46% | 5.00% |
| Backoff | 9.58% | **12.71%** | 13.54% | 13.54% |
| Window | 10.42% | 10.21% | **12.50%** | 10.21% |
| Exact | 8.75% | 12.92% | 13.75% | **11.88%** |
| Clean | 0.00% | 0.00% | 0.00% | 0.00% |

### Paired changes from Latest at both stages

| Change | Fast agent position | Fast object pose |
| --- | ---: | ---: |
| Window at both stages | -2.71 [-16.88, +10.01] | +0.00 [-10.21, +9.79] |
| Window in training only | +8.33 [-1.04, +17.71] | -2.08 [-11.25, +7.09] |
| Window at deployment only | -18.33 [-27.29, -9.58] | -6.04 [-12.92, +0.62] |
| Backoff at both stages | -3.54 [-13.12, +4.79] | +0.21 [-9.79, +9.80] |
| Exact at both stages | -10.00 [-22.08, +2.29] | -0.62 [-8.12, +6.88] |

Values are percentage points with descriptive 95% intervals from 4,000 paired bootstrap draws over training and simulation seeds. Window at both stages yielded 69 gains and 82 losses with fast agent position and 52 gains and 52 losses with fast object pose. Five training seeds and one simulated task limit precision and generality.

The two rules changed the fast stream's age as well as the gap. In the fast-agent case, switching only deployment from Latest to Window cost 101 former successes and gained 13. Scaling a skew tolerance down without checking how old the inputs become can harm control in this simulation. The training-only increase in that regime has a wide interval. The full comparison gives no clear success advantage over the one-pass baseline.

The Exact rule uses the same pair when the roles swap. All 960 paired records in the clean-trained and exact-trained role-swap checks matched for success, coverage and episode length.

There were 45 model fits and 19,200 closed-loop trials. Each policy is the same small CPU behavioral cloning model as in the [first study](../training/PROTOCOL.md). A clean model is reused across both regimes for each training seed. The relative-coordinate targets depend on the assembled pose. There is no image encoder, hardware command delay or interpolation into future states in this test.

## Reproduce

Keep the [training](../training) and multistream directories side by side. Check the [individual trials](results/trials.csv.gz), [group means](results/summary.csv) and [paired point estimates](results/comparisons.csv) offline with Python 3.10 or later.

```sh
python3 verify.py
```

Install RoboSnip from this checkout. Use [uv](https://docs.astral.sh/uv/) to load isolated dependencies. From this folder, prepare the trace in a new directory. If needed, supply an absolute CLI path with `--robosnip`. The smoke run has two training epochs, different seeds from the full experiment and no statistical interpretation.

```sh
uv run study.py --out demo --prepare
uv run study.py --out demo --jobs 2
python3 verify.py demo/smoke --smoke
```

Run the full study on CPU. Use fewer workers on smaller hosts.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run study.py --out demo --full --jobs 7
python3 verify.py demo/full
```

The full run took 8 minutes 17 seconds with seven CPU workers on the [recorded Linux ARM64 host](results/run.json). Preparation downloads a pinned 1.9 MiB Parquet file. The audit covers 54,638 scheduled decisions per rule including validation rows and the two separate smoke schedules. Every run checks the IDs before training. Clock comparisons are exact for these inputs. Numerical training and simulator outcomes can vary by platform.
