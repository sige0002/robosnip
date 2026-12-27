# Was a training input ready when the policy needed it?

A camera exposes at 90 ms, its image arrives at 105 ms, and a policy reads its inputs at 100 ms. Nearest capture and a backward timestamp join can both select this image. A deployed policy cannot use it at 100 ms. Keep the capture, arrival and decision timestamps when you record or convert data.

[Inspect a four-camera replay](https://sige0002.github.io/robosnip/timing.html) · [Read the measurements](../bench/timing/) · [Check the simulation](../bench/training/)

## Try the recorded example offline

From a checkout, install `python -m pip install .` and run

```sh
S=bench/timing/dual_sample
robosnip timing "$S/selections.csv" --observations "$S/observations.csv" \
  --max-age-ms 160 --max-skew-ms 40 --keep-valid --out plan
```

Open `plan/index.html` locally. This [timestamp sample](../bench/timing/dual_sample/) uses 200 logged commands as hypothetical deadlines. Choosing the latest available capture independently on each stream satisfies the limits at 49 ticks. Keeping those rows and finding earlier compatible inputs yields 144 more. A simple cache that holds the last valid set also covers 193 ticks. Five ticks lack inputs and two miss the joint limit. The arm stream loses up to about 60 ms of freshness.

Those 193 ticks contain only **51 distinct sets** of IDs. The complete proposal repeats the previous tick on 122 occasions. `hold_fits` checks a cheap alternative that holds the last independent set within the skew limit until it gets too old. `first_use` counts each distinct complete set once per episode, while `repeated_proposal` compares adjacent ticks. Compare age, distinct information and downstream behavior before changing a pipeline.

The inspector works offline. Its age control previews feasibility at different age limits while holding lead and allowed span constant. It cannot recompute your assignments. Run the command again to export a different plan. These budgets illustrate the trade-off. Measure your own data and test the deployed policy before using any replacement.

## Log the two tables

CSV and Parquet are supported. Use integer nanoseconds on a common, calibrated clock. For each inference tick, log the time when inputs are frozen. If this varies by stream, use the earliest common cutoff as a conservative bound or split the audit. A command or actuator timestamp alone cannot establish when inference began.

`selections.csv` records what a training row actually references. Give a blank ID for a missing input. Include every expected stream at least once per episode.

```csv
episode_index,frame_index,decision_ns,stream,sample_id
0,0,100000000,wrist,img2
0,0,100000000,arm,j1
```

`observations.csv` records source samples, including ones the conversion skipped. Log availability at the consumer after the preprocessing that the policy needs.

```csv
episode_index,stream,sample_id,capture_ns,available_ns
0,wrist,img1,68000000,82000000
0,wrist,img2,90000000,105000000
0,arm,j1,71000000,73000000
```

```sh
robosnip timing selections.csv --observations observations.csv \
  --max-age-ms 40 --max-skew-ms 10 --out plan-wrist
```

The original wrist image arrived 5 ms late. The proposed pair `img1` and `j1` is 32 ms old at worst, with 3 ms between captures. To reserve 5 ms for preprocessing or transfer, add `--lead-ms 5` if the availability times precede that work. Do not count the same delay twice.

* Use nonnegative 64-bit integer times and indices. Each `(episode_index, frame_index)` needs one consistent decision time, and at most one choice per stream. An ID must uniquely identify a source within its episode and stream. Read IDs as strings to preserve leading zeros.
* If only a range is known, add `not_before_ns` for the earliest possible arrival and set `available_ns` to the latest guaranteed arrival. With no lower bound column, a supplied availability is treated as exact. Leave `available_ns` blank for an unknown upper bound. An observation definitely arrived late if its earliest possible arrival is after the cutoff. An interval straddling the cutoff is unknown.
* Alternatively add capture and arrival columns to the selections and omit `--observations`. Only observations referenced by a row can then be proposed. Repeated references must agree. Never reconstruct availability from video PTS, a nominal frame rate or the episode index alone.
* Split at episode boundaries, resets and clock changes. A backward decision time in frame order or an impossible arrival interval on any involved stream blocks the whole episode. The absence of a detected contradiction cannot establish clock calibration.

## Use the output

| File | What to do |
| --- | --- |
| `rows.csv` | Filter by `episode_index`, `frame_index` and `status`. Inspect `flags` and `proposal`. A complete proposal covers every required stream. `minimum_age_ns` is the smallest possible worst age at that cutoff and span, even when it exceeds your age limit. |
| `choices.csv` | Join `suggested_id` to the source using episode and stream. Compare the original ID and `latest_id`. `extra_age_ns` measures how much older the proposed sample is than the freshest available one. Empty suggestions mean the entire tick is unresolved. |
| `summary.json` | Read the row counts, clock jumps and per-stream age costs over complete suggestions. The 95th percentile uses nearest rank. |
| `index.html` | Review individual ticks and inspect which sensor lost freshness. The report embeds timing information and stream names. Treat it as private when working with private data. |

The command writes to a new directory. Add `--strict` in CI to return 3 if any **original** row has a violation, unknown timing or conflicting clocks, even if a replacement exists. A malformed trace returns 2. Use `--no-html` for large traces. The analysis is in memory. Process separate episodes independently if necessary.

To keep original rows that already satisfy all bounds, add `--keep-valid`. Otherwise the solver also optimizes valid rows. It leaves action IDs and timestamps alone, permits frame reuse, and never crosses episodes or fills a missing stream with synthetic data. Ordering, interpolation and future sequence consistency across ticks are outside the objective. Review source identities and evaluate a separate training copy before changing a pipeline.

## Python

```python
from pathlib import Path
from robosnip.timing import audit_timing, read_trace

selections, observations, metadata = read_trace(Path("selections.csv"), Path("observations.csv"))
report = audit_timing(
    selections,
    observations,
    max_age_ns=40_000_000,
    max_skew_ns=10_000_000,
    keep_valid=True,
)
for choice in report.choices:
    if choice["suggested_id"] is not None:
        key = (choice["episode_index"], choice["stream"], choice["suggested_id"])
        print(choice["frame_index"], key)
```

Use `Selection` and `Observation` directly when instrumenting a converter. See the [training experiment](../bench/training/) for a full run through policy training and closed-loop evaluation. To check whether a raw DROID row refers to the correct source image, [join the SVO first](svo.md) and supply the resulting `training.csv` to `robosnip timing`.

## Native readers

**DROID**. Install `python -m pip install '.[droid]'`. Run `robosnip timing trajectory.h5 --max-age-ms 160 --max-skew-ms 20 --out droid-plan` on one raw trajectory. The [collection loop](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/trajectory_utils/misc.py#L72-L109) provides a policy start timestamp. The [ZED reader](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/camera_utils/camera_readers/zed_camera.py#L180-L209) estimates capture. It stamps `read_end` after grab, before returning pixels. We bound arrival between that timestamp and policy start, at millisecond resolution. Only rows without `skip_action` supply camera choices and candidates. IDs are zero-based raw HDF5 row numbers. The audit covers camera timing. It does not verify SVO pixel identity, state timing, or the actual decisions of a teleoperator.

**ROS 2 MCAP**. Install `python -m pip install '.[mcap]'`. Use a single episode, CDR messages with a [supported Header](../src/robosnip/timing/mcap.py) on sensor topics, and one timestamp domain. The reader only parses the Header for timing. It rejects zero or negative capture stamps. Sensor IDs are zero-based topic ordinals in file order. Tick order follows the recording, so a backward tick blocks all suggestions.

```sh
robosnip timing recording.mcap --ticks io_teleop/joint_cmd \
  --stream /camera_high/color/image_raw/compressed \
  --stream /camera_low/color/image_raw/compressed \
  --stream io_teleop/joint_states --reference latest \
  --max-age-ms 160 --max-skew-ms 40 --out replay
```

This is a **hypothetical conversion**. Tick log time is the deadline. Sensor log time stands in for availability and Header time for capture. Equal timestamps are inclusive even if a sensor was written later in the file. Use a positive lead to exclude ties. `--reference latest` models the newest capture logged by the deadline. `--reference nearest` searches both directions by Header, preferring the earlier capture on a tie. These are simulated source selections. To measure an actual pipeline, use the two tables with its real IDs and timing.

## Choosing a rule

Without a skew limit, the default uses each stream's latest eligible capture. With a limit, the solver finds the combination with the freshest oldest capture, then the narrowest span, then the freshest per-stream readings inside that interval. Equal captures prefer earlier guaranteed arrival, then lexicographic ID. `--max-age-ms` measures from decision time, including any lead. All limits are inclusive.

A tighter span can make a fast signal stale. In [19,200 two-stream trials](../bench/multistream/), one policy trained on independently fresh inputs went from 105/480 to 17/480 successes when only its runtime selector changed. Use this tool to test the match between training and execution. It cannot prescribe the best delay for a robot.
