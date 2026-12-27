# How much does joint selection add over ROS 2?

**At the main age and skew limits, ROS 2 covered every decision that RoboSnip could cover on these recordings.** The ROS baseline holds the last synchronized output until its oldest sample expires. This follow-up tests the Python [ApproximateTimeSynchronizer](https://github.com/ros2/message_filters/blob/4.11.18/src/message_filters/__init__.py) on the same clocks as the [timing study](protocol.md).

| Recording | Ticks | Latest | Hold latest | ROS 2 | Joint | Different IDs from ROS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DROID pilot | 18,769 | 16,653 | 18,051 | 18,054 | 18,054 | 0 |
| DROID holdout | 57,555 | 51,180 | 55,084 | 55,105 | 55,105 | 1 |
| Dual 251107_094727 | 7,243 | 0 | 0 | 0 | 0 | — |
| Dual 251110_114131 | 6,458 | 1,042 | 6,163 | 6,458 | 6,458 | 598 |
| Dual 251110_173213 (pilot) | 6,076 | 1,329 | 5,646 | 5,999 | 5,999 | 1,276 |
| Dual 260130_095315 | 7,515 | 0 | 0 | 0 | 0 | — |

All methods require the oldest capture to be at most 160 ms old. Cameras must span at most 20 ms on DROID. The four cameras and arm state must span at most 40 ms on DualArxR5a. The last column counts ticks where both methods have a complete result and at least one input ID differs.

* On the **DROID holdout**, 3,904 of 3,925 ticks added over Latest repeat the entire preceding joint selection. A simple hold covers all but 21 of the joint results and agrees on every ID it supplies. Compared with ROS, the only differing bundle improved the oldest age by 16 ms and widened the span by 1 ms.
* Across the four **Dual** files, the two methods chose the same camera IDs on 12,454 of 12,457 covered ticks. Joint selection made the oldest capture newer on three ticks. Its mean span was 0.151 ms narrower, with an arm reading 1.490 ms older on average. Arm readings were older on 1,864 ticks and newer on ten. These are paired differences on the same 12,457 ticks.
* **Reuse** accounts for much of this coverage. The 12,457 covered Dual ticks used just 1,883 distinct joint bundles. Of the 10,086 ticks added over Latest, 9,922 repeated the preceding bundle. A high tick count alone tells little about how much new information reached the policy.

The [full sweep](ros.csv) varies age and span. At 160 ms age and 80 ms span on Dual, ROS covered 10,608 ticks and Joint covered 12,529. Latest also covered 12,529. At 100 ms age and 40 ms span the counts were 5,244 for ROS, 5,246 for Joint and 1,576 for Latest. The two files with no covered ticks at the main settings stayed unresolved across the sweep. A clock offset can look like a long delay.

## What counts as ready?

* Read only the episodes labeled `checked` in [comparison.csv](comparison.csv), reset between files, verify source hashes and check each file's Latest and Joint counts against [sensitivity.csv](sensitivity.csv).
* DROID uses the logged camera capture estimate and the policy start of that observation as the guaranteed availability time. Decisions use policy starts. Omit `skip_action` rows and their observations. Dual uses sensor Header stamps for capture, sensor log times for availability and command log times as hypothetical decision deadlines. These times cannot establish what a physical policy saw.
* Latest takes the newest received capture independently per stream and checks the span. Hold latest remembers the last complete Latest bundle that passed the span test. Joint uses RoboSnip with the span limit, allowing sample reuse and optimizing valid rows too. It maximizes the oldest capture, then minimizes the span. All three use zero lead.
* ROS receives each sample at its availability time. A fresh filter per file and span has a queue of 100 per stream. Jazzy tests `span < slop`, so we set slop to the limit plus 1 ns and check the integer conversion. A callback consumes its matched inputs. We retain the most recent callback through each tick, including an emission exactly at the tick. All four methods reject expired bundles at the tick, using the same inclusive age limit.
* Tied arrivals enter ROS in ascending stream name order, then by string sample ID. [The tie check](ros_reversed.csv) reverses the stream order for the main budgets and the synthetic cases. All simultaneous arrivals are processed before the tick. Equal capture times in RoboSnip favor earlier availability, then lexical ID.

Reversing the arrival ties left all reported metrics unchanged on the recorded main cases. It affected the synthetic arm case. With two simultaneous cameras, 5 ms lag and no drops, sending state first raised the number of exact ROS and Joint ID matches from 5 to 1,000. Processing the camera pair first had allowed ROS to match it with the preceding state before the simultaneous state arrived.

The comparison measures timestamp selection with idealized delivery. It excludes transport, executor scheduling, inference cost and payload correctness. Existing ROS users can retain a synchronized callback and check its age. RoboSnip also audits a converter's original IDs, exposes unknown arrival bounds and reports which streams lose freshness.

## A controlled case where reuse matters

We generated two 20 Hz cameras over ten seconds. A captures at 50i ms and B at 50i plus 0 or 20 ms. B drops zero, one or three consecutive samples starting at index 4 of each ten. Decisions are at 5 + 10j ms for j from 0 through 999. Each row below uses a 40 ms span limit and 160 ms age limit. These clocks are synthetic and were explored after the real comparison.

| Input schedule | Phase | Drops per ten | Hold latest | ROS 2 | Joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cameras only | 0 ms | 3 | 920 | 920 | 920 |
| Cameras only | 20 ms | 3 | 918 | 878 | 918 |
| Buffered cameras plus state | 0 ms | 3 | 0 | 815 | 815 |
| Buffered cameras plus state | 20 ms | 0 | 0 | 993 | 993 |
| Buffered cameras plus state | 20 ms | 1 | 0 | 973 | 993 |
| Buffered cameras plus state | 20 ms | 3 | 0 | 773 | 813 |

In `pair`, both cameras arrive after 5 ms. The `arm` schedule adds 100 Hz state at 10i ms with the same lag. In `buffered`, the cameras arrive after 55 ms and state after 5 ms. The independently latest state is then always too new relative to the cameras. The CSV includes all 18 combinations and three age limits.

With a 20 ms phase offset and three dropped images, at 315 ms ROS still holds camera captures 150 and 170 ms. The first is 165 ms old. Joint can reuse the 170 ms image with a capture at 200 ms, keeping the oldest age at 145 ms and the span at 30 ms. This accounts for two extra ticks per gap. In the buffered case Joint also chose a wider span on 356 of 773 shared ticks. The example demonstrates a trade-off in the timing rules. It does not predict task success.

## Reproduce

Install the checkout with `python -m pip install '.[droid,mcap]'` from the repository root, then change to `bench/timing`. The recorded run used Linux ARM64, Python 3.12.12, h5py 3.16.0 and mcap 1.7.0. The [worker](ros_filter.py) ran in ROS 2 Jazzy with Python 3.12.3, `ros-jazzy-message-filters` version `4.11.18-1noble.20261213.012724` and `ros-jazzy-rclpy` version `7.1.13-1noble.20261213.000329`. The worker receives the span and stream count, followed by integer stream indices and capture times in delivery order. The full sweep took 83 seconds on this host with the sources and container cached.

```sh
docker pull ros@sha256:87607f86c5b50042f4f0c966554e0e0b8ebf31b95834b7fd37855a81995be363
python ros_compare.py --synthetic-only --out demo.csv
```

Populate the cache once with the pinned recordings, about 1.39 GB in 236 files. Skip the first command if the timing study already populated it. Use new output paths.

```sh
python compare.py cache --download --sweep --out baseline
python ros_compare.py cache --sweep --out repeat.csv
python ros_compare.py cache --reverse-ties --out reverse.csv
diff -u ros.csv repeat.csv
diff -u ros_reversed.csv reverse.csv
```

The script uses the local image with networking disabled. To run the worker in a sourced ROS 2 installation, add `--ros-python /usr/bin/python3`. Changing ROS versions can change tie handling.

In the CSV, `unique_joint` counts distinct full ID tuples within each file, summed over files. `extra_repeat` counts joint successes where Latest failed and every ID repeats the previous tick. `changed_valid` counts valid Latest bundles changed by Joint. `hold_same_ids` compares Hold latest to Joint. All other agreement and age comparisons use the intersection of ROS and Joint. Gains subtract Joint from ROS for oldest age and span. Costs subtract ROS from Joint for per-sample age, averaged over all shared camera samples or state samples. Empty means no observations for that metric.
