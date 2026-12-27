# Does a different timestamp join find more usable rows?

**If you already use ROS 2 and retain the last synchronized result, keep it.** At the two main budgets below, the Python Jazzy ApproximateTimeSynchronizer covered as many deadlines as the joint search. The useful questions for a converter are whether a **particular original ID** was available and what you give up to replace it.

[Interactive replay](https://sige0002.github.io/robosnip/timing.html) · [Input format](../../docs/timing.md) · [Plan](protocol.md) · [ROS 2 comparison](ROS.md) · [Data by file](comparison.csv) · [Change the limits](sensitivity.csv)

## Measurements

Each entry counts complete ticks with every capture at most 160 ms old. Maximum capture span was 20 ms on DROID and 40 ms on DualArxR5a. Entries may reuse previous images.

| Sample | Ticks | Latest | Back off once | Hold latest | ROS 2 | Joint | Distinct joint sets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DROID pilot | 18,769 | 16,653 | 16,656 | 18,051 | 18,054 | 18,054 | 16,656 |
| DROID additional dates | 57,555 | 51,180 | 51,197 | 55,084 | 55,105 | 55,105 | 51,201 |
| DualArxR5a, four recordings | 27,292 | 2,371 | 6,715 | 11,809 | 12,457 | 12,457 | 1,883 |

* **Latest** takes the newest eligible capture on each stream and filters by span. [embodied-sync at this commit](https://github.com/anicut-ai/embodied-sync/tree/c5ade42a61ab595e55e175f8d80272582f4d8df0) with `MultiStreamAligner.get_latest_policy_frame` and the same filters gave the same counts. That library also offers calibration and live alignment. This comparison measures one configured rule.
* **Back off once** caps the fastest streams at the oldest latest capture plus the span limit. **Hold latest** caches the most recent qualifying Latest set and checks its age at every tick. **ROS 2** retains synchronized output until it expires. [Queue, tie order and sweep details](ROS.md).
* **Joint** chooses the freshest possible oldest capture, then the narrowest span. It can reuse samples. A [short exhaustive search](reference.py) agreed on the optimum age and span. The result is reproducible without this package.
* On additional DROID dates, **3,904 of 3,925** extra ticks over Latest repeated the entire previous set. Only 21 extra ticks remained over Hold latest. On those 3,925 ticks the median worst age increased from 87 to 152 ms to reduce the median span from 22 to 11 ms. [Age costs](costs.csv). With a 100 ms age budget and 20 ms span, Joint added **one** tick over Latest.
* On DualArxR5a, two files never qualified at the main budgets. A clock offset can look like high latency. Among the other 12,457 covered ticks, the joint set repeated entirely 10,574 times. [Paired comparison with ROS 2](ROS.md). Those 12,457 ticks are also reproduced by [Bagframe](https://github.com/sige0002/bagframe) using the same header-age and span limits. Different time definitions produce different counts.

### Which selections are real?

The [raw DROID log](https://droid-dataset.github.io/droid/the-droid-dataset.html) records `policy_start`, estimated capture and a read-end time. We use read end and policy start as lower and upper availability bounds. Our eligible observations come only from rows with actions. Here `ok` checks the recorded camera row, using those bounds and estimated capture. To check video frame identity as well, see [the separate SVO study](../svo/). One pilot clock reversed by 606 ms, three files were unreadable and one had no active actions. One additional file was unreadable and seven had no actions. Every exclusion is in the table.

The Dual replay uses [public T-shirt folding recordings](dual_sample/NOTICE.md) with four camera Headers and one arm-state Header. Sensor log time supplies availability. Command log time is a hypothetical deadline. Here `ok` checks a simulated nearest-capture converter. In both groups `nearest_late` is a **counterfactual** nearest-capture join with an input too late for the cutoff. It cannot measure mistakes made by the data collector. These samples are convenient subsets with correlated observations. No trial count estimates failure prevalence or policy accuracy.

## Reproduce

In a checkout with Python 3.12 run the following. The first pass requests about 1.39 GB in 236 pinned files. Downloading requires explicit `--download`. Each file is checked against its SHA-256. Omit `--download` to repeat from a populated cache.

```sh
python -m pip install '.[droid,mcap]' 'git+https://github.com/anicut-ai/embodied-sync.git@c5ade42a61ab595e55e175f8d80272582f4d8df0'
python bench/timing/compare.py cache --download --embodied-sync --sweep --out repeat
for f in comparison costs sensitivity
do
  diff -u "bench/timing/$f.csv" "repeat/$f.csv"
done
python bench/timing/demo.py --extract cache/dual/251110_173213.mcap example-csv
python bench/timing/demo.py example.html
```

The 200-tick demo preserves valid Latest choices, so its row IDs can differ from an unconstrained reoptimization. The [ROS reproduction](ROS.md) uses an optional ROS installation or Docker. For learning outcomes see [17,920 single-stream trials](../training/) and [19,200 two-stream trials](../multistream/). Those studies use synthetic timing in PushT.
