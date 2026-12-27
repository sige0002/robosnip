# RoboSnip

**Check which camera frame went with each robot action.**

[**Compare DROID frames**](https://sige0002.github.io/robosnip/svo.html#25) · [Inspect LeRobot](https://sige0002.github.io/robosnip/) · [Replay four cameras](https://sige0002.github.io/robosnip/timing.html) · [日本語](docs/ja.md)

One DROID recording has **193 robot rows and 193 frames**. Matching them by position gets **zero** image timestamps right. The image for row 25 is frame 26. That one-frame difference is 200 ms. In another recording, 331 same-index images started reading **after** the policy decision began.

[![Clock comparison at HDF5 row 25. Frame 25 is 200 ms early. Frame 26 has the recorded timestamp.](docs/svo.png)](https://sige0002.github.io/robosnip/svo.html#25)

Images from [DROID, Khazatsky et al.](https://arxiv.org/abs/2403.12945), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), extracted and reduced for comparison. These shifts occurred in two pilot camera files. The next **104 files had no confirmed shifts**. [Read the controls](bench/svo/).

| What you have | What to run | What you get |
| --- | --- | --- |
| Raw DROID SVO and HDF5 | [`svo` and `take`](docs/svo.md) | Matched rows, video with its clock, or both eyes and robot values at a requested time |
| Several cameras and actions for training | [`windows` and `DroidClips`](docs/windows.md) | Shared rows on a time grid, RGB arrays and every command between images |
| A LeRobot v3 conversion | [`audit` and `review`](#verify-a-correction-before-using-it) | Out-of-bounds references and candidate fixes checked against original pixels |
| Training input IDs and observation times | [`timing`](docs/timing.md) | Rows using late or unknown inputs, replacement IDs and the age cost per sensor |
| A failure to share | [`clip`](#send-a-two-second-reproduction) | A self-contained replay you can open offline |

## Get a DROID sample at ten seconds

```sh
python -m pip install 'robosnip[droid] @ git+https://github.com/sige0002/robosnip.git'
robosnip take EPISODE --at-ms 10000 --within-ms 5 --out snapshot
robosnip svo EPISODE --out checked --pixels --preview
```

Use an episode with `trajectory.h5` and `recordings/SVO/*.svo` or [download the 9.8 MB example](docs/svo.md#run-a-98-mb-example). There the first command returns robot row 91 at 9.999 s and camera frame 92. It refuses a skipped or unresolved action. Open `checked/index.html` to see both frame choices.

The reader supports the observed legacy DROID `-11` HEVC layout. It copies raw stereo without re-encoding. `--pixels` verifies every decoded YUV sample. Use the SDK for rectification or depth. The new timestamps belong to the new MP4. We have no such verification for a separately distributed MP4.

### Need eight frames at 4 Hz?

On the [public release](bench/svo/#how-often-is-the-expected-filename-absent), 209,481 of 220,770 standard single-eye MP4s lack the timestamp JSON expected by the reader. We tested a separate 128-camera sample with those missing files. The median source recording spanned **4.24 times** its released video clock. Frame counts matched in every case.

```sh
robosnip take example --image 16787047:121 --step-ms 250 --count 8 --within-ms 50 --out clip
```

This [offline clip](docs/svo.md#sample-a-clip-on-the-image-clock) uses actual IMAGE times and returns the matching actions. On 24,356 shared starts with a 50 ms tolerance, the exported clock met the time grid on 24,285. The HDF5 prefix met it on 24,198. At 40 ms and 60 ms the counts tied. If you already have a verified image mapping and HDF5 clock, keep them. [See the five-way comparison and assumptions](bench/svo/#eight-images-at-4-hz).

## Which rows should all three cameras use?

[**Switch between real clips**](https://sige0002.github.io/robosnip/windows.html) or [try a CSV with two clocks](docs/windows.md). On 32 DROID recordings, 4,069 of 4,959 starts met the 4 Hz grid within 50 ms on all three cameras and the action clock. Choosing by action time alone kept 2,858. A simple best-of-four rule tied RoboSnip. At 51 ms the gain over action time fell to 40 starts. [See the tolerance sweep and pixel checks](bench/svo/windows.md).

```python
from robosnip.svo import DroidClips

clips = DroidClips("EPISODE", count=8, step_ms=250, within_ms=50)
for clip in clips:
    print(clip["rows"], clip["rgb"][clips.cameras[0]].shape)
```

This reads the raw episode directly. Use `clips.between(i)` for intervening robot commands or pass `clips` to a PyTorch DataLoader. To save only the row and frame IDs, run `robosnip windows EPISODE --out plan.json`. The grid measures cadence relative to each stream's first selected time. It cannot detect a constant lag.

## Could the policy have seen those inputs?

[Inspect a four-camera trace](https://sige0002.github.io/robosnip/timing.html) or [check your own CSV, Parquet, raw DROID or ROS 2 MCAP](docs/timing.md). The offline report separates capture, arrival and decision time. It shows the original IDs, unknown timing, alternative sets and how much older each stream gets.

At the main budgets [ROS 2 covered as many ticks](bench/timing/ROS.md) as the joint search. A simple cache came close. Replaying the wrong inputs can matter even if validation loss looks good. In a [PushT experiment with synthetic timing](bench/training/), training with one-frame-ahead inputs reduced first-action error from 4.84 to 1.46, then achieved 0/640 successes with delayed observations. [Changing only runtime selection](bench/multistream/) hurt one policy too. Evaluate the whole pipeline before changing the join.

## Inspect a LeRobot migration

[Open the browser inspector](https://sige0002.github.io/robosnip/) · [Verify private recordings offline](#repair-a-private-migration-offline) · [Scope and measurements](docs/browser.md)

Paste a public Hugging Face dataset ID, choose a local folder or open an `audit.json`. **Try wash_pan** runs a real scan of the pinned recording. The 63 saved findings are available immediately. Local folder data stays on the device.

[![RoboSnip shows a 1,100-frame overrun, the same unclaimed prefix in the next MP4 and independent RGB comparison evidence.](docs/inspector.png)](https://sige0002.github.io/robosnip/)

In [Mobile ALOHA](https://huggingface.co/datasets/lerobot/aloha_mobile_wash_pan/tree/2d7d8593d81eeec29f5785f21e0a8c92bc78bcc0), episode 48 requests 1,100 frames starting exactly where the overhead video ends. The next MP4 starts with 1,100 unclaimed frames. RoboSnip compared them with the original v2.1 recording, matched **all 1,100 RGB frames** and exported a corrected episode table. The neighboring trials are the same length. Both matched **0 of 1,100**.

## Testing all 63 candidate corrections

On these [13 datasets with known boundary problems](docs/evidence.md#all-13-recordings), a short duration check found the same **63** assignments in 27,318. Guessing the start of the next MP4 also selected the right file and length in all 63 cases. That rule is cheaper when all you want is a list of likely overruns.

RoboSnip checked the guesses against the original v2.1 camera recordings, matched **24,491 / 24,491 RGB frames**, wrote separate Parquet corrections and repeated the comparisons from fresh reads. The proposed metadata left **zero** reported interval violations. In 56 cases we could try another episode of exactly the same length from the same camera. **0 / 56** alternative episodes matched in full. Seven had no eligible alternative.

These datasets were selected for known failures. This result cannot estimate their prevalence or establish correct labels. A full pixel check takes more data. The 13 header scans used 6.12 MB together, while comparing every proposal and then reviewing it used about **2.49 GB**. See [every comparison](bench/review-summary.csv), [wrong-episode controls](bench/same-length.csv) and [the duration control](bench/movie-end.csv).

## Header audit costs

Run the initial check on a public Hub revision or a local folder. On the Hub it reads metadata and small video ranges, leaving the training tables untouched. No GPU, PyTorch or robot required.

| Measured on 13 public datasets with reported boundary problems | Findings | Accepted response data | Requests |
| --- | ---: | ---: | ---: |
| Previous PyAV reader | 63 | 74.11 MB | 349 |
| **RoboSnip with sparse MP4 reads** | **63** | **6.12 MB** | 602 |

The browser scanner confirmed the same 63 findings with 8.75 MB in 587 fetches. It reads whole episode metadata shards and supports a narrower range of MP4 layouts. Use the CLI for pixel comparison and corrections.

Both Python readers checked 27,318 camera assignments across 11,527 episodes. **All 13 audits fit a 2 MiB budget per dataset** with the new reader. One fit with PyAV. The extra requests can cost time.

We also ran [lerobot-dataset-lint's V001 and V002 checks](docs/headers.md#independent-metadata-checks). They reported zero problems. The files exist and the durations declared in the episode tables look right. Reading the MP4 sample counts exposes the overruns.

The browser and Python now handle **all 43 videos on six additional community datasets**. Previously 26 required PyAV, including recordings with audio or frames stored out of presentation order. Both tools flagged the same two short camera intervals and proposed no replacements. [LeRobot’s streaming index](docs/headers.md#checking-presentation-times-against-lerobot) independently confirmed the frame grid for all 1,190,920 samples.

**Across all 19 datasets**, Python accepted 10.52 MB in 905 requests with sparse reads and 95.44 MB in 459 requests with PyAV. Each sparse audit fit within 2 MiB.

[Measurements and pinned datasets](docs/headers.md) · [Recovery evidence](docs/evidence.md) · [Download the offline replay demo](https://github.com/sige0002/robosnip/raw/main/docs/demo.zip) · [Inputs and limits](docs/format.md)

## Catch the broken reference

With [uv](https://docs.astral.sh/uv/), try the pinned ALOHA case with a 1 MiB response budget.

```sh
uvx --from git+https://github.com/sige0002/robosnip.git robosnip audit \
  lerobot/aloha_mobile_wash_pan \
  --revision 2d7d8593d81eeec29f5785f21e0a8c92bc78bcc0 --max-mib 1
```

```text
Hub 143,533 payload bytes in 25 requests including any comparisons
Flagged 1/50 episodes across 4 videos. 1 finding, 1 possible rollover. See audit.json
  episode 48 videos/observation.images.cam_high/chunk-000/file-000.mp4 [52800, 53900) of 52800 · past_end
```

Use `audit.json` to locate the episode, camera, file and proposed alternative. `excluded_episodes` lists issues for review. `within_header_bounds` covers only the selected views and the checks performed. Add `--strict` in CI to exit 3 on findings. Use `--headers pyav` if request count matters more than payload size.

## Verify a correction before using it

When a corresponding v2.1 snapshot exists in the same public repository, compare **every frame** before exporting any changes. After installation, the audit and the independent review below each read roughly 25 MB. Use a new output path for each run.

```sh
python -m pip install git+https://github.com/sige0002/robosnip.git

robosnip audit lerobot/aloha_mobile_wash_pan \
  --revision 2d7d8593d81eeec29f5785f21e0a8c92bc78bcc0 \
  --compare-v2 bf9e5e928327b4b99f425eca0b3fe13bf078627d \
  --out compared.json --overlay proposed

robosnip review lerobot/aloha_mobile_wash_pan proposed --out reviewed.json
```

```text
Verified 1 change across 1,100 RGB frames. Findings across all cameras 1 -> 0. See reviewed.json
```

`proposed/` contains only the changed Parquet table and a manifest. Another reviewer can run the last command to fetch both pins, repeat the pixel comparison, rebuild the proposed file byte for byte and audit every camera with the change in memory. The original stays untouched. A single mismatched frame disqualifies that correction.

[Five recovery checks](docs/evidence.md#five-additional-datasets) cover 13 assignments and 2,687 frames in total, including this ALOHA case. See [how to review an overlay](docs/evidence.md#review-a-proposed-overlay) before testing a separate working copy.

## Repair a private migration offline

If you still have the original v2.1 recording, use two local roots and a new output directory. No Hub account, upload, commit ID or network access is needed. Keep both input trees immutable during the check.

```sh
robosnip audit ./recording-v3 --local-v2 ./original-v2 --overlay proposed --out audit.json
robosnip review ./recording-v3 proposed --local-v2 ./original-v2 --out reviewed.json
```

Both paths come from the caller. A missing path fails locally. A correction is proposed only when **every decoded RGB frame** in a candidate prefix matches the original episode on that camera. The reviewer must supply both roots. Review recomputes RGB evidence and the replacement tables, checks the files in the overlay and repeats all-camera boundary checks in memory. Neither command installs the proposal.

The separate local manifest stores no absolute paths. It records SHA-256 fingerprints for both info files, the original and proposed episode tables, and the sequence of decoded RGB frames with dimensions. Even if both video copies change in the same way, an old proposal will fail review. Coverage is limited to the selected evidence. Store the proposal with a trusted copy of the manifest. The manifest is unsigned.

### Optional ingest checks

```sh
robosnip audit ./recording-v3 --clock-ms 1 --check-layout --strict --out ingest.json
```

- `--clock-ms 1` flags an endpoint farther than 1 ms from the nearest nominal frame time, in addition to the usual quarter-frame check. This tests metadata against the declared FPS. It cannot establish which frames your decoder will choose.
- `--check-layout` checks for reversals in episode order across video files and probes the next sequential metadata shard after the declared count. An extra shard is a metadata error. Enable this only if your writer stores episodes in ascending order. A deliberately reordered dataset can be valid.
- These Python and CLI checks are opt-in. Repeat them on `review` if required. An overlap report names an example partner so you can investigate both assignments. A flagged pair may contain one correct episode.

On two public datasets, a short duration check also found all four overruns. The [stronger comparison](docs/evidence.md#independent-boundary-controls) covers where a header check suffices, what can be reconstructed, and what a successful review leaves untested.

## Send a two-second reproduction

```sh
robosnip clip lerobot/svla_so101_pickplace --episode 15 --at 95 --out issue.html
```

Open `issue.html` offline. The selected frame opens first, with all cameras, the matching command, state and global row. Step with the arrow keys, change the plotted channels or copy a Markdown note with times, hashes and a pinned replay command. The recipient needs a browser. Everything stays on your machine unless you share the file.

![RoboSnip offline demo showing two synthetic views of a block slipping from the gripper at frame 43 and a divergence between action and state.](docs/preview.png)

Extract `demo.html` from the ZIP to review a synthetic example without Python. Reproduce it with `robosnip demo`. For your own LeRobot v3 folder, use a frame interval with the end excluded.

```sh
robosnip clip ./recording --episode 7 --frames 110:140 --at 124 \
  --camera wrist --lossless --out wrist.html
```

### Limit what leaves your lab

Trim a saved replay again without the source or a connection. This example keeps one camera, 11 rows and no task text.

```sh
robosnip trim issue.html --frames 90:101 --camera up --hide-tasks --out minimal.html
robosnip verify minimal.html
robosnip unpack minimal.html --out extracted
```

`unpack` writes `rows.csv`, `clip.json` and numbered WebP or PNG images. To compare a file to the original recording, run `robosnip verify issue.html --against lerobot/svla_so101_pickplace`. The plain check validates a checksum and the installed viewer template. It does not establish who created the file.

## When to use it

| Task | Tool |
| --- | --- |
| Browse a full Hub episode in a browser | [LeRobot Dataset Visualizer](https://huggingface.co/docs/lerobot/using_dataset_tools#explore-a-dataset-in-the-browser) |
| Keep a compact H.264 replay of the whole episode with annotations | [Robot Reel](https://github.com/noteflowai/robot-reel/blob/main/docs/lerobot.md) |
| Locate an out-of-range video reference, verify a fix or send only frames 90–100 in one file | RoboSnip |
| Score broad dataset quality and metadata issues | [lerobot-dataset-lint](https://github.com/easyrider11/lerobot-dataset-lint) |

[Controlled comparisons](docs/comparison.md) include cases where Robot Reel produced smaller output and the official JS reader used fewer requests.

## Scope

Standard LeRobot v3 MP4 and Parquet layouts only. Data from private repositories must already be on disk. Clips need a numeric action or state vector. The default read budget is 64 MiB of accepted Hub response data. Some files require a larger `--max-mib`. Reports embed sensitive images, signals, names and potentially task text. Review them before sharing. No hardware is controlled.

[Python API and limitations](docs/format.md) · [Contributing](CONTRIBUTING.md) · [MIT](LICENSE)
