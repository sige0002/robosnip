# Which image goes with this action?

[Compare actual wrist images](https://sige0002.github.io/robosnip/svo.html#25) · [See the largest shift](https://sige0002.github.io/robosnip/svo.html#117) · [Reproduce the measurements](../bench/svo/)

The [DROID loader expects a timestamp file](https://github.com/droid-dataset/droid/issues/51). If you have the original camera recording, RoboSnip can export the video and timestamps together, then join a recording to the robot log. The command leaves your inputs untouched. It supports one legacy DROID layout. It needs no ZED SDK or GPU.

## Run a 9.8 MB example

Use Python 3.10 or newer. From a RoboSnip checkout, install `python -m pip install '.[droid]'`. Or install from Git with `python -m pip install 'robosnip[droid] @ git+https://github.com/sige0002/robosnip.git'`. Use a fresh working directory.

```sh
base='https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/CLVR/success/2023-06-18/Mon_Jun_19_00%3A02%3A18_2023'
mkdir example
curl -qfsSL "$base/trajectory.h5?generation=1710757205085724" -o example/trajectory.h5
curl -qfsSL "$base/recordings/SVO/16787047.svo?generation=1710757205057954" -o example/16787047.svo
robosnip svo example --out camera --pixels --preview
```

Open `camera/index.html`. The video contains 193 frames and the trajectory contains 193 rows. No same-index pair agrees. Row 25 requests a camera timestamp 200 ms later than frame 25. The matching frame is 26. Rows 0–191 map to frames 1–192. The first video frame and final HDF5 row have no partner. This leaves **147 shifted and one unresolved** among the 148 rows with an action. The other two cameras are absent from this download and explicitly listed as omitted. A [download helper](../bench/svo/demo.py) also checks both source hashes.

## Get images, state and action at a time

You can skip the MP4 export. Use the raw episode with `trajectory.h5` and `recordings/SVO/*.svo`, a folder like `example` above, or one file with `--trajectory path/to/trajectory.h5`.

```sh
robosnip take example --at-ms 10000 --within-ms 5 --out snapshot
robosnip take example --row 25 --row 117 --out pair
```

The first command asks for the immediately preceding or exact decision at ten seconds, with at most 5 ms of delay. The decision at **9.999 s** is HDF5 row **91**. Camera 16787047 contributes frame **92**. The state and action come from row 91. Inspect `snapshot/rows.json` and `snapshot/row-000091/*.png`.

* Time zero is the first `policy_start`, including skipped rows. Tolerance defaults to zero. It measures time to the policy decision. It does not bound camera age or the spread between cameras. Offsets require strictly increasing policy times. Use `--row` to inspect a specific index.
* Repeat `--at-ms` or `--row` to select several distinct rows. A skipped action, unresolved supplied camera, repeated row, invalid robot column or out-of-tolerance request cancels the entire export. Check `omitted_cameras` for views absent from the input. Availability of a match alone cannot establish that the policy consumed it.
* Each row has the immediately nested numeric scalar and vector datasets of `action` and `observation/robot_state`, in source units. Nested groups and nonnumeric data are omitted. Nonfinite values fail. The two PNGs per supplied camera are full-size, unrectified, decoded RGB views. Color conversion can change sample values. The source packet digest, IMAGE time in nanoseconds, estimated capture time and HDF5 row are recorded alongside them.
* The reader validates each file, then decodes the required intervals starting at independent HEVC frames with parameter sets. It still reads the source to check its hash. For large repeated training reads, use the video and row table below.

```python
from robosnip.svo import take

report = take("example", "robot-values", offsets_ms=[10000], within_ms=5)
row = report["rows"][0]
print(row["frame_index"], row["cameras"]["16787047"]["sample_id"])
print(row["action"]["joint_position"])
```

## Sample a clip on the image clock

For **offline** video training or review, ask for eight different images at 4 Hz, starting from SVO frame 121. The first and last targets span 1.75 seconds.

```sh
robosnip take example --image 16787047:121 --step-ms 250 --count 8 --within-ms 50 --out clip
```

On the example this selects frames 121, 124, 126, 130, 133, 135, 137 and 139. They map to HDF5 rows 120, 123, 125, 129, 132, 134, 136 and 138. In `rows.json` read `image_target_ns` and signed `image_error_ns` on each row. This mode chooses the nearest IMAGE time on the named camera within ±50 ms. Ties favor the earlier frame. A later frame may be selected. Do not use this rule for causal policy observations.

Every requested image must map uniquely to an active action, in increasing robot order. Additional cameras follow those HDF5 rows, so the 50 ms threshold applies only to the named camera. There is no interpolation, repeated image or extrapolation past the last timestamp. For camera-only sampling without any HDF5 or PNG export, use the Python functions directly.

```python
from robosnip.svo import sample_frames, scan

camera = scan("example/16787047.svo")
clip = sample_frames(camera, 121, step_ns=250_000_000, count=8, tolerance_ns=50_000_000)
print([f.index for f in clip])
```

[Compare the released MP4 clock, a fixed frame rate and HDF5 timestamps](../bench/svo/#eight-images-at-4-hz).

## Export a recording

```sh
robosnip svo EPISODE --out checked --pixels
robosnip svo input.svo --trajectory trajectory.h5 --index-only --strict --out tables
robosnip timing checked/training.csv --max-age-ms 160 --max-skew-ms 20 --out plan
```

| Output | Meaning |
| --- | --- |
| `frames.csv` | One row per recorded packet. The serial and zero-based `sample_id` identify a video frame. Absolute `svo_ns`, relative `pts_us`, byte offset and NAL digest are preserved. |
| `raw/SERIAL.mp4` | New 2560×720 side-by-side HEVC file. No re-encoding. Each relative presentation time is `floor(ns/1000) - floor(first_ns/1000)` in microseconds. The final packet has a nominal duration of one microsecond. |
| `raw/SERIAL_timestamps.json` | Integer IMAGE times in milliseconds for this new video, including unassigned frames. Do not attach this file to some other MP4. |
| `alignment.csv` | Every HDF5 row and supplied camera. Join `frame_index` to the robot log, `sample_id` to the video. `same_index` and `shifted` are unique timestamp matches. `missing` and `ambiguous` leave the video ID blank. |
| `training.csv` | Rows where `skip_action` is false. Unresolved rows remain visible with empty IDs. Written only when there are active rows. Use it with the [timing inspector](timing.md). |
| `summary.json` | Input hashes, packet counts, omitted streams, review flags, verification mode and counts per camera. |
| `index.html` | Optional `--preview` report. Contains images from every supplied camera, including skipped actions. Keep private. The embedded JPEGs have a combined 64 MiB base64 size limit. |

Every export uses a new directory. Without a trajectory, `svo` produces camera files only. The default checks MP4 packet counts, key flags, time bases and length-prefixed HEVC unit digests. `--pixels` additionally decodes both streams and compares all YUV420 samples. `--index-only` validates structure and writes tables without creating or decoding footage. `--strict` returns 3 for review flags, even when output was produced. Invalid input returns 2. A clean file boundary without a footer is flagged as a possible prefix. A partial record or damaged index is rejected.

## Interpret a shift

[The camera code](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/camera_utils/camera_readers/zed_camera.py#L150-L209) records IMAGE time as `SERIAL_frame_received`. We compare this value with `svo_ns // 1_000_000` within one serial. Both values must occur exactly once. This checks recorded identities at millisecond resolution. The exposure instant, true arrival deadline and learning outcome require separate evidence.

`index_minus_received_ms` subtracts the requested IMAGE time from the time of the **same-numbered** video frame. A positive value means that an index join would select a later image. `index_h5_row` identifies the HDF5 partner of that same-numbered frame when available. `index_read_start_minus_policy_ms` compares the partner’s read start to the current policy start, using the logged host clock. Missing evidence stays blank.

In the [WEIRD example](../bench/svo/errors.csv), the same-numbered image on 331 active shifts belonged to the **next** robot row. Its read started 48–72 ms after policy start. In CLVR, the same-numbered frame instead predated the requested image. All shifts in the 122-file study came from these two pilot files. An additional 104 camera files had zero confirmed shifts. The final row could still be missing.

## Supported source

The parser accepts the observed `-11` record layout at 1280×720 per eye, side-by-side HEVC with no presentation reordering. It checks packet boundaries, increasing microsecond times, duplicate timestamp fields, access unit types and footer offsets when present. It is not an SDK or general SVO reader. For SVO2 or other layouts see the [official conversion tool](https://hub.docker.com/r/stereolabs/svo-conversion-tool). Use the ZED SDK for calibration, rectification or depth. Keep backups before using tools that may repair sources in place.

The DROID sample in [the downloadable report](svo.html) uses recording CLVR, camera 16787047, from [Alexander Khazatsky et al., DROID, RSS 2024](https://arxiv.org/abs/2403.12945), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Left-eye images were extracted, reduced and compressed for inspection. Row matches and time differences are computed by RoboSnip.
