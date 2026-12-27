# DROID camera clocks and robot rows

[Three cameras at 4 Hz, pixel checks and loader benchmarks](windows.md)

[Inspect a shifted wrist camera](https://sige0002.github.io/robosnip/svo.html#25) · [Run a 9.8 MB example](../../docs/svo.md) · [Earlier 122-file study and competing readers](METHODS.md)

This study asks three different questions. Which files exist? Can we construct a **new** video with the recorded clock? Would a simple script work just as well?

## How often is the expected filename absent?

We enumerated the [public DROID raw data](https://droid-dataset.github.io/droid/the-droid-dataset.html) under `gs://gresearch/robotics/droid_raw/1.0.1/`. The [name hash](census.json) covers 741,866 object names in server order. The [table by lab and outcome](census.csv) uses the standard episode path and the exact numeric serial from each filename.

| Object or pairing | Count |
| --- | ---: |
| `recordings/MP4/<serial>.mp4` | 220,770 |
| No sibling `<serial>_timestamps.json` | 209,481 |
| Folders containing at least one such missing sibling | 69,790 |
| Of the 209,481, matching `recordings/SVO/<serial>.svo` and `trajectory.h5` present | 209,367 |
| `recordings/SVO/<serial>.svo` without a standard single-eye MP4 | 821 |
| Separate `<serial>-stereo.mp4` files, excluded above | 105,381 |

The [reader](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/camera_utils/recording_readers/mp4_reader.py#L22-L27) uses that sibling when reading timestamps. We also [checked all paths by set membership](draw.py). Alternate `recordings (1)/MP4` and `recordings/MP4 (1)` folders contained 228 and 45 timestamp files. None supplied the missing name under the same episode and serial. Counting objects establishes neither their integrity nor how often users need these files. We did not convert the full release. The public listing can change.

## A fresh check of 128 missing-sidecar cases

We excluded the [timing study](../timing/) trajectories, leaving 208,761 matched source pairs. Sort the remaining MP4 object names by SHA-256 of `b"robosnip-json-study-v1\0" + name.encode()` and take the first 128. These were 128 distinct episodes. There were no subsequent size or decoding exclusions. [Source generations and hashes](heldout.json) · [Released MP4s](distributed.json) · [Per-camera results](heldout.csv).

* All 128 exports reproduced the source HEVC units and **37,450/37,450 decoded YUV frames**. All had indexes. There were 37,575 HDF5 rows. 125 lacked a matching frame, including 16 active actions. There were **no shifted or ambiguous** matches.
* A very short alternative, `frame_received[:number_of_frames]`, reproduced all 128 lists of millisecond timestamps. The release MP4 and SVO frame counts agreed in all 128. The simple prefix is an excellent baseline here. It fails on two cameras in the [earlier pilot](METHODS.md). Equal counts alone cannot verify which image an existing MP4 contains.
* The released videos reported 60 fps in 127 cases and 56 fps in one. The median ratio of source IMAGE span to released MP4 presentation span was **4.2402×**. We used last timestamp minus first, excluding the trailing frame duration. In the newly exported MP4s all 128 spans equaled the source spans. In general the sub-microsecond rounding error can be nonzero.

## Eight images at 4 Hz

A [V-JEPA 2 issue](https://github.com/facebookresearch/vjepa2/issues/183) reports a mismatch between file and physical time. We ran a separate offline sampling experiment. For each starting frame, select the nearest image to offsets 0, 250, …, 1,750 ms. Prefer earlier ties. Consider a start only when the last target is inside **all** clocks. Score all eight selected indices against the original nanosecond IMAGE stamps. Require distinct indices and every absolute error within the threshold. This gives 24,356 overlapping starts from 117 files, with no independence assumption.

| Clock for nearest lookup | Within 40 ms | Within 50 ms | Within 60 ms | Within 100 ms | Median span per file, then median across files |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released MP4 presentation times | 0 | 0 | 0 | 0 | 7.417 s |
| Assume exactly 15 Hz | 0 | 2 | 27 | 8,188 | 1.834 s |
| Constant rate fitted to both true endpoints | 19,011 | 21,046 | 24,014 | 24,333 | 1.767 s |
| HDF5 prefix, milliseconds | 23,979 | 24,198 | 24,345 | 24,356 | 1.767 s |
| Exported MP4 presentation times | 23,979 | 24,285 | 24,345 | 24,356 | 1.767 s |

[Per-file clocks and counts](cadence.csv) · [Selection code](cadence.py)

The released MP4 calculation assumes frame `i` depicts source frame `i`. It measures the consequence of **using that clock under this assumption**. It does not establish pixel correspondence. The HDF5 and exported clocks are close. Their small difference at 50 ms vanishes at three other tolerances. A pipeline already using validated HDF5 timestamps may gain little from changing selectors.

The direct `sample_frames` API on raw SVO agreed with an independent nearest scan on all 24,356 decisions at 50 ms. Of 24,285 clock-valid starts, **17,217** had an active robot row at all eight source images. Those are candidate anchors before checking additional cameras and robot values. The [take command](../../docs/svo.md#sample-a-clip-on-the-image-clock) checks those requirements as well. These are sampling checks, with no policy training or task-success claim.

## Reproduce the 128-file study

Use a checkout with Python 3.12. All benchmark commands check source SHA-256. Use a new output path each time. Raw inputs plus released videos total 2,811,364,441 bytes. Omit `--download` after filling the cache.

```sh
python -m pip install '.[droid]'
python bench/svo/heldout.py cache --download --workers 3 --out heldout.csv
python bench/svo/cadence.py cache --download --workers 3 --out cadence.csv
diff -u bench/svo/heldout.csv heldout.csv
diff -u bench/svo/cadence.csv cadence.csv
```

To repeat the population count, the following optional commands list all public names in pages of up to 1,000. They do not download media. Keep the local name cache private. A full run used 742 requests. Use a new cache for a fresh enumeration. Rerun without `--live` to read the same cached pages.

```sh
python bench/svo/census.py objects --live --out count
diff -u bench/svo/census.json count/census.json
diff -u bench/svo/census.csv count/census.csv
python bench/svo/draw.py objects --out selected.json
python bench/svo/heldout.py cache --draw selected.json --index-only --out selection-check.csv
```

## Reproduce the 122-file study

Follow [METHODS.md](METHODS.md) to build the separate cache for [these packet and pixel checks](results.csv). Then run

```sh
python bench/svo/snapshots.py cache --workers 3 --out snapshots.csv
diff -u bench/svo/snapshots.csv snapshots.csv
python bench/svo/demo.py cache --html wrist.html
```

The [snapshot control](snapshots.csv) selects the last active row with a unique partner in each camera. Seven streams had no active rows. For 115 others, both output PNGs matched the RGB arrays of a separate full sequential decode. Joint positions in the state and action matched HDF5 values. The test also requested a skipped or missing row in 28 files. All 28 were refused. The preview and screenshots use [DROID, Khazatsky et al.](https://arxiv.org/abs/2403.12945), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with the left eye extracted, resized and JPEG compressed.
