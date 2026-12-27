# Can an out-of-range episode be recovered?

A decoder rejects a perfectly ordinary timestamp. The named MP4 exists. The episode even has the right duration. Which recording should a trainer read?

[LeRobot issue 5039](https://github.com/huggingface/lerobot/issues/5039) reported the UR5 failures. [Issue 5187](https://github.com/huggingface/lerobot/issues/5187) explains how a converter can place the footage in the next file. [PR 5051](https://github.com/huggingface/lerobot/pull/5051) describes a related local duration check. These reports informed the following experiments.

RoboSnip reads the episode tables and a small part of each MP4, compares the assigned interval with the track's sample count and looks for an unclaimed prefix of exactly the right length. This is a **candidate**. To test it, we decoded every proposed replacement and compared its frame times, dimensions and RGB pixels with the corresponding v2.1 episode. We used the same decoder on both sides.

| Pinned recording | Episodes | Cameras | Episode-camera references past EOF | Frames identical to v2.1 | Findings after overlay |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Berkeley UR5](https://huggingface.co/datasets/lerobot/berkeley_autolab_ur5/tree/c4e26a697fc4c04776b0558f83e563d14be0109f) | 1,000 | 3 | 28 | 2,721 / 2,721 | 0 |
| [Unitree H1](https://huggingface.co/datasets/lerobot/unitreeh1_fold_clothes/tree/a0926b4dd672560fdc4e6c9d1e68cda17631d608) | 38 | 2 | 1 | 500 / 500 | 0 |

The denominators are frames in the affected camera recordings. This experiment does not measure task success, verify other camera content or check alignment against a physical clock.

## All 13 recordings

We followed up on the entire [known-issue set](headers.md), including the five additional datasets and the earlier examples below. **Do not sum those experiments.** The 13 recordings cover 11,527 episodes and 27,318 camera assignments. There were 63 overruns affecting 62 episodes. A review is a separate execution of the same software using both pinned inputs. The two passes are correlated.

| Question | Result | Evidence |
| --- | --- | --- |
| Could a cheaper duration rule find the affected episode-camera pairs? | 63 of 63, no extras | [Movie boundaries](../bench/movie-end.csv) |
| Would guessing the start of the next MP4 give the same file and length? | 63 of 63 | [Control implementation](../bench/movie_end.py) |
| Were all proposed replacements identical in decoded RGB and dimensions to the pinned v2.1 episode? | 24,491 of 24,491 frames, 63 of 63 assignments | [Review summaries](../bench/review-summary.csv) |
| Were any interval findings left after rechecking all cameras with the overlay? | 0 | [Review procedure](../bench/recovery.py) |
| Did another episode of the same length match in full? | 0 of 56 alternative episodes, 7 without a candidate | [Every trial, including unavailable alternatives](../bench/same-length.csv) |

**Detection.** Inspired by [LeRobot PR 5051](https://github.com/huggingface/lerobot/pull/5051), we wrote a small control that reads only the needed episode columns and the MP4 movie duration from `mvhd`. It rounds both duration and declared end time to the nearest frame and flags an end after the duration. It predicts the first episode-length frames of the next numbered MP4, without testing that the file or prefix is usable. We compared the file and prefix length with the reviewed proposals. The control does not run the PR's implementation or produce a validated Parquet file. It inspected the 94 referenced videos. RoboSnip also opened Unitree H1's otherwise unreferenced final video.

The control used **5,844,368 bytes in 234 requests** against the [recorded header scan](../bench/measurements.csv) of 6,124,817 bytes in 602 requests. Both use the same HTTP range reader. The control needs fewer fields. These totals exclude the full RGB checks. Movie duration can include a longer audio track, so this agreement on single-track inputs does not cover all MP4 layouts.

**Verification.** We decoded both candidates and references with PyAV, checked their time grid within a quarter frame, and compared dimensions and SHA-256 of the RGB bytes at every position. The export and subsequent review each read **1,243,666,655 bytes** of accepted HTTP bodies. A first UR5 attempt stopped at a 256 MiB transfer limit. The totals cover successful passes only. The CLI's normal 64 MiB cap is sufficient for these initial header audits, but several full comparisons require a higher budget. A local copy can be verified without any network requests.

**Negative controls.** For every affected camera assignment we looked for another trial in the same v2.1 dataset, with the same camera and frame count. We took the closest episode number and broke ties toward the smaller number before decoding. We compared the same v3 prefix with that trial. There were 56 eligible comparisons covering 19,837 frames. Seven assignments had no other trial of the same length. These controls are deliberately wrong matches. They do not measure a population false acceptance rate. Duplicate videos can be indistinguishable, and matching pixels do not validate synchronization with actions.

To reproduce the full experiment, use a fresh directory name from a checkout with the package installed. These commands can read several GB in total, particularly for UR5. The limit is per recording and pass. For a smaller trial see the single-dataset commands below.

```sh
python bench/recovery.py --all-known --max-mib 1400 --out cohort
python bench/review_summary.py cohort > review-summary.csv
python bench/movie_end.py cohort > movie-end.csv
python bench/same_length.py cohort --max-mib 1400 > same-length.csv
```

[Input pins](../bench/pins.csv) include both revisions. The two CSV checks fetch additional data. The [inspector data checker](../bench/update_examples.py) also verifies the saved example IDs against the new reports. Transfer counts in those reports can vary on retry.

## Five additional datasets

To go beyond the two original examples, we selected five other repositories from the [known-issue cohort](headers.md). We chose a range of episode lengths and camera types with public v2.1 snapshots to keep the downloads manageable. **Every proposed change in each of those five repositories** was tested. The later full-cohort test above extends this work to all 63 findings.

For each proposed assignment, the old episode and the replacement prefix must have the expected timing and dimensions, and the SHA-256 of the decoded RGB bytes must agree at **every** frame. The exported tables change only the video file and interval fields for verified matches. A second command, `review`, repeated the comparisons from fresh Hub reads, rebuilt the Parquet bytes independently of the supplied tables, and checked the resulting camera intervals in memory.

| Dataset | Proposed changes | Frames matching v2.1 | Remaining findings across all cameras | Accepted bytes in one review |
| --- | ---: | ---: | ---: | ---: |
| [Mobile ALOHA wash pan](https://huggingface.co/datasets/lerobot/aloha_mobile_wash_pan/tree/2d7d8593d81eeec29f5785f21e0a8c92bc78bcc0) | 1 | 1,100 / 1,100 | 0 | 25,161,601 |
| [Berkeley RPT](https://huggingface.co/datasets/lerobot/berkeley_rpt/tree/692eff9f1d091c33bfad88d77bf0094a14e6fc76) | 2 | 657 / 657 | 0 | 16,033,264 |
| [Stanford RoboCook](https://huggingface.co/datasets/lerobot/stanford_robocook/tree/49337d0171892cd88207d77c2c9409a474993e2b) | 7 | 308 / 308 | 0 | 27,190,610 |
| [TACO Play](https://huggingface.co/datasets/lerobot/taco_play/tree/15f69c9346a10fa5e9a93f0460febd86d3450206) | 1 | 66 / 66 | 0 | 7,785,486 |
| [UT Austin Mutex](https://huggingface.co/datasets/lerobot/utaustin_mutex/tree/a880eaeec88c6fcb6cd75e24ecf78f56fa96e559) | 2 | 556 / 556 | 0 | 11,956,807 |
| Total | **13** | **2,687 / 2,687** | **0** | **88,127,768** |

**Could a different trial pass the same test?** ALOHA episode 48's overhead view runs past file 0. The prefix of file 1 and the v2.1 recordings of episodes 47, 48 and 49 all have 1,100 frames from that camera at 50 fps. Comparing each in order, the prefix matched **0, 1,100 and 0** RGB frames respectively. In a separate synthetic test, we changed only the last frame. Even 102 matches in 103 frames prevented the export and caused review of an earlier proposal to fail. Repeated footage can still be identical across trials, so check recording provenance separately.

Reproduce from a checkout with `python -m pip install .`. The first command tests TACO Play alone and reads about 16 MB. The second runs all five cases twice, once to export and once to review, plus the two ALOHA controls. It reads roughly 215 MB. The [pin list](../bench/pins.csv) records both revisions for each case.

```sh
python bench/recovery.py --repo lerobot/taco_play --out taco
python bench/recovery.py --negatives --out recovery
```

## Berkeley UR5

Run from a checkout after `python -m pip install .`. All output paths must be new.

```sh
repo=lerobot/berkeley_autolab_ur5
v3=c4e26a697fc4c04776b0558f83e563d14be0109f
v2=6306aa91c00b9b0de28831b7fceaa42b8096bb4f
robosnip audit "$repo" --revision "$v3" --out bounds.json
```

The default audit accepted **561,284 bytes in 188 requests** for 31 MP4s and the associated metadata. With `--headers pyav`, it accepted 14,432,697 bytes in 71 requests and returned the same findings. The same touched files total 15,485,647,289 bytes. It read no training rows. The resulting episode list exactly reproduces the 28 reported indices.

```text
40, 77, 115, 154, 191, 230, 269, 305, 309, 346, 384, 423, 463, 504,
543, 581, 613, 620, 659, 697, 736, 775, 815, 854, 894, 921, 934, 972
```

Episode 40 maps `observation.images.image_with_depth` to frames `[3839, 3953)` of a 3,839-frame file. The next MP4 has 114 unassigned frames before its first declared episode. Only those 114 frames need comparing for this example.

```sh
robosnip audit "$repo" --revision "$v3" --compare-v2 "$v2" \
  --episode 40 --out one.json
```

`--episode` restricts pixel comparisons. It does not skip the dataset-wide boundary checks. In `one.json`, look for `comparison.equal_rgb` on episode 40.

To repeat the full comparison and prepare changes, allow more traffic. The original PyAV run took **764,121,644 bytes** for both revisions before rereading the changed metadata to export a copy. The command below permits up to 1,400 MiB. It can take several minutes.

```sh
robosnip audit "$repo" --revision "$v3" --compare-v2 "$v2" \
  --headers pyav --max-mib 1400 --overlay ur5-proposed --out ur5-check.json
python bench/check_overlay.py "$repo" ur5-proposed --episode 40
```

The test substituted the new Parquet file for the old one on reads from this pin. It compared every cell and the schema, checked all camera intervals again and decoded the first three rows of episode 40 on all cameras. Exactly **84 cells** changed. Each of 28 references needed a new file number, start and end. All chunk numbers stayed the same.

## An unreferenced final file

There is no later episode to expose a gap for Unitree H1. Episode 37 expects the left view at `[18500, 19000)` in a file ending at frame 18,500. The audit probes **one** immediate successor in this special case. The unreferenced [file-001.mp4](https://huggingface.co/datasets/lerobot/unitreeh1_fold_clothes/blob/a0926b4dd672560fdc4e6c9d1e68cda17631d608/videos/observation.images.cam_left/chunk-000/file-001.mp4) has exactly 500 frames.

```sh
repo=lerobot/unitreeh1_fold_clothes
v3=a0926b4dd672560fdc4e6c9d1e68cda17631d608
v2=b10c5b7117ff3f4a00aeb190bcfc096c90dd8d71
robosnip audit "$repo" --revision "$v3" --compare-v2 "$v2" \
  --out h1-check.json --overlay h1-proposed
robosnip review "$repo" h1-proposed --out h1-reviewed.json
python bench/check_overlay.py "$repo" h1-proposed --episode 37
```

We compared the full [v2.1 left-camera episode](https://huggingface.co/datasets/lerobot/unitreeh1_fold_clothes/blob/b10c5b7117ff3f4a00aeb190bcfc096c90dd8d71/videos/chunk-000/observation.images.cam_left/episode_000037.mp4) against the unreferenced video. All 500 decoded frames matched. The default audit, comparison and export accepted 27,057,711 bytes in total. A separate `review` run read the same amount and found zero remaining header issues. Rechecking the overlay changed three cells and loaded the first three rows for both cameras. The unreferenced video must be present in any copy used for training.

## Review a proposed overlay

`--overlay DIR` exports only tables with at least one confirmed change. It never writes the source dataset. The new directory is **not a full dataset**.

1. Read `DIR/changes.json`. Check the repository, both revision hashes, cameras, candidate paths and `unresolved`. An unverified candidate stays unchanged even if the header counts match. The audit's `excluded_episodes` always describes the original.
2. Run `robosnip review owner/dataset DIR --out verified.json` with the correct repository ID and enough bandwidth for both sources. This repeats the pixel checks and compares the supplied tables against new ones generated directly from the pins. Exit 3 means findings remain. Investigate these before testing a copy. Exit 2 means verification could not be completed.
3. Confirm that the revisions correspond to the same recording and episode numbering. Check for repeated or blank video. Identical pixels alone cannot prove which physical trial was recorded.
4. Start with an independent working copy of the exact v3 revision. Include all candidate video files. Verify each original Parquet's SHA-256 against `original_sha256` before placing the reviewed copy at the same relative path. Keep the original snapshot intact. Avoid writing through symlinks or hard links.
5. Run `robosnip audit ./working-copy --strict --out after.json` and read affected episodes through your training loader. Review the timestamps, action columns, images and tasks before using the copy. Candidate corrections are limited to the video chunk, file, start and end fields. No values in the robot data, video files or statistics are regenerated.

The test script emulates this file substitution using a pinned, read-only remote source. It is intended for the complete overlays above. All experiments used Python 3.12.12, PyAV 19.1.0, PyArrow 27.0.0, Pillow 13.0.0 and NumPy 2.5.5 on Linux arm64. Network counts are accepted response payload, excluding headers and redirects. Public sources and ranges can change availability. See [limits](format.md).

## Independent boundary controls

We compared 315 episode-camera intervals across [wash_pan](https://huggingface.co/datasets/lerobot/aloha_mobile_wash_pan/tree/2d7d8593d81eeec29f5785f21e0a8c92bc78bcc0) and [chair](https://huggingface.co/datasets/lerobot/aloha_mobile_chair/tree/95a969f868bd2179b36dc7a2721697cd49455530). A simple MP4 movie-duration check based on the approach in [LeRobot PR 5051](https://github.com/huggingface/lerobot/pull/5051) flagged the same four assignments as RoboSnip. The short control consumed 275,803 response bytes in 24 requests versus 302,268 bytes in 61 requests in the original header scans. This was an independent implementation of the proposed check. A movie can include longer audio tracks, so movie duration alone may miss a video overrun.

The extra work here is finding the candidate prefix, comparing it with an older recording, and producing a separate reproducible correction. For chair, three camera assignments across two episodes gave 6,000 matching RGB frames and all three findings cleared in review. Adding the 1,100 wash_pan frames gives [7,100 matching frames across four assignments](../bench/boundary-review.csv). Audit with comparison and review each consumed about 89.45 MB, above the default 64 MiB cap.

```sh
robosnip audit lerobot/aloha_mobile_chair --max-mib 128 \
  --revision 95a969f868bd2179b36dc7a2721697cd49455530 \
  --compare-v2 f9b6dea20df5a03752bed9ded391ba1079046d68 \
  --overlay chair-fix --out chair.json
robosnip review lerobot/aloha_mobile_chair chair-fix --max-mib 128 --out chair-report.json
```

We also copied the four referenced wash_pan MP4 files, the v3 episode table and info file, plus the [v2.1](https://huggingface.co/datasets/lerobot/aloha_mobile_wash_pan/tree/bf9e5e928327b4b99f425eca0b3fe13bf078627d) info and episode 48 overhead video into separate local trees. Local comparison and review made zero network requests, matched all 1,100 frames and produced the same replacement Parquet bytes as the pinned Hub run. The local manifest has a separate schema because the two directories are mutable. This test does not validate unselected pixels, the robot state, or action synchronization.
