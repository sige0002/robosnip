# Can an out-of-range episode be recovered?

A decoder rejects a perfectly ordinary timestamp. The named MP4 exists. The episode even has the right duration. Which recording should a trainer read?

[LeRobot issue 5039](https://github.com/huggingface/lerobot/issues/5039) reported the UR5 failures. [Issue 5187](https://github.com/huggingface/lerobot/issues/5187) explains how a converter can place the footage in the next file. [PR 5051](https://github.com/huggingface/lerobot/pull/5051) describes a related local duration check. These reports informed the following experiments.

RoboSnip reads the episode tables and a small part of each MP4, compares the assigned interval with the track's sample count and looks for an unclaimed prefix of exactly the right length. This is a **candidate**. To test it, we decoded every proposed replacement and compared its frame times, dimensions and RGB pixels with the corresponding v2.1 episode. We used the same decoder on both sides.

| Pinned recording | Episodes | Cameras | Episode-camera references past EOF | Frames identical to v2.1 | Findings after overlay |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Berkeley UR5](https://huggingface.co/datasets/lerobot/berkeley_autolab_ur5/tree/c4e26a697fc4c04776b0558f83e563d14be0109f) | 1,000 | 3 | 28 | 2,721 / 2,721 | 0 |
| [Unitree H1](https://huggingface.co/datasets/lerobot/unitreeh1_fold_clothes/tree/a0926b4dd672560fdc4e6c9d1e68cda17631d608) | 38 | 2 | 1 | 500 / 500 | 0 |

The denominators are frames in the affected camera recordings. This experiment does not measure task success, verify other camera content or check alignment against a physical clock.

## Berkeley UR5

Run from a checkout after `python -m pip install .`. All output paths must be new.

```sh
repo=lerobot/berkeley_autolab_ur5
v3=c4e26a697fc4c04776b0558f83e563d14be0109f
v2=6306aa91c00b9b0de28831b7fceaa42b8096bb4f
robosnip audit "$repo" --revision "$v3" --out bounds.json
```

The audit accepted **14,432,697 bytes in 71 requests** for 31 MP4s and the associated metadata. The same touched files total 15,485,647,289 bytes. It read no training rows. The resulting episode list exactly reproduces the 28 reported indices.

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

To repeat the full comparison and prepare changes, allow more traffic. The measured run took **764,121,644 bytes** for both revisions before rereading the changed metadata to export a copy. The command below permits up to 1,400 MiB. It can take several minutes.

```sh
robosnip audit "$repo" --revision "$v3" --compare-v2 "$v2" \
  --max-mib 1400 --overlay ur5-proposed --out ur5-check.json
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
python bench/check_overlay.py "$repo" h1-proposed --episode 37
```

We compared the full [v2.1 left-camera episode](https://huggingface.co/datasets/lerobot/unitreeh1_fold_clothes/blob/b10c5b7117ff3f4a00aeb190bcfc096c90dd8d71/videos/chunk-000/observation.images.cam_left/episode_000037.mp4) against the unreferenced video. All 500 decoded frames matched. The audit, comparison and export accepted 28,254,645 bytes in total. Rechecking the overlay changed three cells and loaded the first three rows for both cameras. The unreferenced video must be present in any copy used for training.

## Review a proposed overlay

`--overlay DIR` exports only tables with at least one confirmed change. It never writes the source dataset. The new directory is **not a full dataset**.

1. Read `DIR/changes.json`. Check the repository, both revision hashes, cameras, candidate paths and `unresolved`. An unverified candidate stays unchanged even if the header counts match. The audit's `excluded_episodes` always describes the original.
2. Confirm that the revisions correspond to the same recording and episode numbering. Check for repeated or blank video. Identical pixels alone cannot prove which physical trial was recorded.
3. Start with an independent working copy of the exact v3 revision. Include all candidate video files. Verify each original Parquet's SHA-256 against `original_sha256` before placing the reviewed copy at the same relative path. Keep the original snapshot intact. Avoid writing through symlinks or hard links.
4. Run `robosnip audit ./working-copy --strict --out after.json` and read affected episodes through your training loader. Review the timestamps, action columns, images and tasks before using the copy. Candidate corrections are limited to the video chunk, file, start and end fields. No values in the robot data, video files or statistics are regenerated.

The test script emulates this file substitution using a pinned, read-only remote source. It is intended for the complete overlays above. All experiments used Python 3.12.12, PyAV 19.1.0, PyArrow 27.0.0, Pillow 13.0.0 and NumPy 2.5.5 on Linux arm64. Network counts are accepted response payload, excluding headers and redirects. Public sources and ranges can change availability. See [limits](format.md).
