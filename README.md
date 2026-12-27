# RoboSnip

**Check robot datasets before training. Share the exact frame that went wrong.**

A LeRobot episode can point past the end of an MP4 even when its timestamps, length and file name look right. RoboSnip checks those references on a public Hub revision or a local folder. If the footage moved into the next file, it can compare every frame to an older recording and export corrected metadata separately.

On [Berkeley UR5](docs/evidence.md), RoboSnip found **28 broken references in 1,000 episodes** with 14.43 MB of reads. A separate, larger download confirmed all 2,721 affected frames against v2.1. On [Unitree H1](docs/evidence.md#an-unreferenced-final-file), it found all 500 frames of the last left-camera episode in a file the v3 table never references.

[Download the offline demo ZIP](https://github.com/sige0002/robosnip/raw/main/docs/demo.zip) · [Reproduce the findings](docs/evidence.md) · [Format and limits](docs/format.md) · [Comparison with other tools](docs/comparison.md)

## Check a public dataset in one command

With [uv](https://docs.astral.sh/uv/), start with the small header check. This pins the recording to the revision used in the experiment.

```sh
uvx --from git+https://github.com/sige0002/robosnip.git robosnip audit \
  lerobot/unitreeh1_fold_clothes \
  --revision a0926b4dd672560fdc4e6c9d1e68cda17631d608
```

```text
Flagged 1/38 episodes across 3 videos. 1 finding, 1 possible rollover. See audit.json
  episode 37 videos/observation.images.cam_left/chunk-000/file-000.mp4 [18500, 19000) of 18500 · past_end
```

Use `audit.json` to see exactly which episode and camera exceed a file's frame count. `excluded_episodes` gives a review list. `within_header_bounds` covers only the selected cameras and the checks performed. In CI, add `--strict` to return 3 for findings. No GPU, PyTorch, training environment or robot is required.

For repeated use, install once with Python 3.10 or later.

```sh
python -m pip install git+https://github.com/sige0002/robosnip.git
```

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

## Recover a misplaced recording

When you have the corresponding v2.1 recording on the same public Hub dataset, request an explicit comparison. This example reads about 28 MB with the pinned inputs.

```sh
robosnip audit lerobot/unitreeh1_fold_clothes \
  --revision a0926b4dd672560fdc4e6c9d1e68cda17631d608 \
  --compare-v2 b10c5b7117ff3f4a00aeb190bcfc096c90dd8d71 \
  --out checked.json --overlay proposed
```

The output contains a review manifest and only the affected episode Parquet tables. Only a full decoded RGB match qualifies. The original remains unchanged. [Review the patch and test a copy](docs/evidence.md#review-a-proposed-overlay) before relying on it. Header checks alone cannot identify the contents of a video.

## When to use it

| Task | Tool |
| --- | --- |
| Browse a full Hub episode in a browser | [LeRobot Dataset Visualizer](https://huggingface.co/docs/lerobot/using_dataset_tools#explore-a-dataset-in-the-browser) |
| Keep a compact H.264 replay of the whole episode with annotations | [Robot Reel](https://github.com/noteflowai/robot-reel/blob/main/docs/lerobot.md) |
| Verify a video boundary before downloading training shards, or send only frames 90–100 in one file | RoboSnip |
| Score broad dataset quality and metadata issues | [lerobot-dataset-lint](https://github.com/easyrider11/lerobot-dataset-lint) |

[Controlled comparisons](docs/comparison.md) include cases where Robot Reel produced smaller output and the official JS reader used fewer requests.

## Scope

Standard LeRobot v3 MP4 and Parquet layouts only. Data from private repositories must already be on disk. Clips need a numeric action or state vector. The default read budget is 64 MiB of accepted Hub response data. Some files require a larger `--max-mib`. Reports embed sensitive images, signals, names and potentially task text. Review them before sharing. No hardware is controlled.

[Python API and limitations](docs/format.md) · [Contributing](CONTRIBUTING.md) · [MIT](LICENSE)
