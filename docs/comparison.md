# What do you gain by cutting a window?

Use the [official visualizer](https://huggingface.co/docs/lerobot/using_dataset_tools#explore-a-dataset-in-the-browser) to explore a dataset online. It already gives you camera views, signal charts and shareable links. Use [Robot Reel](https://github.com/noteflowai/robot-reel/blob/main/docs/lerobot.md) for annotated episode folders with offline playback and verification. RoboSnip is for the moment when you need an exact subset of the recording or a diagnosis of a failed read.

## Test 1 · Share only what a reviewer needs

We used [SO-101 pick and place](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657), episode 15. The reviewer needs both cameras and numerical rows around frame 95. We ran the actual Robot Reel 0.19.5 LeRobot exporter, marked that frame and ran its media verifier. It counted 452 camera frames. We also ran RoboSnip and checked the shorter replay against the local source.

| Export | Rows shared | Pictures | Files | Total bytes |
| --- | ---: | ---: | ---: | ---: |
| Robot Reel, default H.264, marked | 226 | 452 | 6 | 814,519 |
| RoboSnip, WebP at up to 480 px, frames 80–139 | 60 | 120 | 1 | 622,109 |
| Offline trim of that file to frames 90–100 and camera `up` | 11 | 11 | 1 | 70,714 |

These are **different deliverables**. The smaller window omits 166 rows. It also has smaller images. With both exporters using the full 226 rows and 640 × 480 images on disk, Robot Reel was much more compact.

| Matched input and whole episode | Output bytes |
| --- | ---: |
| Robot Reel, H.264 CRF 23 | 814,107 |
| Robot Reel, H.264 CRF 32 | 308,867 |
| RoboSnip, 640 px independent WebP frames plus base64, timing and hashes | 3,211,388 |

Choose the video exporter when sharing long sequences. Choose a single HTML file when cropping the visible data, preserving individual decoded RGB frames as PNG or trimming again without the source matters. Both tools use lossy previews by default. Sizes depend on encoder versions, metadata and paths. We did not establish a latency advantage.

```sh
# In the RoboSnip checkout after installing it. Use another environment for the competitor.
uv venv .venv-reel --python 3.12
uv pip install --python .venv-reel/bin/python 'robot-reel[lerobot]==0.19.5'
python bench/share.py --reel .venv-reel/bin/robot-reel --out out/share
```

For the second table add `--local PATH`. Supply a self-contained checkout of that SO-101 revision with `meta/info.json`, the first file of `meta/episodes`, the first data file and the first MP4 of each camera, in their original folders. The script validates both the window and trim against it. No third-party recordings are included in this repository.

## Test 2 · Count accepted response bytes

These are actual reads from the public Hub. The comparison column sums the Content-Range file sizes for the same set of files. It is a **whole-file baseline**. It does not estimate transfer by other streaming readers, a warm cache or an Xet client.

| Source | Episode · half-open window | Views | Response bytes, including tables | Requests | Full touched files | Fraction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Mobile ALOHA](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet) | 15 · [240, 340) | 3 | 10,782,026 | 43 | 1,573,258,357 | 0.685% |
| [OpenArm MuJoCo](https://huggingface.co/datasets/enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot) | 12 · [40, 100) | 5 | 9,385,754 | 40 | 155,137,818 | 6.050% |
| [SO-101](https://huggingface.co/datasets/lerobot/svla_so101_pickplace) | 15 · [80, 140) | 2 | 2,018,768 | 10 | 86,112,026 | 2.344% |
| [OpenArm teleoperation](https://huggingface.co/datasets/anvil-robotics/openarm-pick-and-place-ikea-red-block) | 118 · [230, 270) | 3 | 5,209,597 | 22 | 636,404,128 | 0.819% |

```sh
python bench/windows.py
# Also download the five complete OpenArm simulation videos and decode from frame zero.
python bench/windows.py --case sim --sequential
```

In the sequential control **all 300 selected MP4 presentation times and decoded RGB hashes matched**. The control checks the seek logic. It uses the same PyAV decoder and the dataset's offsets, so an internally consistent but incorrect recording can still pass. All revision hashes are in [windows.py](../bench/windows.py).

## Test 3 · Compare against the official JavaScript reader

Using [`@huggingface/lerobot`](https://huggingface.co/docs/huggingface.js/lerobot/README) 0.0.14, we fetched the same pinned episodes and projected the same action and state values. For 100 ALOHA rows and 60 simulated OpenArm rows, every selected action, state and timestamp compared equal. All eight camera keys and start offsets agreed to within 10 ns.

| Source | JS metadata + rows, bytes | JS requests | RoboSnip metadata + rows, bytes |
| --- | ---: | ---: | ---: |
| Mobile ALOHA | 6,751,751 | 7 | 6,587,722 |
| OpenArm MuJoCo | 2,276,622 | 5 | 1,272,177 |

The JS run returns an entire episode of numerical data plus camera URLs and offsets. Neither column includes video. Our JS harness has no response cache and requested the same 524,288-byte suffix twice. Caching it would make the JS response total smaller on ALOHA. This experiment checks agreement with an independent reader. It is not a browser traffic benchmark.

```sh
mkdir -p out/parity
cd out/parity
cp ../../bench/hfjs.mjs .
npm install --ignore-scripts --no-save @huggingface/lerobot@0.0.14 hyparquet@1.35.3
node hfjs.mjs > hfjs.json
python ../../bench/parity.py
```

## Test 4 · Find an incorrect video file

The expanded [19-dataset comparison](headers.md) checks 28,027 camera assignments. It includes six other publishers, two independent MP4 readers, a smaller-block PyAV control and the metadata rules below.

We ran [lerobot-dataset-lint's V001 and V002 rules](https://github.com/easyrider11/lerobot-dataset-lint/blob/e9027fa838b8c3d22b29da7cbdc04b020dac06b8/src/lerobot_lint/checks.py#L158-L176) on the same Berkeley UR5 revision. Both rules together covered 3,000 video assignments across 1,000 episodes. They reported zero findings. The assigned files exist and the declared lengths look plausible. Inspecting the sample counts inside the MP4s exposed 28 misassignments. We then checked the proposed replacements [against v2.1](evidence.md).

```sh
uv run --no-project --with 'git+https://github.com/easyrider11/lerobot-dataset-lint.git@e9027fa838b8c3d22b29da7cbdc04b020dac06b8' python bench/lint_video.py
```

The comparison covers only these two rules. The linter has other checks for unrelated data issues. RoboSnip does not assess training quality, task difficulty or demonstration success.

## Related work

[LeRobot’s streaming loader](https://arxiv.org/pdf/2602.22818#page=16) addresses training directly from remote storage. We [checked presentation timestamps with its MP4 indexer](headers.md#checking-presentation-times-against-lerobot) on six fixed dataset revisions. [Robo-DM](https://arxiv.org/abs/2505.15558) studies storage formats, retrieval and decoding at training scale. Our measurements concern the bytes and frames needed for a single reproduction and the integrity of episode boundaries. They provide no evidence about training throughput.
