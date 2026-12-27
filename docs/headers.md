# What fits in a 2 MiB preflight check?

A trainer can encounter a bad camera offset halfway through an epoch even if every MP4 exists. Before moving any training shards, we checked 28,027 episode-camera assignments in 19 public LeRobot v3 datasets.

A **2 MiB response budget per dataset** would have covered all 19 complete audits with the default reader and 4 of 19 with the previous PyAV reader. This threshold comes from the measured response totals. It excludes the separate, opt-in RGB comparisons.

[Per-repository results](../bench/measurements.csv) · [Immutable revisions](../bench/pins.csv) · [Run the comparison](../bench/boundaries.py) · [How we verified replacement frames](evidence.md)

## The same checks with two MP4 readers

For each revision, both readers fetched the same metadata and checked every declared camera. We compared every MP4 path, sample count, first assigned frame, maximum assigned end, finding, candidate and excluded episode. All agreed. Neither read the training rows. A finding concerns one episode-camera pair and can have multiple reasons.

| Cohort | Episodes | Assignments | MP4s | Findings | PyAV bytes | Auto bytes | PyAV requests | Auto requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13 datasets with known boundary problems | 11,527 | 27,318 | 95 | 63 | 74,107,208 | **6,124,817** | 349 | 602 |
| 6 additional community datasets | 354 | 709 | 43 | 2 | 21,329,126 | **4,393,886** | 110 | 303 |
| All 19 | 11,881 | 28,027 | 138 | 65 | 95,436,334 | **10,518,703** | 459 | 905 |

The totals are accepted HTTP response bodies for metadata and video headers. Requests count calls to the Hub including retries. Redirects, HTTP headers and other transport costs are excluded. Network conditions affect elapsed time. **Auto made more requests** and can be slower on high-latency networks. Use `--headers pyav` when minimizing round trips matters.

### Known boundary problems

[LeRobot issue 5187](https://github.com/huggingface/lerobot/issues/5187) identified 12 datasets with probable file rollover errors and a separate Unitree H1 case. We selected all 13 deliberately. This reproduces a known failure pattern and cannot estimate its prevalence. The observed 63 out-of-range assignments affected 62 episodes. One episode has two affected cameras.

The previous reader passes a seekable stream with 256 KiB blocks to PyAV. For this cohort, the sparse reader used at most eight 1 KiB windows per file. All 95 files met the sparse criteria. Bytes from MP4s alone fell from 68,460,472 to 478,081. The remaining 5,646,736 bytes came from identical metadata reads. The largest new audit needed 1,406,210 bytes.

[LeRobot PR 5051](https://github.com/huggingface/lerobot/pull/5051) also describes a remote duration check and proposes a local validator. RoboSnip checks sample counts, reports unassigned prefixes that might explain an overrun and can recheck proposed changes against the earlier recording. The table compares two readers in RoboSnip. Both share the same interval logic.

### Does reducing PyAV's block size suffice?

We also changed only the PyAV block size to 16 KiB on three of the pinned datasets and repeated the audit. Findings stayed equal.

| Recording | 256 KiB PyAV · bytes / requests | 16 KiB PyAV · bytes / requests | Auto · bytes / requests |
| --- | ---: | ---: | ---: |
| ALOHA wash pan | 2,559,509 / 13 | 1,347,093 / 78 | **143,533 / 25** |
| Unitree H1 | 1,334,420 / 8 | 597,140 / 32 | **137,486 / 19** |
| Berkeley RPT | 3,840,352 / 18 | 2,922,848 / 161 | **378,842 / 21** |

This is one smaller-block control. Different cache policies or demuxer versions may change the result.

## Testing six more repositories

We fixed the six community pins before inspecting their audit results. We screened public Hub datasets tagged `lerobot` in download order, excluding the official organization, gated repositories and duplicate owners. We used readable v3.0 metadata, 10–2,000 episodes and at most 14 listed MP4s per repository to keep the experiment small. Only root-level datasets were checked. The sample is not representative of the whole Hub.

The [previous sparse reader](https://github.com/sige0002/robosnip/blob/f8e48df90e8d83725828964c932207ef6039d594/bench/measurements.csv) handled 17 MP4s across two repositories. The other 26 required PyAV and could not be checked in the browser. We inspected their timing tables and extended both parsers using these same files. This is a regression test on known layouts. Coverage on other publishers remains unknown.

| Previously unsupported files | MP4s | What the reader checks |
| --- | ---: | --- |
| Egocentric VR capture | 13 | Exactly one video track alongside an identified audio track |
| Grabette Tactile and Franka | 7 | One constant composition offset canceled by a full-length edit |
| TRLC DK1 | 6 | All reordered samples [cover the frame grid](format.md#what-an-audit-checks) with no missing or repeated times |

Both parsers now handle **43 of 43 MP4s**. Python’s `auto` payload on these six pins fell from 13,909,222 to 4,393,886 bytes, with requests increasing from 259 to 303. The [browser inspector](browser.md#measurements) returned the same 709 camera checks. The largest Python audit read 2,031,378 bytes on TRLC DK1. For each video a single window can grow to 128 KiB to check composition offsets. The other windows remain at 1 KiB.

Both findings concern short camera intervals, with no proposed replacements. In [Grabette Tactile, pinned revision](https://huggingface.co/datasets/Voxel51/grabette-tactile-full-synced-48ep/tree/2486cbfea525dff54e0b5f2c76fec661dab05816), the second camera's declared spans each cover one frame less than the corresponding episode length at 50 fps.

| Episode | Declared length | `right_cam0` interval | `right_cam1` interval |
| ---: | ---: | --- | --- |
| 1 | 512 | [330, 842) | [330, 841) |
| 20 | 375 | [8205, 8580) | [8204, 8578) |

These are inconsistencies between declared intervals and row counts. The headers cannot tell us which physical sample, if any, was dropped. For the other five repositories a clean audit only establishes that these particular checks passed.

## Checking presentation times against LeRobot

A correct sample count alone cannot tell us if two frames present at the same instant. We ran [LeRobot’s streaming MP4 indexer](https://github.com/huggingface/lerobot/blob/9f4476652dc4371618fcbe1607620e2e3b9e46a2/src/lerobot/streaming/mp4.py#L242-L285) on the same 43 community MP4s. For each file we sorted its presentation times, multiplied by the declared fps and compared the result to the expected frame numbers from zero through the final frame. **All 1,190,920 samples agreed within 10⁻⁸ frames** with both probe sizes.

| MP4 ranges only, across 43 files | Accepted bytes | Requests |
| --- | ---: | ---: |
| LeRobot full index, default 512 KiB first read | 22,884,300 | 44 |
| LeRobot full index, 1 KiB first read | 10,043,640 | 86 |
| RoboSnip count and grid checks | 628,408 | 260 |

LeRobot produces a reusable index with byte locations, sizes and keyframes for playback. It made fewer requests in both runs. RoboSnip skips those tables and reads only enough for its boundary checks. All three runs used the same Hub range transport. We supplied LeRobot with file sizes learned from the sparse scan. The table excludes dataset metadata, sidecar caches and frame decoding. It measures neither training throughput nor elapsed time.

[Per-repository results](../bench/presentation.csv) · [Comparison script](../bench/presentation.py)

## Independent metadata checks

We ran [lerobot-dataset-lint V001 and V002](https://github.com/easyrider11/lerobot-dataset-lint/blob/e9027fa838b8c3d22b29da7cbdc04b020dac06b8/src/lerobot_lint/checks.py#L158-L176) against the same 19 revisions. Its video rules examined all **28,027 assignments and reported zero findings**. V001 checks file existence. V002 compares declared spans to lengths with 1.5 frames of tolerance. This explains both differences. The misassigned files exist and their declared spans look plausible. The two shorter Grabette spans are within V002's tolerance. RoboSnip uses a quarter-frame tolerance and checks bounds against the actual video headers.

We selected these two rules because they address the same assignments. The comparison omits unrelated linter checks. It measures detection on these examples and does not establish general recall or false-positive rates.

## Reproduce

Use a checkout with `python -m pip install .`. Output paths must be new. To try a single repository first, run the first command alone. The two full reader runs together accepted about 106 MB across 19 repositories, and the linter adds its own metadata reads.

```sh
python bench/boundaries.py --repo lerobot/aloha_mobile_wash_pan --out one.csv
python bench/boundaries.py --out both.csv
python bench/blocks.py

# Include V001/V002 for all 19 pins in an isolated environment.
uv run --no-project --with . \
  --with 'https://github.com/easyrider11/lerobot-dataset-lint/archive/e9027fa838b8c3d22b29da7cbdc04b020dac06b8.tar.gz' \
  python bench/boundaries.py --lint --out with-lint.csv
```

The optional presentation-time comparison reads about 37.3 MB, including dataset metadata. Run with Python 3.12 and the installed RoboSnip package. The upstream module works standalone with NumPy.

```sh
index_dir=$(mktemp -d)
curl -fsSL https://raw.githubusercontent.com/huggingface/lerobot/9f4476652dc4371618fcbe1607620e2e3b9e46a2/src/lerobot/streaming/mp4.py -o "$index_dir/mp4.py"
echo "a2efbd48f23b4471cb96b5b915811a200ed7cf3ce660b56224f76cfe010de506  $index_dir/mp4.py" | sha256sum -c - &&
  PYTHONPATH="$index_dir" python bench/presentation.py
```

The original PyAV run used 19.1.0. We repeated the six community comparisons with PyAV 15.1.0 and reran all 19 sparse scans. Both rounds used Python 3.12.12 and PyArrow 27.0.0 on Linux arm64. The scripts stop on disagreement. Use the pinned CSV to reproduce the same cohort as rankings change.
