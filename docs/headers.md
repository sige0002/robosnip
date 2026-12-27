# What fits in a 2 MiB preflight check?

A trainer can encounter a bad camera offset halfway through an epoch even if every MP4 exists. Before moving any training shards, we checked 28,027 episode-camera assignments in 19 public LeRobot v3 datasets.

A **2 MiB response budget per dataset** would have covered 17 of 19 complete audits with the default reader and 4 of 19 with the previous PyAV reader. This threshold comes from the measured response totals. It excludes the separate, opt-in RGB comparisons.

[Per-repository results](../bench/measurements.csv) · [Immutable revisions](../bench/pins.csv) · [Run the comparison](../bench/boundaries.py) · [How we verified replacement frames](evidence.md)

## The same checks with two MP4 readers

For each revision, both readers fetched the same metadata and checked every declared camera. We compared every MP4 path, sample count, first assigned frame, maximum assigned end, finding, candidate and excluded episode. All agreed. Neither read the training rows. A finding concerns one episode-camera pair and can have multiple reasons.

| Cohort | Episodes | Assignments | MP4s | Findings | PyAV bytes | Auto bytes | PyAV requests | Auto requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13 datasets with known boundary problems | 11,527 | 27,318 | 95 | 63 | 74,107,208 | **6,124,817** | 349 | 602 |
| 6 additional community datasets | 354 | 709 | 43 | 2 | 21,329,126 | **13,909,222** | 110 | 259 |
| All 19 | 11,881 | 28,027 | 138 | 65 | 95,436,334 | **20,034,039** | 459 | 861 |

The totals are accepted HTTP response bodies for metadata and video headers. Requests count calls to the Hub including retries. Redirects, HTTP headers and other transport costs are excluded. Network conditions affect elapsed time. **Auto made more requests** and can be slower on high-latency networks. Use `--headers pyav` when minimizing round trips matters.

### Known boundary problems

[LeRobot issue 5187](https://github.com/huggingface/lerobot/issues/5187) identified 12 datasets with probable file rollover errors and a separate Unitree H1 case. We selected all 13 deliberately. This reproduces a known failure pattern and cannot estimate its prevalence. The observed 63 out-of-range assignments affected 62 episodes. One episode has two affected cameras.

The previous reader passes a seekable stream with 256 KiB blocks to PyAV. The new reader checks simple MP4 layouts in at most eight 1 KiB windows per file. All 95 files met the sparse criteria. Bytes from MP4s alone fell from 68,460,472 to 478,081. The remaining 5,646,736 bytes came from identical metadata reads. The largest new audit needed 1,406,210 bytes.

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

The sparse reader handled 17 videos across two repositories. For the other 26 videos, `auto` first probed the layout and then used PyAV. Those four repositories cost slightly **more** bytes in auto mode. The speed and byte tradeoff depends on the file layout.

The two new findings are short camera intervals, with no proposed replacements. In [Grabette Tactile, pinned revision](https://huggingface.co/datasets/Voxel51/grabette-tactile-full-synced-48ep/tree/2486cbfea525dff54e0b5f2c76fec661dab05816), the second camera's declared spans each cover one frame less than the corresponding episode length at 50 fps.

| Episode | Declared length | `right_cam0` interval | `right_cam1` interval |
| ---: | ---: | --- | --- |
| 1 | 512 | [330, 842) | [330, 841) |
| 20 | 375 | [8205, 8580) | [8204, 8578) |

These are inconsistencies between declared intervals and row counts. The headers cannot tell us which physical sample, if any, was dropped. For the other five repositories a clean audit only establishes that these particular checks passed.

## Independent metadata checks

We ran [lerobot-dataset-lint V001 and V002](https://github.com/easyrider11/lerobot-dataset-lint/blob/e9027fa838b8c3d22b29da7cbdc04b020dac06b8/src/lerobot_lint/checks.py#L158-L176) against the same 19 revisions. Its video rules examined all **28,027 assignments and reported zero findings**. V001 checks file existence. V002 compares declared spans to lengths with 1.5 frames of tolerance. This explains both differences. The misassigned files exist and their declared spans look plausible. The two shorter Grabette spans are within V002's tolerance. RoboSnip uses a quarter-frame tolerance and checks bounds against the actual video headers.

We selected these two rules because they address the same assignments. The comparison omits unrelated linter checks. It measures detection on these examples and does not establish general recall or false-positive rates.

## Reproduce

Use a checkout with `python -m pip install .`. Output paths must be new. To try a single repository first, run the first command alone. The two full reader runs together accepted about 115.5 MB across 19 repositories, and the linter adds its own metadata reads.

```sh
python bench/boundaries.py --repo lerobot/aloha_mobile_wash_pan --out one.csv
python bench/boundaries.py --out both.csv
python bench/blocks.py

# Include V001/V002 for all 19 pins in an isolated environment.
uv run --no-project --with . \
  --with 'https://github.com/easyrider11/lerobot-dataset-lint/archive/e9027fa838b8c3d22b29da7cbdc04b020dac06b8.tar.gz' \
  python bench/boundaries.py --lint --out with-lint.csv
```

The experiment used Python 3.12.12, PyAV 19.1.0 and PyArrow 27.0.0 on Linux arm64. The script exits on disagreement between readers. Use the pinned CSV to reproduce the same cohort as rankings change.
