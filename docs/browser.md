# Audit a LeRobot dataset from your browser

[Open the inspector](https://sige0002.github.io/robosnip/) · [View the example data](../web/site/cases.js) · [Python audit](../README.md#catch-the-broken-reference) · [日本語](ja.md)

## Try a real dataset

1. Click **Try wash_pan** to read the pinned Mobile ALOHA dataset. Or paste a public Hub ID, such as `lerobot/aloha_mobile_wash_pan`, and click **Scan Hub**. You can use `owner/dataset@revision` or a standard Hugging Face dataset URL. A named revision is resolved to a commit before file reads.
2. Inspect episode 48, overhead camera. Its start frame is 52,800. File 000 contains exactly 52,800 frames, numbered 0 to 52,799. The whole requested interval falls outside it. File 001 starts with 1,100 unassigned frames. Drag the slider to see the correspondence.
3. Select **Save audit.json** to export the result. **Open audit.json** also accepts a report from the CLI. Reports can reveal task names, dataset names and file paths. Review before sharing.
4. Use the [Python verification procedure](../README.md#verify-a-correction-before-using-it) to test a candidate against an original recording. The browser checks intervals and sample counts. It cannot prove pixel identity or modify the source.

The public examples are saved findings at fixed revisions. Their evidence panels use the [separate decoded-frame experiments](evidence.md). A fresh header scan does not inherit that evidence. A new report may have the same interval and still need independent validation.

Use **Copy link** on a public example to share [a particular frame and unit](https://sige0002.github.io/robosnip/#wash-pan/48/cam_high?frame=1099&unit=s). Private reports have no share link.

The saved examples cover all 63 assignments from the [full comparison](evidence.md#all-13-recordings). Each **Compare RGB** and **Review** step shows the bytes received in one recorded CLI review and suggests a separate per-command limit with headroom. Both commands can transfer much more than the initial header scan. In particular UR5 exceeded a 256 MiB budget in testing. A different-trial count in the evidence panel comes from the nearest eligible v2.1 episode number with the same length and camera. When none exists the panel says so.

## Local folders and privacy

**Choose folder** needs a desktop browser with directory selection support. Choose the dataset root containing `meta/info.json`. The browser's chooser may describe the selection as an upload. The scanner uses local file handles and `File.slice`. The app makes no requests containing folder data, paths, reports, images or tokens.

- Local inspection reads metadata and small MP4 ranges. It skips the training tables in `data/` and does not decode video.
- **Scan Hub** and **Try wash_pan** explicitly contact Hugging Face and its file hosts. This discloses the requested public dataset and ordinary connection metadata. The scanner omits credentials. Use a local copy for gated or private data.
- The static site bundles its dependencies. The scanner includes [hyparquet](https://github.com/hyparam/hyparquet) for Parquet decoding. Licenses ship in [licenses.txt](https://sige0002.github.io/robosnip/licenses.txt). No API key or backend is required.

## Supported layouts

The browser accepts standard LeRobot v3.0 and v3.1 templates with constant-rate, single-video-track MP4s and standard episode Parquet files. It processes all cameras. It checks for off-grid timestamps, length mismatches, overlapping assignments and out-of-bounds frame intervals. Candidate rollover detection requires a matching unassigned prefix at the next file boundary. Assignments use half-open frame intervals.

The parser accepts a deliberately narrow [MP4 box layout](../web/src/mp4.js). It cross-checks the sample count, sample size table, duration and frame rate. It allows one separate `mp4a` audio track and a full-length video edit that compensates for encoder delay. Reordered frames must [cover the presentation grid exactly once](format.md#what-an-audit-checks). Fragmented files, multiple video tracks, signed composition offsets, multiple edits and unknown layouts stop the scan. It also stops on missing required files, unsupported compression, unresolved byte ranges and incomplete reads. Use the Python CLI's PyAV fallback for broader MP4 coverage. A file can pass these checks and still contain corrupt frames or incorrect labels.

The app limits accepted payload to 32 MiB and 500,000 episode-camera pairs per scan. It reads entire episode metadata shards, up to 128 MiB of declared uncompressed data per shard for the selected columns. It reads at most eight windows per MP4. Each is 1 KiB, except that one may grow to 128 KiB to verify the composition offsets. The Hub transport checks each 206 response against the requested range and never accepts a full MP4 in place of a partial response. A cancelled run or an error leaves the previous view visible with a status message.

## Measurements

Chromium 151 opened all [19 pinned revisions](../bench/browser.csv) through the inspector. We saved each report and compared it with the Python sparse audit. All entries outside the source transfer summary agreed.

| Reader on 13 known-problem pins | Episode-camera pairs | MP4s | Findings | Accepted payload bytes | Requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python with PyAV | 27,318 | 95 | 63 | 74,107,208 | 349 |
| Python sparse | 27,318 | 95 | 63 | 6,124,817 | 602 |
| JavaScript sparse | 27,318 | 95 | 63 | 8,746,257 | 587 |

The first 13 datasets were selected for known issues. The [six community datasets](headers.md#testing-six-more-repositories) include 26 MP4s that previously required PyAV. All 43 now pass the browser’s header checks. The two findings concern episode lengths.

| Reader on the six community pins | Episode-camera pairs | MP4s | Findings | Accepted payload bytes | Requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python with PyAV | 709 | 43 | 2 | 21,329,126 | 110 |
| Python sparse | 709 | 43 | 2 | 4,393,886 | 303 |
| JavaScript sparse | 709 | 43 | 2 | 4,393,886 | 298 |

Larger metadata shards cost more in the browser because it reads each whole shard. Counts refer to accepted response bodies and application fetch calls. Redirects, HTTP overhead, page assets, discarded responses and the resolution of an unpinned dataset ID are outside this benchmark. Results do not measure wall time.

## Build and reproduce

Run from a clone with Python 3.12 and Node 24. The browser app builds without Python. The offline parity tests also use the installed Python package to produce independent fixtures.

```sh
python -m pip install .
cd web
npm ci
npm test
npm run build
python -m http.server --bind 127.0.0.1 --directory dist 8080
```

Open [127.0.0.1:8080](http://127.0.0.1:8080). To rerun the actual network reads with the same scanner under Node, use `node replay.js` from `web/`. For all 19 pinned datasets, run `node replay.js --all`. Try `node replay.js Voxel51/grabette-tactile-full-synced-48ep` for a two-camera recording with composition offsets. The script checks counts and prints measured transfers. Browser cache behavior, retries and Hub responses can change the number of requests.

For a headless UI check, install `playwright` in a Python environment, run `python -m playwright install chromium` and use `python web/test/inspector_smoke.py web/dist` from the repository root. The test starts a loopback server, blocks outside requests, visits the 63 saved findings and exercises the mobile controls. Add `--folder PATH` to test a local RoboSnip synthetic fixture. Set `CHROMIUM_BIN` to select an existing Chromium binary.
