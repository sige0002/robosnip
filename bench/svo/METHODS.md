# Checking DROID camera exports

A camera and a robot log can both have 193 records and disagree at **all 193 positions**. For `CLVR-success-19-0-16787047.svo`, HDF5 rows 0–191 match video frames 1–192. The first frame and last row have no partner. Run this example from the repository root. Install FFmpeg and ffprobe for the comparisons.

```sh
python -m pip install '.[droid]'
export PYTHONPATH=src
out="$(mktemp -d)"
python bench/svo/reproduce.py cache --case shift --download --pixels --out "$out/shift.csv"
```

## Reproduce all tables

The main set uses [122 camera files](pins.json) and 87 HDF5 logs, totaling 1,672,095,039 bytes. The [extra references](references.json) and one additional HDF5 log use up to 202,726,665 more bytes. The scripts check SHA-256 and fetch missing files only on request. Omit `--download` and `--fetch` to reuse a populated cache offline.

```sh
python bench/svo/reproduce.py cache --download --pixels --out "$out/export.csv"
for table in streams ffmpeg hashes
do
    python bench/svo/independent.py cache "$table" > "$out/$table.csv"
done
for table in compact sidecars
do
    python bench/svo/independent.py cache "$table" --fetch > "$out/$table.csv"
done
python bench/svo/errors.py cache > "$out/errors.csv"
python bench/svo/inventory.py --live > "$out/inventory.csv"
```

The optional `--live` command checks eight public listings. It rejects changes to the SHA-256 of the sorted paths, generations and sizes.

### Optional upstream integration

Review the pinned [sampling function](https://github.com/darrobcker/vjepa2/blob/e753ba15a6b4972cb1c73682546cd95f3e6536cb/app/vjepa_droid/temporal.py) and [MP4 reader](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/camera_utils/recording_readers/mp4_reader.py) before opting in. Each `--upstream` command executes the selected Python file locally after checking its SHA-256. Only the reader needs OpenCV.

```sh
curl -qfsSL 'https://raw.githubusercontent.com/darrobcker/vjepa2/e753ba15a6b4972cb1c73682546cd95f3e6536cb/app/vjepa_droid/temporal.py' -o "$out/temporal.py"
python bench/svo/independent.py cache planner --upstream "$out/temporal.py" > "$out/planner.csv"
python -m pip install opencv-python==4.14.0.94
curl -qfsSL 'https://raw.githubusercontent.com/droid-dataset/droid/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/camera_utils/recording_readers/mp4_reader.py' -o "$out/mp4_reader.py"
OPENCV_FFMPEG_THREADS=2 python bench/svo/independent.py cache reader --fetch --upstream "$out/mp4_reader.py" > "$out/reader.csv"
```

## Results

| Set | Cameras | HDF5 rows | Same index, unique | Shifted, unique | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot | 18 | 4,923 | 4,278 | 634 | 11 |
| Additional check | 104 | 29,397 | 29,293 | 0 | 104 |

[Rows](streams.csv) count once per camera. The pilot includes known exceptions. In the timing holdout, exclude pilot cameras and files over 40,000,000 bytes. Within each lab and outcome, take the first four cameras ordered by SHA-256 of `bytes.fromhex("20261228") + filename.encode() + serial.encode()`, using the HDF5 filename. Only two pilot streams had shifts. This sample cannot establish prevalence.

The independent parser follows 119 footer indexes and walks complete records in three unindexed files. It verifies both clocks, joining `ns // 1_000_000` to [DROID image time](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/camera_utils/camera_readers/zed_camera.py#L150-L189) only for unique pairs. Of 115 unresolved rows, 113 lack a frame and two share a timestamp. Active rows exclude `skip_action`.

For [478 shifted active rows](errors.csv), `image_error_ms` subtracts the matched image time from the same-index image time. The median absolute error was 67 ms, the maximum 467 ms. Of these, 422 exceeded 50 ms and 45 exceeded 100 ms.

- In CLVR, all 147 same-index frames belong to the preceding HDF5 row.
- In WEIRD, all 331 belong to the next row. Its camera read began 48–72 ms after the requested row’s `policy_start`. The matched read ended 2–22 ms before it. For row 340, frame 340 belongs to row 341. Frame 339 matches row 340.

Each `minus_policy_ms` column uses the requested row’s policy start. These are recorded times. They cannot establish sensor exposure or actuator latency.

- A [ten-line parser](independent.py) recovered [all 34,207 timestamps and HEVC payloads](compact.csv). It and RoboSnip rejected three additional files ending mid-frame. A clean boundary cannot prove the recording was complete.
- Treating each SVO as HEVC gave [122 successful FFmpeg exits](ffmpeg.csv) and 34,204 frames. In the three short decodes, stripping container bytes restored one frame each. SHA-256 over YUV420P confirmed the other [822 frames in order](hashes.csv). FFprobe returned no packet timestamps.
- The [PR #184](https://github.com/facebookresearch/vjepa2/pull/184) clock function accepted [118 exports](planner.csv) with 33,423 matching rows and 30,096 starts for eight images at 4 Hz, 50 ms tolerance and 250 ms maximum gap. Two had no valid clip. Two failed alignment. Explicitly assuming row alignment admitted the 193-row counterexample.
- All [1,660 timestamps](sidecars.csv) from seven published JSON files matched. Five cameras were outside the main set. In [eight episodes](inventory.csv), 15 of 21 `<serial>.mp4` files lacked the expected JSON. The default reader split the other six into 640-pixel halves. We excluded 12 separate `-stereo.mp4` files. On 24 new exports, [DROID’s reader](reader.csv) returned the expected time and two 1280×720 eyes for 6,319 frames. We skipped two frames without unique matches. No full training loader ran.

No left-eye luma plane matched exactly in 5,733 same-index comparisons against released single-eye MP4s. Re-encoding alone can change pixels. Applying new timestamps to existing MP4s remains unverified.

[Stereolabs](https://hub.docker.com/r/stereolabs/svo-conversion-tool) also offers CPU conversion, including SVO2. Its documentation lists H.264/H.265 encoding and automatic in-place repairs. We did not run the [amd64 image](https://hub.docker.com/layers/stereolabs/svo-conversion-tool/latest/images/sha256-685a96482104fdbd0d30d6871c4d6c71f4392db1b0c10b23de6034d1f7497b79).

Runs used Linux arm64, Python 3.12.12, PyAV 19.1.0, h5py 3.16.0, NumPy 2.5.5 and FFmpeg 6.1.1-3ubuntu5+esm7. Subprocess wall times, diagnostics and decoding may vary.
