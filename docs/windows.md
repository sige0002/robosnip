# Get complete clips on the recorded clocks

[Try the interactive study](https://sige0002.github.io/robosnip/windows.html) · [Raw data and measurement protocol](../bench/svo/windows.md) · [One-camera extraction](svo.md)

A world model may need eight views of an action at 4 Hz. For a robot with several cameras, using each camera's nearest frame independently can give different action rows. Selecting by robot time alone can miss the image cadence. RoboSnip selects one row per step and limits the **largest** time error across all supplied clocks. It works on already joined CSV or Parquet data and on raw DROID episodes.

## Try two clocks in a CSV

```sh
python -m pip install 'git+https://github.com/sige0002/robosnip.git'
printf 'a_ns,b_ns\n0,0\n50000000,105000000\n65000000,120000000\n95000000,180000000\n130000000,220000000\n' > clocks.csv
robosnip windows clocks.csv --clock a_ns --clock b_ns --count 2 --step-ms 100 --within-ms 40 --out choices.json
```

For the clip starting at row 0, the nearest rows at 100 ms are 3 on clock A and 1 on clock B. They miss the other clock by 80 and 50 ms. The shared choice, **row 2**, misses by 35 and 20 ms. Both are within budget. The [test](../tests/test_windows.py) includes this synthetic case and a search over all possible choices for 400 small randomized inputs.

For real data supply integer nanoseconds, including for Unix times. The CLI takes integer milliseconds for the interval and tolerance. Defaults are 8 rows, 250 ms apart with ±50 ms allowed. Use a new output path.

```sh
robosnip windows joined.parquet --clock wrist_ns --clock front_ns --clock decision_ns \
  --episode-column episode_index --valid usable --count 8 --step-ms 250 --within-ms 50 --out clips.json
```

Inputs must already have **one row per joint observation and action**. Never join unrelated records by row count. Set `--episode-column` when several trials share a table. Omit it only for a single sequence. A false `--valid` flag (0 or false), episode change or non-increasing timestamp on any stream breaks a sequence. No clip can bridge it. `--strict` returns 3 if no complete clip exists.

The JSON lists windows by their first row. `rows` contains the zero-based indices in the original input. `peak_ns` is the maximum absolute deviation. `excluded` gives a reason for every other start.

| Reason | What happened |
| --- | --- |
| `invalid` | Row marked unusable or missing an unambiguous DROID match |
| `short` | Too few consecutive valid rows or at least one clock ends before the last grid point |
| `timing` | At least one target has no row meeting all the time budgets |
| `distinct` | Suitable rows exist individually but cannot be selected in strictly increasing order |

```python
from robosnip import plan_clips

plan = plan_clips(
    {"a": [0, 50, 65, 95, 130], "b": [0, 105, 120, 180, 220]},
    count=2,
    step_ns=100,
    tolerance_ns=40,
)
print(plan.windows[0])  # Window(rows=(0, 2), peak_ns=35)
```

`valid` accepts one boolean per row and `episodes` accepts one episode ID per row. Each timestamp sequence may have its own constant origin. For step j and interval h, the error in a stream is `timestamp[row] - timestamp[start] - j*h`. This tests relative cadence. A fixed sensor offset cancels out. Check [input availability and inter-camera spread](timing.md) separately. This is an offline selector with access to future observations.

For one target the largest signed residual increases with row number. The opposite of the smallest decreases. The minimum of their maximum is at one of the two rows surrounding their crossing. We use binary search and prefer earlier ties. When adjacent targets would reuse the same row, we find the smallest feasible integer error budget by binary search. At each budget the acceptable rows form intervals. Choosing the earliest legal row after the previous one leaves maximum room for later choices. No padding or interpolation is involved.

## Raw DROID to NumPy or PyTorch

Use [this 9.8 MB episode](svo.md#run-a-98-mb-example) for a single camera or obtain three cameras and their trajectory from the pinned 18.47 MB example below. These two commands run from a repository checkout. They download public files only with `--download`.

```sh
python -m pip install '.[droid]'
python bench/svo/loader_speed.py cache --download --repeats 0
robosnip windows cache/001 --out windows.json
```

Three-camera recording 001 gives 46 complete starts at the default settings. The first clip uses robot rows 8, 11, 15, 18, 22, 25, 29 and 33. Its maximum clock error is 37 ms. The JSON includes the source hashes and per-camera frame IDs. No MP4, PNG, GPU, PyTorch or ZED SDK is required.

```python
from robosnip.svo import DroidClips

clips = DroidClips("cache/001", count=8, step_ms=250, within_ms=50)
print(len(clips), clips.cameras, clips.omitted_cameras)
item = clips[0]
print(item["rows"], item["peak_ns"], item["sample_ids"])
print(item["rgb"][clips.cameras[0]].shape)  # (8, 126, 224, 3)
print(item["action"]["joint_position"].shape)  # (8, 7)
commands = clips.between(0)
print(commands["action"]["joint_position"].shape)  # (26, 7), endpoints included
print(commands["sample_offsets"])
```

- Pass a raw episode folder, or one `.svo` and `trajectory="trajectory.h5"`. Every supplied camera participates along with `policy_start`. We check the [unique IMAGE clock join](svo.md#interpret-a-shift) and require active, uniquely matched rows throughout the interval. Omitted cameras are listed. `unindexed` names any files with only a complete recorded prefix. The input must remain immutable. Indexing scans every supplied packet and loads the numeric robot columns into memory. Decoding checks the packets it reads.
- The output includes `clocks_ns`, `sample_ids`, `rows`, `peak_ns`, `rgb`, `action` and `observation/robot_state`. The latter two map immediate numeric scalar and vector names to source values. An action is the command recorded on that row. It is **not** a pose delta integrated to the next sampled image. `between(i)` returns every command and robot state in the full inclusive interval without reading images. For consecutive half-open command segments use `sample_offsets[j]:sample_offsets[j+1]`.
- Images are unrectified uint8 RGB arrays in time, height, width, channel order. The default is the left eye cropped before bilinear resize. Use `eye="right"` or `size=(1280, 720)` for the native dimensions. No calibration or color matching to released MP4s is asserted.
- Iterate directly with `for item in clips` for one forward pass that releases resized images after last use. `clips[i]` supports random access. Repeated individual reads can repeatedly decode the same HEVC prefix. A batched read coalesces requests within the batch. Large batches at full size can exhaust memory. The stream and batch paths preserve duplicate output requests as independent arrays.

With a compatible PyTorch installation, a [map-style DataLoader](https://docs.pytorch.org/docs/stable/data.html) can use the batched hook.

```python
from torch.utils.data import DataLoader

batch = next(iter(DataLoader(clips, batch_size=4, shuffle=False, num_workers=0)))
print(batch["rgb"][clips.cameras[0]].shape)  # [4, 8, 126, 224, 3]
```

We tested PyTorch 2.15.0 with zero and two spawned workers. DataLoader batches can re-decode across batch boundaries. Use direct iteration for a sequential export. This API holds a single episode. Split train and validation sets by episode before constructing overlapping clips.

## How much does selection change?

On 32 recordings there were **4,959** eligible starts at 4 Hz. At ±50 ms, choosing by policy time alone kept 2,858. The shared search kept 4,069. Testing the nearest candidates from each clock at each step also kept 4,069. Most of the additional starts improved peak error by at most 1 ms. At ±51 ms the gap to policy time fell to 40 starts. [Change the allowance](https://sige0002.github.io/robosnip/windows.html) before deciding whether to change your pipeline. A rise in the number of overlapping windows does not establish better learning or a comparable increase in independent data.
