# One robot row for three views and an action

[See which rows change](https://sige0002.github.io/robosnip/windows.html) · [Use the loader or a CSV](../../docs/windows.md) · [Study plan](multiview-protocol.md) · [Inputs with hashes](multiview.json)

We sampled **32 recordings** in published order from the [128-file study](README.md). We retrieved all other cameras named by those trajectories. This is a convenience sample with 96 raw cameras and 32 robot logs (1,172,685,434 bytes). These recordings overlap the previous study. The task is offline extraction of eight distinct observations at 4 Hz. No interpolation, padding, retries with looser limits, or skipping a gap in the action stream.

For each stream, subtract its own time at the first row and compare the result to 0, 250, …, 1750 ms. Use three SVO IMAGE clocks and one HDF5 policy start clock. The score is the maximum absolute error over all 32 comparisons. A constant lag between cameras cancels out. This metric cannot establish simultaneous exposure or online availability.

Of 8,307 robot rows, 7,271 were active and uniquely joined to all cameras. **4,959 starts** had enough continuous data to cover the grid. Here is how many passed for each selection method. All methods were scored on the same four clocks.

| Choice | ±40 ms | ±50 ms | ±60 ms |
| --- | ---: | ---: | ---: |
| Nearest on the first serial | 1,364 | 2,653 | 4,656 |
| Nearest on policy time | 1,873 | 2,858 | 4,909 |
| Best of four entire single-clock clips | 2,355 | 3,830 | 4,938 |
| Smallest sum of absolute errors per step | 2,379 | 3,334 | 4,935 |
| Best of the four nearest rows at each step | 2,447 | 4,069 | 4,943 |
| RoboSnip, smallest possible worst error | 2,447 | 4,069 | 4,943 |

[Full controls by recording](multiclock.csv) include fixed steps of 15 and 4 rows (zero passes each at 50 ms), rounding 3.75 times the step index (one), and the other two cameras (2,605 and 2,657). The per-step shortcut tied here. A [five-row example](../../docs/windows.md#try-two-clocks-in-a-csv) shows where it misses. We also checked against enumerating every candidate row for these separated target bands.

## How robust is that difference?

We repeated the comparison on [32 more recordings](repeat/). The three-camera and policy selection kept 5,188 of 6,010 starts at 50 ms. Policy time alone kept 4,002. The best of four per-step candidates tied at 5,188. At 51 ms the gain over policy time shrank to 45 starts.

**748 of 1,211** additional starts at 50 ms gained at most 1 ms over policy selection. The median improvement was 0.269 ms. At 49 ms the counts were 1,891 and 2,636. At 51 ms they were 4,901 and 4,941. Flooring absolute camera stamps to milliseconds before choosing makes 4,919 starts appear to pass at 50 ms. Only 3,772 of those choices pass when scored on raw timestamps. Use the resolution that matches your input and test your own tolerance. These clips overlap. No downstream training gain has been measured.

The [per-start table](residuals.csv) is in nanoseconds. The [interval sweep](rates.csv) covers seven step sizes at 31 tolerances. The checks beyond the planned 250 ms step and 40, 50 and 60 ms limits were exploratory.

The viewer uses recording 018, start 370 (50.137 to 49.868 ms) and 012, start 464 (83.196 to 49.721 ms), chosen to show the median and maximum improvements among additional starts. [Images](gallery.json) from [DROID](https://droid-dataset.github.io/), Khazatsky et al., RSS 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted the left eye, resized to 352 × 198, encoded JPEGs and added row and timing labels to the display. Original paths and checksums are in [the manifest](multiview.json).

## Verify the decoded training samples

We decoded all 24,825 source frames as contiguous HEVC, then cropped and resized to 224 × 126. Both the batch loader (32 clips at a time) and direct iteration matched the sequential control for **97,656 RGB selections** across 4,069 windows (19,155 distinct images). We checked numeric action and robot state arrays against direct HDF5 indexing for 32,552 sampled rows and 104,999 rows including intervening commands and both endpoints. See [per-recording counts](batch-check.csv). Both paths use the same codec library. This checks indexing, seeking, pixel agreement and command alignment.

| Method on 001, 46 clips | Median seconds | Decoded frames | RGB conversions |
| --- | ---: | ---: | ---: |
| One indexed read per clip | 81.266 | 11,025 | 1,104 |
| Batches of eight | 13.273 | 1,578 | 618 |
| Buffer the decoded episode first | 3.817 | 378 | 378 |
| Iterate in order, release frames after last use | 3.681 | 375 | 327 |

[Three runs](loader-time.csv) in randomized order on a shared CPU with variable load. Timings include hashing the outputs and exclude downloading and initial indexing. Frame counts come from restart spans and requested frames. All outputs had identical signatures. The main cost is repeatedly decompressing overlapping spans. Buffering also works well for a short recording. These numbers do not predict training throughput or compare decoder libraries.

## Reproduce from the repository root

```sh
python -m pip install '.[droid]'
python bench/svo/multiclock.py cache --download > results.csv
python bench/svo/sensitivity.py cache > residuals.csv
python bench/svo/rate_sweep.py cache > rates.csv
python bench/svo/pixels.py cache hashes --workers 4
python bench/svo/batch_check.py cache hashes > batches.csv
python bench/svo/batch_check.py cache hashes --stream > stream.csv
cmp batches.csv stream.csv
python bench/svo/loader_speed.py cache --id 001 --repeats 3
# Optional with PyTorch installed
python bench/svo/torch_check.py cache/001
```

The [PyTorch check](torch_check.py) uses repeated and reordered clips with zero and two spawned workers. We ran it on 001 and on the small one-camera example with PyTorch 2.15.0. To rebuild the public examples use `python bench/svo/gallery.py cache bench/svo/gallery.json` and `node web/build.js`.
