# Do the three-camera results repeat?

[First study](../windows.md) · [Frozen settings](plan.txt) · [Source files](multiview.json) · [Per recording](multiclock.csv) · [Per start](residuals.csv) · [Image and command checks](batch-check.csv)

After publishing [0.5.0](https://github.com/sige0002/robosnip/tree/fca0c970096c7b4f4cf5187b8f6440639322f38f), we ran the same selector on records 033–064 in manifest order without replacements. No recording was used in the earlier three-camera study. Each contributed one camera to an earlier single-camera study. We added the other two cameras and kept the previous settings. The 32 episodes total 1,253,163,463 bytes. They contain 8,927 robot rows, of which 7,950 were active and uniquely matched on all three sensors.

We required eight rows at 250 ms intervals. The worst absolute deviation on **each** of three image clocks and policy time must meet the threshold. The four clocks are relative to their own initial values. Every method used the same 6,010 possible starts.

| Tolerance | Policy alone | Best single clock per clip | Best nearest candidate per step | RoboSnip |
| ---: | ---: | ---: | ---: | ---: |
| 40 ms | 2,833 | 3,450 | 3,563 | 3,563 |
| 49 ms | 2,843 | 3,616 | 3,738 | 3,738 |
| 50 ms | 4,002 | 4,935 | 5,188 | 5,188 |
| 51 ms | 5,951 | 5,982 | 5,996 | 5,996 |
| 60 ms | 5,960 | 5,987 | 6,001 | 6,001 |

At 50 ms, the shared selector kept more starts than policy-only in all 32 recordings. The extra 1,186 starts had a median reduction of **0.316 ms**, with 674 improvements at most 1 ms. At 51 ms only 45 additional starts remained. The simple per-step control tied again. A change this sensitive to time precision warrants a tolerance sweep on your own data.

Flooring the absolute camera timestamps to milliseconds led to 5,963 apparent passes at 50 ms. When scored on the original clocks those same choices passed 4,884 times.

We also reran the RGB and command checks on the streamed output. All 124,512 RGB selections (21,549 distinct) matched sequential decoding of 26,685 frames. Direct HDF5 indexing matched all 41,504 sampled rows and 134,267 command rows including both endpoints. Starts overlap. No task or training outcomes were measured.

## Reproduction

Use a clean copy of the benchmark scripts with this group's manifest. The commands read the downloaded cache after the first step. To reproduce 49 and 51 ms, count entries in each column of `residuals.csv` at or below 49,000,000 and 51,000,000 ns.

```sh
python -m pip install '.[droid]'
work=$(mktemp -d)
cp bench/svo/*.py bench/svo/repeat/multiview.json "$work/"
python "$work/multiclock.py" "$work/cache" --download > "$work/multiclock.csv"
python "$work/sensitivity.py" "$work/cache" > "$work/residuals.csv"
python "$work/pixels.py" "$work/cache" "$work/hashes" --workers 4
python "$work/batch_check.py" "$work/cache" "$work/hashes" --stream --workers 4 > "$work/batch-check.csv"
for name in multiclock residuals batch-check
do
    cmp "bench/svo/repeat/$name.csv" "$work/$name.csv"
done
```
