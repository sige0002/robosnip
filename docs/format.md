# Inputs, outputs and limits

## Python

```python
from robosnip import audit, capture, check_source, load, trim, unpack, write

root = "./recording"
report = audit(root, cameras=["wrist"])
print(report["excluded_episodes"])

doc = capture(root, 7, start=110, stop=140, focus=124, cameras=["wrist"])
write(doc, "issue.html")
saved = load("issue.html")
check_source(saved, root)
short = trim(saved, start=120, stop=130, hide_tasks=True)
unpack(short, "example")
```

For a public repository use a string such as `"lerobot/svla_so101_pickplace"`. To ensure a missing local directory is never interpreted as a repository ID, pass a `pathlib.Path` or an explicit `./` prefix. Remote calls pin the revision returned with `meta/info.json`. A full commit SHA can also be supplied. Local captures omit the directory name. Local data are not assigned a Hub revision.

## Dataset requirements

- [LeRobot v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) with `meta/info.json`, contiguous episode metadata files, standard `chunk-NNN/file-NNN` templates, zero-based episode IDs and MP4 video features. The reader recognizes version strings `v3.0` and `v3.1` with this layout. The public examples used v3.0.
- One constant-rate video track per MP4. Header checks expect a known sample count, a zero start and average rate within 0.001% of the declared fps. A variable-rate recording may have the correct average and still be out of scope.
- For `clip`, each selected episode needs a single data shard, scalar `episode_index`, `frame_index`, `index`, `timestamp` and a finite vector of `action` or `observation.state` values. Missing or inconsistent channel names get positional labels. Different vector widths are allowed. No claim of association is made between the two signal groups.
- For `audit`, no data rows or action fields are required. Use the full, current episode tables. A partial export or missing referenced file can abort a check. The CLI returns 2 and leaves no successful report in that case.
- For `--compare-v2`, use a public v2.1 revision of the same repository with standard per-episode paths, the same frame rate, episode count and numbering. It is a reference for comparison only. The clip reader does not accept v2 input.
- Use self-contained local roots. Symlinks that resolve outside the root are rejected. Materialize a Hub cache snapshot into a normal folder first. Folder and camera components use letters, digits, dots, underscores and hyphens.

## Clip timing

`--frames START:STOP` selects episode frame indices including START and excluding STOP. With only `--at F` the window starts about one second before F and ends about one second after it, clipped at the episode edges. With neither argument, the first two seconds are selected. Add `--camera wrist` repeatedly to choose cameras. An exact feature key takes precedence over a unique suffix.

Every selected Parquet row must exist in order. Its global index must agree with the episode interval. The timestamp must be within a quarter frame of `frame_index / fps`. We seek backwards to an MP4 keyframe, decode forward and check every presentation timestamp against `from_timestamp + row.timestamp` with the same quarter-frame tolerance. Each clip contains both clocks. This catches a failed seek or inconsistent timestamps. It cannot detect a recording shifted consistently in both metadata and content.

Images are independent WebP previews at quality 72 with a default longest side of 480 pixels. `--width` accepts 96–1920. Images are never enlarged at export. `--lossless` stores full decoded RGB as PNG, preserving decoded pixels. It does not embed the original video bitstream. The underlying source may already be lossy. Per-camera hashes cover full-size decoded RGB bytes before resizing. For even-sized YUV420P and YUVJ420P frames we also hash the decoded YUV array in plane order without row padding.

## What an audit checks

`audit` reads the declarations for every selected camera and compares the assigned intervals with the MP4 sample counts. It reports endpoints off the fps grid by more than a quarter frame, duration or length inconsistencies, overlapping assignments and intervals that run past the end. Overlaps implicate both episodes. It does not perform a full decode, prove that a file is uncorrupted, find all gaps or identify plausible but swapped episodes.

The default `--headers auto` reads MP4 boxes directly. It expects a nonfragmented MP4 with one constant-rate video track. It can ignore one separate audio track identified by a sound handler, sound media header and single `mp4a` sample description. Audio timing and content are outside the audit. It cross-checks the [time-to-sample](https://developer.apple.com/documentation/quicktime-file-format/time-to-sample_atom/time-to-sample_table) count (`stts`), the [sample-size](https://developer.apple.com/documentation/quicktime-file-format/sample_size_atom) count (`stsz`), media duration and timescale (`mdhd`). The reader skips sample sizes, chunk offsets and media data by length. Small ranges can include neighboring bytes. These checks cannot prove that an individual compressed sample is decodable.

For reordered frames, the reader checks the entire version-0 composition offset table (`ctts`). A single normal-speed video edit (`elst`) may cancel encoder delay. Its duration must cover the full video, rounded up to movie ticks as in [FFmpeg’s MP4 writer](https://github.com/FFmpeg/FFmpeg/blob/master/libavformat/movenc.c). The movie and video track durations must agree. The first sample must present at zero.

Each run of equal offsets shifts a continuous block of frame numbers by `(offset - edit_start) / sample_duration`. This must be an integer. After sorting by presentation time the blocks must tile `[0, sample_count)` exactly once. For example, the decode sequence `0, 3, 1, 2` covers all four frames. A sequence of `0, 3, 1, 1` has the right count but repeats frame 1 and skips frame 2. The sparse reader rejects it. Memory scales with offset runs, without allocating a slot for every frame.

An unsupported layout, such as a signed composition table, multiple edits, additional tracks or more than eight required windows, falls back to PyAV. PyAV checks the frame count, average rate and zero start. It does not perform this full grid test. Conflicting sample counts, invalid presentation grids in supported tables, invalid ranges or transport errors stop the audit. Use `--headers sparse` to stop rather than fall back, or `--headers pyav` to use the previous demuxer path throughout. Each entry in `files` records the reader used. The byte budget applies to all probes, including unsuccessful ones.

If a complete final interval starts at EOF, the audit looks at the next sequentially numbered file. A prefix of exactly the same length before the following episode is evidence for a possible rollover. When the final episode in the dataset is affected, it probes one immediate successor, which can be a completely unreferenced file. A missing optional successor yields no candidate.

Only the optional `--compare-v2` step decodes potential replacements and the corresponding old episode. A full match requires every frame to have the expected local time, size and RGB digest. A mismatch can reflect different encodings. With `--overlay`, only fully matched assignments are changed in exported tables. Other findings stay in `changes.json`. See [review procedure](evidence.md#review-a-proposed-overlay).

## Review an overlay

```sh
robosnip review owner/dataset proposed --out reviewed.json
```

In Python, call `robosnip.review("owner/dataset", "proposed")`. The manifest must name that public dataset and two immutable revision IDs. Check those pins before running the command. The reviewer obtains file paths, sample counts and changed intervals from the original sources, repeats every claimed RGB comparison and regenerates the tables. It requires byte-for-byte equality, including the Parquet encoding. If a file looks correct but fails this check, reproduce with the same PyArrow version recorded in the export. A digest copied from the manifest alone cannot make an edited table pass.

Keep the review output outside the proposal. The directory must contain exactly the manifest and the expected files, with no links. Review checks every camera in the original metadata even when the author selected one. The final pass reads the regenerated metadata in memory and reuses only the fresh header counts from that review. `original_findings` is the count before substitution. `verified_changes`, `compared_frames`, `findings` and `excluded_episodes` describe the proven changes and any issues remaining afterward. No checkout is modified or created.

A successful review demonstrates consistency with the two named snapshots. It cannot identify who created the overlay, certify physical synchronization or establish that the reference labels are accurate. A partial proposal can pass the pixel checks while leaving other assignments unresolved.

## Verification and privacy

`verify` reads the embedded data and checks the SHA-256 checksum and byte-for-byte agreement with the installed viewer template, without executing scripts. This requires the same viewer version. A checksum catches accidental changes. Anyone can recompute it. Treat third-party HTML as executable content. Open files only from sources you trust.

`verify --against` additionally compares the recorded data and encoded pictures against the specified dataset. A newer decoder, color converter or WebP encoder can yield a strict mismatch. For example, PyAV 14 and 19.1 produced identical YUV samples but different RGB hashes on an SO-101 clip. The report stores PyAV, libswscale and Pillow versions to aid diagnosis. Verification never contacts a dataset based solely on the contents of an HTML file.

The standalone viewer and `unpack` are offline. The viewer has no analytics or remote libraries. `trim` carries only the selected rows and pictures into a new document, drops the parent transfer ledger and optionally removes task descriptions. It retains channel names, source ID, pin, camera paths, full vectors, episode IDs and timestamps. It does not redact faces, locations or screens within images. Check permission to share recordings and inspect the exact artifact.

## Resource use

- Network budget defaults to 64 MiB per command. It covers accepted response data, including partially read bodies on failed attempts and any v2 comparison. It excludes redirects, headers, transport overhead and dependency installation. It is not a billable traffic cap. Local reads have no transfer budget.
- Sparse MP4 probes read at most eight windows per video. Windows are 1 KiB, except that one may expand to 128 KiB for the composition offset entries (16,384 runs). Other remote reads use 256 KiB blocks within each open file. The sequential v2 check uses 2 MiB blocks. Large row groups, long GOPs and network round trips can make a small clip expensive. Files must support byte ranges or fit the first requested block. If a budget is exhausted, narrow the views or explicitly raise `--max-mib`.
- Clip limits are 1,800 camera frames, 96 MiB of base64 images and 128 MiB of HTML. Large reports can use substantially more RAM when decoded or opened in a browser. The viewer can skip frames during playback. Step manually to inspect each one.
- CLI outputs use new paths. `audit --strict` returns 3 for findings in the original dataset, including when a proposed overlay was written. `review` returns 3 if any findings remain after applying the proposed metadata in memory. Invalid input, verification failures and read errors return 2. Other successful commands return 0.
