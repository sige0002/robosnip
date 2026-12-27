import { parquetMetadata, parquetSchema, parquetReadObjects } from "hyparquet";
import { json, LIMIT } from "./source.js";
import { countFrames } from "./mp4.js";

const dataPattern =
  "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet";
const videoPattern =
  "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4";
const idx = (i) => String(i).padStart(3, "0");
const videoPath = (camera, chunk, file) =>
  "videos/" + camera + "/chunk-" + idx(chunk) + "/file-" + idx(file) + ".mp4";
const fields = ["chunk_index", "file_index", "from_timestamp", "to_timestamp"];
function index(x) {
  if (typeof x === "bigint") x = Number(x);
  if (!Number.isSafeInteger(x) || x < 0)
    throw Error("Invalid integer in episode metadata.");
  return x;
}
function seconds(x) {
  if (typeof x === "bigint") x = index(x);
  if (!Number.isFinite(x) || x < 0)
    throw Error("Invalid timestamp or frame rate.");
  return x;
}
function round(x) {
  // Match Python's tie-to-even rule.
  const lower = Math.floor(x);
  return x - lower === 0.5 && lower % 2 === 0 ? lower : Math.round(x);
}
async function whole(source, path) {
  const { bytes, size } = await source.read(path, 0, LIMIT);
  if (bytes.byteLength !== size)
    throw Error("Metadata exceeds browser read budget.");
  return bytes;
}
function validate(meta) {
  const { features, fps } = meta;
  if (
    !["v3.0", "v3.1"].includes(meta.codebase_version) ||
    meta.data_path !== dataPattern ||
    meta.video_path !== videoPattern
  )
    throw Error(
      "Expected standard LeRobot v3.0 or v3.1 MP4 and Parquet layout.",
    );
  const total = index(meta.total_episodes),
    group = index(meta.chunks_size ?? 1000);
  const cameras = Object.keys(features).filter(
    (k) => features[k]?.dtype === "video",
  );
  if (
    !group ||
    !total ||
    !seconds(fps) ||
    fps > 1000 ||
    !cameras.length ||
    cameras.some(
      (c) => !/^[a-zA-Z0-9_.-]{1,150}$/.test(c) || c === "." || c === "..",
    )
  )
    throw Error("Check episode count, FPS and camera names in meta/info.json.");
  if (total * cameras.length > 500000)
    throw Error("More than 500,000 camera assignments. Use the CLI.");
  return { fps, total, group, cameras };
}

async function collectIntervals(
  source,
  { total, group, cameras, fps },
  progress,
) {
  const columns = [
    "episode_index",
    "length",
    ...cameras.flatMap((c) => fields.map((k) => "videos/" + c + "/" + k)),
  ];
  const seen = new Set(),
    spans = new Map();
  for (let n = 0; seen.size < total; n++) {
    const path =
      "meta/episodes/chunk-" +
      idx(Math.floor(n / group)) +
      "/file-" +
      idx(n % group) +
      ".parquet";
    progress("Reading episode table " + (n + 1));
    const file = await whole(source, path);
    const metadata = parquetMetadata(file),
      count = index(metadata.num_rows);
    const names = parquetSchema(metadata).children.map((c) => c.element.name);
    if (
      !count ||
      count > total - seen.size ||
      new Set(names).size !== names.length ||
      columns.some((k) => !names.includes(k))
    )
      throw Error("Invalid episode table: " + path);
    const selected = new Set(columns);
    let decoded = 0;
    for (const g of metadata.row_groups)
      for (const c of g.columns) {
        const m = c.meta_data;
        if (!m || c.file_path)
          throw Error("External Parquet data is unsupported.");
        if (!selected.has(m.path_in_schema[0])) continue;
        decoded += index(m.total_uncompressed_size);
        if (
          decoded > 128 * 1024 ** 2 ||
          index(m.num_values) > count ||
          m.path_in_schema.length !== 1
        )
          throw Error("Unexpected column size in " + path);
      }
    const rows = await parquetReadObjects({ file, metadata, columns });
    if (rows.length !== count) throw Error("Partial metadata read.");
    for (const row of rows) {
      const episode = index(row.episode_index),
        length = index(row.length);
      if (!length || episode >= total || seen.has(episode))
        throw Error("Duplicate or invalid episode " + episode);
      seen.add(episode);
      for (const camera of cameras) {
        const [c, v, lo, hi] = fields.map(
          (k) => row["videos/" + camera + "/" + k],
        );
        const chunk = index(c),
          number = index(v),
          name = videoPath(camera, chunk, number);
        if (!spans.has(name))
          spans.set(name, { path: name, camera, chunk, number, runs: [] });
        const start = seconds(lo),
          stop = seconds(hi);
        const a = start * fps,
          b = stop * fps,
          first = index(round(a)),
          end = index(round(b));
        spans.get(name).runs.push({
          episode,
          length,
          first,
          end,
          start,
          stop,
          onGrid:
            Math.abs(a - first) <= 0.25 &&
            Math.abs(b - end) <= 0.25 &&
            Math.abs(b - a - length) <= 0.25,
        });
      }
    }
  }
  const items = [...spans.values()].sort((a, b) =>
    a.camera === b.camera
      ? a.chunk - b.chunk || a.number - b.number
      : a.camera < b.camera
        ? -1
        : 1,
  );
  for (const item of items) item.runs.sort((a, b) => a.first - b.first);
  return items;
}

function inspect(item) {
  const { runs, camera, path, frames } = item;
  const overlap = new Map();
  let prior;
  for (const run of runs) {
    if (prior && prior.end > run.first) {
      if (!overlap.has(prior.episode)) overlap.set(prior.episode, run.episode);
      if (!overlap.has(run.episode)) overlap.set(run.episode, prior.episode);
    }
    if (!prior || run.end > prior.end) prior = run;
  }
  const findings = [];
  for (const { episode, first, end, length, start, stop, onGrid } of runs) {
    const reasons = [];
    if (!onGrid || end - first !== length) reasons.push("clock_or_length");
    if (overlap.has(episode)) reasons.push("overlap");
    if (end > frames) reasons.push("past_end");
    if (!reasons.length) continue;
    const issue = {
      episode,
      camera,
      path,
      reasons,
      first,
      end,
      video_frames: frames,
    };
    if (overlap.has(episode)) issue.overlap_example = overlap.get(episode);
    if (reasons.includes("clock_or_length"))
      Object.assign(issue, {
        length,
        from_timestamp: start,
        to_timestamp: stop,
      });
    findings.push(issue);
  }
  return findings;
}

export async function audit(source, progress = () => {}) {
  const meta = validate(json(await whole(source, "meta/info.json")));
  const { fps, cameras, group, total } = meta;
  const items = await collectIntervals(source, meta, progress);
  let cursor = 0,
    complete = 0;
  progress("Reading headers · 0 / " + items.length);
  async function worker() {
    while (cursor < items.length) {
      const item = items[cursor++];
      item.frames = await countFrames(source, item.path, fps);
      progress("Reading headers · " + ++complete + " / " + items.length);
    }
  }
  await Promise.all(
    Array.from({ length: Math.min(4, items.length) }, () => worker()),
  );
  const findings = [],
    files = [];
  for (const [i, item] of items.entries()) {
    const { path, frames, camera, chunk, number, runs } = item;
    const next = items[i + 1];
    files.push({
      path,
      frames,
      reader: "sparse",
      first_assigned: runs[0].first,
      max_end: runs.reduce((m, r) => Math.max(m, r.end), 0),
    });
    for (const issue of inspect(item)) {
      const last = runs.at(-1);
      if (
        issue.reasons.length === 1 &&
        issue.reasons[0] === "past_end" &&
        issue.first === frames &&
        issue.episode === last.episode
      ) {
        const target = videoPath(
          camera,
          chunk + Math.floor((number + 1) / group),
          (number + 1) % group,
        );
        if (next?.camera === camera) {
          const ahead = next.runs[0];
          if (
            next.path === target &&
            ahead.first === last.length &&
            ahead.onGrid &&
            ahead.episode === last.episode + 1 &&
            ahead.first <= next.frames
          )
            issue.candidate = {
              path: next.path,
              unassigned_prefix: ahead.first,
            };
        } else if (issue.episode + 1 === total) {
          const possible = await countFrames(source, target, fps, true);
          if (possible === last.length) {
            issue.candidate = {
              path: target,
              unassigned_prefix: possible,
              unreferenced: true,
            };
            files.push({
              path: target,
              frames: possible,
              reader: "sparse",
              first_assigned: null,
              max_end: null,
            });
          }
        }
      }
      findings.push(issue);
    }
  }
  const exclude = new Set(findings.map((f) => f.episode));
  return {
    schema: "robosnip-audit/1",
    source: { ...source.summary, dataset: source.summary.dataset || "local" },
    reference: null,
    overlay: [],
    fps,
    cameras,
    total_episodes: total,
    excluded_episodes: [...exclude].sort((a, b) => a - b),
    within_header_bounds: Array.from({ length: total }, (_, i) => i).filter(
      (i) => !exclude.has(i),
    ),
    findings,
    files,
  };
}
