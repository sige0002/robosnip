// Node 20+. npm install --no-save --ignore-scripts @huggingface/lerobot@0.0.14 hyparquet@1.35.3
// node hfjs.mjs > hfjs.json
import { LeRobotDataset } from "@huggingface/lerobot";

const cases = [
  ["lerobot/aloha_mobile_cabinet", "7a752b39f7e69de7e38aee485a6bab07528a061a", 15, 240, 340],
  ["enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot", "c37b77992de5004bf0f6f582cbe2e369fc8f9fe4", 12, 40, 100],
];

async function read(repo, revision, episode, start, stop) {
  const transfers = [];
  const ds = new LeRobotDataset(repo, {
    revision,
    async fetch(input, options) {
      const response = await fetch(input, options);
      if (!response.ok) throw Error(`Hub HTTP ${response.status}`);
      const body = await response.arrayBuffer();
      transfers.push({
        path: String(input).split(revision + "/").at(-1),
        range: new Headers(options.headers).get("Range"),
        status: response.status,
        bytes: body.byteLength,
      });
      return new Response(body, { headers: response.headers, status: response.status });
    },
  });
  const info = await ds.info();
  const ep = await ds.episode(episode);
  const frames = await ds.frames(ep, { features: ["observation.state", "action"] });
  if (stop > frames.length || ep.length !== frames.length) throw Error("Unexpected length");
  // The JS package supplies MP4 URLs and per-camera offsets. No MP4 frames are fetched.
  const rows = Array.from({ length: stop - start }, (_, i) => ({
    timestamp: frames.timestamps[start + i],
    action: frames.series.action.map(v => v[start + i]),
    "observation.state": frames.series["observation.state"].map(v => v[start + i]),
  }));
  return {
    repo, revision, episode, start, stop,
    fps: info.fps, episode_length: frames.length, videos: ep.videos,
    received_bytes: transfers.reduce((sum, t) => sum + t.bytes, 0),
    requests: transfers.length, transfers, rows,
  };
}

const results = [];
for (const sample of cases) results.push(await read(...sample));
console.log(JSON.stringify(results));
