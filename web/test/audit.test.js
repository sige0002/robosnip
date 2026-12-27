import assert from "node:assert/strict";
import { test, before, after } from "node:test";
import { readFileSync, readdirSync, rmSync, mkdtempSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { folder, hub, parseID } from "../src/source.js";
import { audit } from "../src/audit.js";
import { countFrames } from "../src/mp4.js";

const base = mkdtempSync(join(tmpdir(), "robosnip-web-"));
const fixture = fileURLToPath(new URL("fixture.py", import.meta.url));
const read = (path) => readFileSync(join(base, path));
const pin = "a".repeat(40);
before(() => execFileSync(process.env.PYTHON || "python", [fixture, base]));
after(() => rmSync(base, { recursive: true, force: true }));

function files(variant = "clean") {
  const paths = readdirSync(base, { recursive: true }).filter(
    (x) =>
      (x.startsWith("videos/") && x.endsWith(".mp4")) ||
      (x.startsWith("meta/") && /(parquet|json)$/.test(x)),
  );
  const data = new Map(
    paths.map((path) => [
      path,
      read(path.endsWith(".parquet") ? variant + ".parquet" : path),
    ]),
  );
  return data;
}

function local(data) {
  return folder(
    [...data.entries()].map(([path, bytes]) =>
      Object.assign(new Blob([bytes]), { webkitRelativePath: "root/" + path }),
    ),
  );
}

for (const type of ["clean", "fraction", "overrun", "overlap"]) {
  test(
    type + " agrees with Python, including rounding and candidate logic",
    async () => {
      const input = local(files(type));
      const result = await audit(input);
      const expected = JSON.parse(read(type + ".json"));
      const summary = result.source;
      assert.equal(summary.requests, 0);
      assert.ok(summary.received_bytes > 0);
      assert.ok(summary.received_bytes < 40000);
      delete result.source;
      delete expected.source;
      assert.deepEqual(result, expected);
    },
  );
}

test("unknown, malformed and incomplete inputs never yield clean results", async () => {
  await assert.rejects(() => audit(local(files("duplicate"))), /Duplicate/);
  const data = files();
  const movie = [...data.keys()].find((x) => x.endsWith(".mp4"));
  const raw = data.get(movie);
  data.set(movie, raw.subarray(0, 15));
  await assert.rejects(() => audit(local(data)), /MP4/);
  data.delete(movie);
  await assert.rejects(() => audit(local(data)), /unavailable/);
  data.set(movie, raw);
  data.set("meta/info.json", Buffer.from("{}"));
  await assert.rejects(() => audit(local(data)), /LeRobot/);
  assert.throws(() => folder([]), /Select/);
});

test("reject inconsistent sample counts and mismatched frame rates", async () => {
  const data = files();
  const movie = [...data.keys()].find((x) => x.endsWith(".mp4"));
  await assert.rejects(() => countFrames(local(data), movie, 50), /MP4/);
  const raw = data.get(movie);
  const pos = raw.indexOf("stsz");
  assert.ok(pos > 0);
  raw.writeUInt32BE(110, pos + 12);
  await assert.rejects(() => countFrames(local(data), movie, 24), /MP4/);
});

test("Hub pin, partial reads, revision and request count", async () => {
  const data = files("overrun");
  let seen = 0;
  const fetcher = async (url, init) => {
    seen++;
    assert.equal(init.credentials, "omit");
    if (url.includes("api/datasets/")) return Response.json({ sha: pin });
    const prefix =
      "https://huggingface.co/datasets/ok/demo/resolve/" + pin + "/";
    assert.ok(url.startsWith(prefix));
    const path = url.slice(prefix.length),
      buf = data.get(path);
    if (!buf) return new Response(null, { status: 404 });
    const [, start, limit] = /^bytes=(\d+)-(\d+)$/
      .exec(init.headers.Range)
      .map(Number);
    const end = Math.min(limit, buf.length - 1);
    if (path.startsWith("videos/")) assert.ok(end - start < 1024);
    return new Response(buf.subarray(start, end + 1), {
      status: 206,
      headers: {
        "content-range": "bytes " + start + "-" + end + "/" + buf.length,
      },
    });
  };
  const out = await audit(await hub("ok/demo", undefined, fetcher));
  assert.equal(out.source.revision, pin);
  assert.equal(out.source.requests, seen);
  assert.deepEqual(out.findings, JSON.parse(read("overrun.json")).findings);
});

test("remote source rejects partial mismatches, redirects to other pins and cancellation", async () => {
  const id = "ok/demo@" + pin;
  for (const status of [200, 206]) {
    const source = await hub(
      id,
      undefined,
      async () =>
        new Response("no", {
          status,
          headers: { "Content-Range": "bytes 1-2/3" },
        }),
    );
    await assert.rejects(
      () => source.read("meta/info.json", 0, 2),
      /exact partial/,
    );
  }
  const changed = await hub(
    id,
    undefined,
    async () =>
      new Response("no", { headers: { "X-Repo-Commit": "b".repeat(40) } }),
  );
  await assert.rejects(() => changed.read("meta/info.json", 0, 2), /revision/);
  const aborted = await hub(id, AbortSignal.abort());
  await assert.rejects(() => aborted.read("meta/info.json", 0, 2), {
    name: "AbortError",
  });
});

test("only plain Hub IDs and supported Hub URLs are accepted", () => {
  assert.deepEqual(
    parseID("https://huggingface.co/datasets/ok/demo/tree/v3.0"),
    { dataset: "ok/demo", revision: "v3.0" },
  );
  for (const bad of [
    "https://example.com",
    "owner/name@../bad",
    "../x",
    "org/../../file",
    "/a",
    "x/y?token=foo",
    "x/y@",
  ])
    assert.throws(() => parseID(bad));
});

test("audio and reordered frames require a complete presentation grid", async () => {
  const cases = fileURLToPath(
    new URL("../../tests/mp4_cases.py", import.meta.url),
  );
  execFileSync(process.env.PYTHON || "python", [cases, base]);
  const paths = readdirSync(base).filter((path) => path.endsWith(".mp4"));
  assert.ok(paths.length);
  for (const path of paths) {
    const count = Number(path.split("-")[0]);
    const input = local(
      new Map([
        ["meta/info.json", ""],
        ["videos/" + path, read(path)],
      ]),
    );
    const sizes = [];
    const source = {
      read(...args) {
        sizes.push(args[2]);
        return input.read(...args);
      },
    };
    const check = () => countFrames(source, "videos/" + path, 30);
    if (count) assert.equal(await check(), count, path);
    else await assert.rejects(check, /MP4/, path);
    assert.ok(sizes.length <= 8);
    assert.ok(Math.max(...sizes) <= 128 * 1024);
    assert.ok(sizes.filter((n) => n > 1024).length <= 1);
    if (path.includes("oversized")) assert.equal(Math.max(...sizes), 1024);
  }
});
