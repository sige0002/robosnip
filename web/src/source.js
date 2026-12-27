// One dataset per run. Files chosen in a folder are read using File.slice.
// Only an explicit Hub run has a network transport.
export const LIMIT = 32 * 1024 ** 2;
const sha = /^[a-f0-9]{40}$/i;
const namePart = (x) =>
  /^[A-Za-z0-9_.-]{1,150}$/.test(x) && x !== "." && x !== "..";
export const json = (buf) =>
  JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(buf));
const credentials = {
  credentials: "omit",
  referrerPolicy: "no-referrer",
  cache: "no-store",
};

export function parseID(input) {
  const text = input
    .trim()
    .replace(/^https:\/\/huggingface\.co\/datasets\//, "")
    .replace(/\/$/, "");
  const [id, rev = "main", ...extra] = text.split(/@|\/tree\//);
  const names = id.split("/");
  if (
    extra.length ||
    names.length !== 2 ||
    !names.every(namePart) ||
    !namePart(rev)
  )
    throw Error(
      "Enter a public owner/dataset, optionally followed by @revision.",
    );
  return { dataset: id, revision: rev };
}

async function collect(response, max) {
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.length;
      if (total > max) throw Error("Response exceeds read budget.");
      chunks.push(value);
    }
  } finally {
    await reader.cancel();
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out.buffer;
}

function accounting(dataset, revision, transport, signal) {
  const summary = {
    dataset,
    revision,
    received_bytes: 0,
    requests: 0,
    files: {},
  };
  let pending = 0;
  return {
    signal,
    summary,
    async read(path, start, length, optional = false) {
      signal?.throwIfAborted();
      if (
        !path.split("/").every(namePart) ||
        !Number.isSafeInteger(start) ||
        start < 0 ||
        !Number.isSafeInteger(length) ||
        length <= 0
      )
        throw Error("Invalid data path or interval.");
      const budget = LIMIT - pending - summary.received_bytes;
      if (budget <= 0)
        throw Error("Browser read budget exhausted. Try the CLI.");
      const request = Math.min(length, budget);
      pending += request;
      try {
        const data = await transport(path, start, request);
        if (!data) {
          if (optional) return null;
          throw Error("File unavailable: " + path);
        }
        const { bytes, size } = data;
        if (
          !Number.isSafeInteger(size) ||
          size <= start ||
          bytes.byteLength !== Math.min(request, size - start)
        )
          throw Error("Incomplete read of " + path);
        const entry = (summary.files[path] ??= { bytes: 0, size });
        if (entry.size !== size)
          throw Error("File changed while reading " + path);
        entry.bytes += bytes.byteLength;
        summary.received_bytes += bytes.byteLength;
        if (bytes.byteLength < Math.min(length, size - start))
          throw Error("Browser read budget exhausted. Try the CLI.");
        return data;
      } finally {
        pending -= request;
      }
    },
  };
}

export function folder(files, signal) {
  const selected = new Map();
  for (const f of files) {
    const path = f.webkitRelativePath.split("/").slice(1).join("/");
    if (!path.startsWith("videos/") && !path.startsWith("meta/")) continue;
    if (selected.has(path)) throw Error("Choose a single dataset root.");
    selected.set(path, f);
  }
  if (!selected.has("meta/info.json"))
    throw Error("Select the directory that contains meta/info.json.");
  return accounting(
    null,
    null,
    async (path, start, len) => {
      const file = selected.get(path);
      if (!file) return null;
      return {
        size: file.size,
        bytes: await file.slice(start, start + len).arrayBuffer(),
      };
    },
    signal,
  );
}

export async function hub(input, signal, request = fetch) {
  // Retry a transient failure before accepting a body. Count each fetch attempt.
  let attempts = 0;
  async function get(url, init) {
    for (let i = 0; i < 3; i++) {
      signal?.throwIfAborted();
      try {
        const timed = AbortSignal.timeout(45000);
        attempts++;
        const response = await request(url, {
          ...init,
          signal: signal ? AbortSignal.any([signal, timed]) : timed,
        });
        if (i === 2 || ![429, 500, 502, 503, 504].includes(response.status))
          return response;
        await response.body?.cancel();
      } catch (error) {
        if (i === 2 || signal?.aborted || !(error instanceof TypeError))
          throw error;
      }
      await new Promise((resolve) => setTimeout(resolve, 600 * 2 ** i));
    }
  }
  let { dataset, revision } = parseID(input);
  let apiBytes = 0;
  const base = "https://huggingface.co/";
  if (!sha.test(revision)) {
    const response = await get(
      base +
        "api/datasets/" +
        dataset +
        "/revision/" +
        revision +
        "?expand[]=sha",
      { ...credentials, signal },
    );
    if (!response.ok)
      throw Error(
        "Cannot resolve public dataset revision (HTTP " +
          response.status +
          ").",
      );
    const info = await collect(response, 1024 ** 2);
    apiBytes = info.byteLength;
    revision = json(info).sha;
    if (typeof revision !== "string" || !sha.test(revision))
      throw Error("No immutable Hub revision available.");
  }
  const fileBase = base + "datasets/" + dataset + "/resolve/" + revision + "/";
  const source = accounting(
    dataset,
    revision,
    async (path, start, len) => {
      const end = start + len - 1;
      const response = await get(fileBase + path, {
        ...credentials,
        signal,
        headers: { Range: "bytes=" + start + "-" + end },
      });
      source.summary.requests = attempts;
      const pin = response.headers.get("x-repo-commit");
      if (pin && pin.toLowerCase() !== revision.toLowerCase()) {
        await response.body?.cancel();
        throw Error("The Hub responded for a different revision.");
      }
      if (response.status === 404) {
        await response.body?.cancel();
        return null;
      }
      const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(
        response.headers.get("content-range"),
      );
      if (
        response.status !== 206 ||
        !match ||
        Number(match[1]) !== start ||
        Number(match[2]) !== Math.min(end, Number(match[3]) - 1)
      ) {
        await response.body?.cancel();
        throw Error(
          "Expected an exact partial response from the Hub (HTTP " +
            response.status +
            "). Try the CLI.",
        );
      }
      return { size: Number(match[3]), bytes: await collect(response, len) };
    },
    signal,
  );
  if (apiBytes) {
    source.summary.requests = attempts;
    source.summary.received_bytes += apiBytes;
  }
  return source;
}
