// Same strict sparse-header profile as src/robosnip/mp4.py. No demux fallback.
const bytes = 1024;
const maxCttsBytes = 128 * 1024;
function fourCC(n) {
  return String.fromCharCode(
    n >>> 24,
    (n >>> 16) & 255,
    (n >>> 8) & 255,
    n & 255,
  );
}

export async function countFrames(source, path, fps, optional = false) {
  const header = await source.read(path, 0, bytes, optional);
  if (!header) return null;
  const windows = [[0, header.bytes]];
  const bad = () => {
    throw Error(
      "Unsupported or inconsistent MP4 header in " +
        path +
        ". Use the Python CLI with PyAV.",
    );
  };
  async function read(offset, n) {
    if (offset < 0 || offset + n > header.size) bad();
    for (const [start, data] of windows) {
      if (offset >= start && offset + n <= start + data.byteLength)
        return new DataView(data, offset - start, n);
    }
    if (windows.length >= 8) bad();
    const next = await source.read(path, offset, Math.max(bytes, n));
    windows.push([offset, next.bytes]);
    return new DataView(next.bytes, 0, n);
  }
  async function boxes([at, end], required, optional = []) {
    const spans = new Map();
    while (at < end) {
      if (at + 8 > end) bad();
      const h = await read(at, 8),
        n = h.getUint32(0);
      const tag = fourCC(h.getUint32(4));
      if (
        n < 8 ||
        at + n > end ||
        (!required.includes(tag) && !optional.includes(tag))
      )
        bad();
      const span = [at + 8, at + n];
      if (tag === "trak") {
        const tracks = spans.get(tag) ?? [];
        if (tracks.length >= 2) bad();
        tracks.push(span);
        spans.set(tag, tracks);
      } else {
        if (spans.has(tag)) bad();
        spans.set(tag, span);
      }
      at += n;
    }
    if (required.some((tag) => !spans.has(tag))) bad();
    return Object.fromEntries(spans);
  }
  async function fields([start, end], n) {
    if (start + 4 * n > end) bad();
    const data = await read(start, n * 4);
    return Array.from({ length: n }, (_, i) => data.getUint32(i * 4));
  }
  async function videoTrack(tracks) {
    const ids = new Set();
    let video;
    for (const span of tracks) {
      const track = await boxes(span, ["tkhd", "mdia"], ["edts"]);
      const [flags, , , id, , length] = await fields(track.tkhd, 6);
      if (flags >>> 24 || !id || ids.has(id)) bad();
      ids.add(id);
      const media = await boxes(track.mdia, ["mdhd", "hdlr", "minf"]);
      const [version, , kind] = await fields(media.hdlr, 3);
      if (version) bad();
      if (fourCC(kind) === "vide" && !video) {
        video = { track, media, length };
      } else if (fourCC(kind) === "soun") {
        const { stbl } = await boxes(media.minf, ["smhd", "dinf", "stbl"]);
        const [n, tag, v, entries, size, codec] = await fields(stbl, 6);
        if (
          fourCC(tag) !== "stsd" ||
          v ||
          entries !== 1 ||
          fourCC(codec) !== "mp4a" ||
          size < 36 ||
          size + 16 !== n ||
          n > stbl[1] - stbl[0]
        )
          bad();
      } else bad();
    }
    if (!video) bad();
    return video;
  }
  async function checkPresentation(span, count, delta, start) {
    const [v, runs] = await fields(span, 2);
    const [begin, end] = span;
    if (v || !runs || 8 * runs > maxCttsBytes || end - begin !== 8 + 8 * runs)
      bad();
    const data = await read(begin + 8, 8 * runs);
    // Each run translates a contiguous interval. Never expand by sample count.
    const intervals = [];
    let decoded = 0;
    for (let i = 0; i < runs; i++) {
      const n = data.getUint32(i * 8);
      const offset = data.getUint32(i * 8 + 4);
      if (
        !n ||
        n > 0x7fffffff ||
        offset > 0x7fffffff ||
        decoded + n > count ||
        (offset - start) % delta
      )
        bad();
      const first = decoded + (offset - start) / delta;
      if (!decoded && first) bad();
      intervals.push([first, first + n]);
      decoded += n;
    }
    intervals.sort((a, b) => a[0] - b[0]);
    let cursor = 0;
    for (const [first, last] of intervals) {
      if (first !== cursor) bad();
      cursor = last;
    }
    if (cursor !== count) bad();
  }

  const root = await boxes(
    [0, header.size],
    ["ftyp", "moov", "mdat"],
    ["free"],
  );
  const movie = await boxes(root.moov, ["mvhd", "trak"], ["udta"]);
  const { track, media, length } = await videoTrack(movie.trak);
  const [v, , , scale, duration] = await fields(media.mdhd, 5);
  if (v || !scale) bad();
  const info = await boxes(media.minf, ["vmhd", "dinf", "stbl"]);
  const table = await boxes(
    info.stbl,
    ["stsd", "stts", "stsc", "stsz", "stco"],
    ["stss", "ctts"],
  );
  const [flags, runs, count, delta] = await fields(table.stts, 4);
  const [flags2, uniform, samples] = await fields(table.stsz, 3);
  if (
    flags ||
    flags2 ||
    runs !== 1 ||
    !count ||
    !delta ||
    table.stts[1] - table.stts[0] !== 16 ||
    samples !== count ||
    table.stsz[1] - table.stsz[0] !== 12 + (uniform ? 0 : 4 * count) ||
    duration !== count * delta ||
    Math.abs(scale / delta - fps) > 1e-5 * fps
  )
    bad();
  // FFmpeg rounds a full-track edit up to movie ticks. The product of
  // the two uint32 fields can exceed JavaScript's safe integer range.
  const [version, , , clock, movieLength] = await fields(movie.mvhd, 5);
  if (version || clock * delta < scale || length !== movieLength) bad();
  const fullLength =
    (BigInt(duration) * BigInt(clock) + BigInt(scale - 1)) / BigInt(scale);
  if (BigInt(length) !== fullLength) bad();
  let start = 0;
  if (track.edts) {
    const { elst } = await boxes(track.edts, ["elst"]);
    const [v, entries, segment, shift, rate] = await fields(elst, 5);
    if (
      v ||
      entries !== 1 ||
      elst[1] - elst[0] !== 20 ||
      shift > 0x7fffffff ||
      rate !== 65536 ||
      segment !== length
    )
      bad();
    start = shift;
  }
  if (table.ctts) await checkPresentation(table.ctts, count, delta, start);
  else if (start) bad();
  return count;
}
