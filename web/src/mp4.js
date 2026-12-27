// Same strict sparse-header profile as src/robosnip/mp4.py. No demux fallback.
const bytes = 1024;
export async function countFrames(source, path, fps, optional = false) {
  const header = await source.read(path, 0, bytes, optional);
  if (!header) return null;
  const windows = new Map([[0, header.bytes]]);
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
    if (windows.size >= 8) bad();
    const next = await source.read(path, offset, bytes);
    windows.set(offset, next.bytes);
    return new DataView(next.bytes, 0, n);
  }
  async function boxes([at, end], required, optional = []) {
    const spans = new Map();
    while (at < end) {
      if (at + 8 > end) bad();
      const h = await read(at, 8),
        n = h.getUint32(0);
      const tag = String.fromCharCode(
        ...[4, 5, 6, 7].map((k) => h.getUint8(k)),
      );
      if (
        n < 8 ||
        at + n > end ||
        spans.has(tag) ||
        (!required.includes(tag) && !optional.includes(tag))
      )
        bad();
      spans.set(tag, [at + 8, at + n]);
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
  const root = await boxes(
    [0, header.size],
    ["ftyp", "moov", "mdat"],
    ["free"],
  );
  const video = await boxes(root.moov, ["mvhd", "trak"], ["udta"]);
  const track = await boxes(video.trak, ["tkhd", "mdia"], ["edts"]);
  if (track.edts) {
    const { elst } = await boxes(track.edts, ["elst"]);
    const [version, entries, , start, rate] = await fields(elst, 5);
    if (version || entries !== 1 || start || rate !== 65536) bad();
  }
  const media = await boxes(track.mdia, ["mdhd", "hdlr", "minf"]);
  const [v, , , scale, duration] = await fields(media.mdhd, 5);
  if (v || (await fields(media.hdlr, 3))[2] !== 0x76696465) bad();
  const info = await boxes(media.minf, ["vmhd", "dinf", "stbl"]);
  const table = await boxes(
    info.stbl,
    ["stsd", "stts", "stsc", "stsz", "stco"],
    ["stss"],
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
  return count;
}
