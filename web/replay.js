// Optional network benchmark for the same scanner shipped in the browser.
// Use a public pin from the checked-in table. No commands are read from data.
import { readFileSync } from "node:fs";
import { audit } from "./src/audit.js";
import { hub } from "./src/source.js";

const lines = readFileSync(
  new URL("../bench/browser.csv", import.meta.url),
  "utf8",
)
  .trim()
  .split(/\r?\n/);
const repo = process.argv[2] ?? "lerobot/aloha_mobile_wash_pan";
const rows = lines
  .slice(1)
  .map((line) => line.split(","))
  .filter(([name]) => name === repo || repo === "--all");
if (!rows.length)
  throw Error("Choose a dataset from bench/browser.csv or --all");
console.log(lines[0]);
for (const row of rows) {
  const [dataset, revision] = row;
  const data = await audit(await hub(dataset + "@" + revision));
  const values = [
    dataset,
    revision,
    data.total_episodes,
    data.total_episodes * data.cameras.length,
    data.files.length,
    data.findings.length,
    data.source.received_bytes,
    data.source.requests,
  ];
  if (values.slice(0, 6).join(",") !== row.slice(0, 6).join(","))
    throw Error("Mismatch in " + dataset);
  console.log(values.join(","));
}
