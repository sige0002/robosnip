import { build } from "esbuild";
import { mkdir, copyFile, readFile, writeFile } from "node:fs/promises";
await mkdir("dist", { recursive: true });
const notice = await readFile("node_modules/hyparquet/LICENSE", "utf8");
const license = await readFile("../LICENSE", "utf8");
await build({
  entryPoints: ["src/local.js"],
  bundle: true,
  minify: true,
  target: "es2022",
  outfile: "dist/local.js",
  loader: { ".css": "text" },
  legalComments: "eof",
  banner: { js: "/*! RoboSnip\n" + license + "\nhyparquet\n" + notice + "*/" },
});
for (const name of [
  "app.js",
  "cases.js",
  "inspector.css",
  "index.html",
  "mark.svg",
])
  await copyFile("site/" + name, "dist/" + name);
await copyFile("../docs/demo.html", "dist/demo.html");
await writeFile("dist/licenses.txt", license + "\nhyparquet\n" + notice);
