import { audit } from "./audit.js";
import { hub, folder } from "./source.js";
import style from "./scanner.css";

const slot = document.getElementById("local-audit-slot");
const css = document.createElement("style");
css.textContent = style;
document.head.appendChild(css);
slot.innerHTML = `<form class="rs-scan" aria-label="Inspect a dataset">
<div class="rs-label"><strong>Check a dataset</strong><span>LeRobot v3 · video headers</span></div>
<div class="rs-hub"><input id="rs-id" aria-label="Public Hugging Face dataset ID or URL" name="dataset" type="text" placeholder="owner/dataset or Hub URL" autocomplete="off" spellcheck="false" maxlength="480" />
<button id="rs-scan" class="btn" type="submit">Scan Hub</button></div>
<button id="rs-folder" class="btn" type="button">Choose folder</button>
<input hidden type="file" multiple webkitdirectory id="rs-files"/>
<div class="rs-info"><button id="rs-example" type="button">Try wash_pan</button><span>Public IDs contact Hugging Face. Folder scans stay on this device.</span>
<a href="https://github.com/sige0002/robosnip/blob/main/docs/browser.md" target="_blank" rel="noopener">Limits ↗</a></div>
<div id="rs-result" hidden><span role="status" id="rs-status"></span>
<button type="button" class="btn" hidden id="rs-stop">Cancel</button>
<button type="button" class="btn" hidden id="rs-save">Save audit.json</button></div>
</form>`;
const get = (id) => slot.querySelector("#rs-" + id);
const message = (text) => {
  get("status").textContent = text;
};
const size = (bytes) =>
  bytes < 1048576
    ? (bytes / 1024).toFixed(1) + " KiB"
    : (bytes / 1048576).toFixed(2) + " MiB";
let current, report;
async function run(files) {
  if (current) return;
  const control = (current = new AbortController());
  const signal = control.signal;
  report = null;
  get("save").hidden = true;
  get("stop").hidden = get("result").hidden = false;
  get("result").className = "";
  const inputs = ["folder", "id", "scan", "example"];
  inputs.forEach((id) => (get(id).disabled = true));
  message("Opening " + (files ? "local folder…" : "public dataset…"));
  try {
    const src = files
      ? folder(files, signal)
      : await hub(get("id").value, signal);
    const data = await audit(src, (note) => {
      if (!signal.aborted)
        message(note + " · " + size(src.summary.received_bytes));
    });
    signal.throwIfAborted();
    window.RoboSnip.showAudit(data);
    report = data;
    const { source } = report;
    const id = source.revision
      ? source.dataset + " @ " + source.revision.slice(0, 8)
      : "Local folder";
    message(
      id +
        " · " +
        data.total_episodes.toLocaleString("en-US") +
        " episodes · " +
        data.files.length +
        " MP4s · " +
        data.findings.length +
        " flagged · " +
        size(source.received_bytes) +
        " read",
    );
    get("save").hidden = false;
  } catch (error) {
    const cancelled = signal.aborted;
    control.abort();
    const detail =
      error instanceof TypeError && !files
        ? "Cannot complete the Hub read. Check the dataset and connection, or use the CLI."
        : String(error.message || error);
    message(
      (cancelled ? "Cancelled." : "Not checked. " + detail.slice(0, 220)) +
        " Previous view unchanged.",
    );
    get("result").className = "rs-error";
  } finally {
    get("stop").hidden = true;
    inputs.forEach((id) => (get(id).disabled = false));
    get("files").value = "";
    current = null;
  }
}
slot.querySelector("form").onsubmit = (e) => {
  e.preventDefault();
  run();
};
get("folder").onclick = () => get("files").click();
get("files").onchange = () => {
  if (get("files").files.length) run(get("files").files);
};
get("stop").onclick = () => current?.abort();
get("example").onclick = () => {
  get("id").value =
    "lerobot/aloha_mobile_wash_pan@2d7d8593d81eeec29f5785f21e0a8c92bc78bcc0";
  run();
};
get("save").onclick = () => {
  if (!report) return;
  const anchor = document.createElement("a");
  anchor.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2) + "\n"], {
      type: "application/json",
    }),
  );
  anchor.download = "audit.json";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
};
window.addEventListener("pagehide", () => current?.abort());

window.addEventListener("robosnip:file-opened", () => {
  current?.abort();
  report = null;
  get("result").hidden = true;
  get("save").hidden = true;
});
