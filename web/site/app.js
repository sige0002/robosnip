(() => {
  "use strict";
  const by = (id) => document.getElementById(id);
  const examples = window.RoboSnipCases;
  const fmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 4 });
  const num = (n) => fmt.format(n);
  const count = (n, label) => num(n) + " " + label + (n === 1 ? "" : "s");
  const esc = (s) =>
    String(s).replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  const icon = (name) =>
    `<svg class="ic" aria-hidden="true"><use href="#i-${name}"/></svg>`;
  const link = (href, caption) =>
    `<a href="${esc(href)}" target="_blank" rel="noopener noreferrer">${esc(caption)} ${icon("external")}</a>`;
  const project = "https://github.com/sige0002/robosnip";
  const notes = project + "/blob/main/docs/evidence.md";
  const idOf = (d, hit) => [d.id, hit.episode, hit.camera].join("/");
  const all = examples.flatMap((d) =>
    d.hits.map((h, i) => ({ d, i, id: idOf(d, h) })),
  );
  const line = (name, data) => `<span>${esc(name)}</span><b>${esc(data)}</b>`;
  const pathLabel = ([chunk, index], long = false) =>
    (long || chunk !== 0
      ? "chunk-" + String(chunk).padStart(3, "0") + " / "
      : "") +
    "file-" +
    String(index).padStart(3, "0") +
    ".mp4";
  const reasons = {
    past_end: "Past end",
    overlap: "Overlapping assignments",
    clock_tolerance: "Off the frame grid",
    assignment_order: "Video assignments out of order",
    clock_or_length: "Timing or length mismatch",
  };
  let dataset = examples[0],
    item = 0,
    local,
    seconds = false,
    timer;
  const value = (n) => (seconds ? num(n / dataset.fps) + " s" : num(n));
  const span = (n) => (seconds ? value(n) : count(n, "frame"));
  const hit = () => dataset.hits[item];
  const position = () =>
    dataset.local
      ? item
      : all.findIndex((entry) => entry.d === dataset && entry.i === item);
  const option = (label, value, selected = false) =>
    new Option(label, String(value), selected, selected);

  function notify(msg) {
    clearTimeout(timer);
    by("toast").textContent = msg;
    by("toast").classList.add("visible");
    timer = setTimeout(() => by("toast").classList.remove("visible"), 2200);
  }

  async function copy(text, label) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = document.createElement("textarea");
      area.className = "copy-field";
      area.value = text;
      document.body.append(area);
      area.select();
      let done = false;
      try {
        done = document.execCommand("copy");
      } catch {}
      area.remove();
      if (!done) return notify("Copy unavailable. Select the text instead.");
    }
    notify(label + " copied");
  }

  // A local report is untrusted input. Retain display fields only. It never
  // supplies a command, link, public evidence status or shareable identifier.
  function parseAudit(report) {
    const check = (ok, message) => {
      if (!ok) throw new Error(message);
    };
    const nat = (n) => Number.isSafeInteger(n) && n >= 0;
    const pos = (n) => nat(n) && n > 0;
    const fileNo = (path) => {
      const m =
        typeof path === "string" &&
        /(?:^|\/)chunk-(\d{1,12})\/file-(\d{1,12})\.mp4$/i.exec(path);
      check(m, "Expected a LeRobot chunk and MP4 filename.");
      return [+m[1], +m[2]];
    };
    check(
      report?.schema === "robosnip-audit/1",
      "Open a RoboSnip audit.json (robosnip-audit/1).",
    );
    const { fps, total_episodes: episodes, cameras, files, findings } = report;
    check(
      Number.isFinite(fps) && fps > 0 && pos(episodes),
      "Invalid frame rate or episode count.",
    );
    check(
      Array.isArray(cameras) &&
        cameras.length &&
        cameras.every(
          (c) => typeof c === "string" && /^[A-Za-z0-9_.-]{1,200}$/.test(c),
        ) &&
        new Set(cameras).size === cameras.length,
      "Invalid camera names.",
    );
    check(
      Array.isArray(files) && files.length && Array.isArray(findings),
      "This report needs MP4 file counts and findings.",
    );
    const table = new Map();
    for (const row of files) {
      check(
        row &&
          typeof row.path === "string" &&
          pos(row.frames) &&
          !table.has(row.path),
        "Invalid or duplicated video header.",
      );
      fileNo(row.path);
      table.set(row.path, row);
    }
    const bad = new Set();
    const seen = new Set();
    const hits = findings.map((f) => {
      check(
        f &&
          nat(f.episode) &&
          f.episode < episodes &&
          cameras.includes(f.camera),
        "Unexpected episode or camera.",
      );
      const key = f.episode + "/" + f.camera;
      check(!seen.has(key), "Repeated episode and camera.");
      seen.add(key);
      bad.add(f.episode);
      const header = table.get(f.path);
      check(
        header &&
          header.frames === f.video_frames &&
          nat(f.first) &&
          nat(f.end),
        "Invalid interval or inconsistent MP4 length.",
      );
      check(
        Array.isArray(f.reasons) &&
          f.reasons.length &&
          f.reasons.every(
            (reason) =>
              typeof reason === "string" && Object.hasOwn(reasons, reason),
          ),
        "Missing or unknown finding type.",
      );
      check(
        f.end > f.video_frames === f.reasons.includes("past_end"),
        "The reported overrun disagrees with the MP4 frame count.",
      );
      const h = {
        episode: f.episode,
        camera: f.camera.replace(/^observation\.images\./, ""),
        file: fileNo(f.path),
        first: f.first,
        end: f.end,
        videoFrames: f.video_frames,
        reasons: [...f.reasons],
        length: pos(f.length) ? f.length : null,
      };
      if (
        h.reasons.includes("overlap") &&
        nat(f.overlap_example) &&
        f.overlap_example < episodes
      )
        h.overlapExample = f.overlap_example;
      if (
        h.reasons.includes("clock_tolerance") &&
        Number.isFinite(f.clock_error_ms) &&
        f.clock_error_ms >= 0
      )
        h.clockError = f.clock_error_ms;
      if (h.reasons.includes("assignment_order") && Array.isArray(f.order_with))
        h.orderWith = f.order_with
          .slice(0, 2)
          .filter((x) => nat(x) && x < episodes);
      if (f.candidate) {
        const c = f.candidate;
        const nx = table.get(c.path);
        const prefix = c.unassigned_prefix;
        check(
          f.reasons.length === 1 &&
            f.reasons[0] === "past_end" &&
            f.first === h.videoFrames &&
            nx &&
            c.path !== f.path &&
            pos(prefix) &&
            prefix === f.end - f.first &&
            prefix <= nx.frames,
          "The candidate interval is inconsistent with the reported gap.",
        );
        h.nextFile = fileNo(c.path);
        const [chunk, no] = h.file,
          [nc, nf] = h.nextFile;
        const dir = (path) => path.slice(0, path.lastIndexOf("chunk-"));
        check(
          dir(f.path) === dir(c.path) &&
            ((chunk === nc && nf === no + 1) || (nc === chunk + 1 && nf === 0)),
          "Expected a candidate on the same camera in the next MP4.",
        );
        h.nextFrames = nx.frames;
        h.unreferenced = c.unreferenced === true;
        if (h.unreferenced)
          check(
            prefix === nx.frames && nx.first_assigned == null,
            "Unexpected length for an unreferenced video.",
          );
        else if (nx.first_assigned !== undefined)
          check(
            nx.first_assigned === prefix,
            "The candidate prefix conflicts with the next assignment.",
          );
      }
      if (f.comparison) {
        const { compared, equal_rgb, identical } = f.comparison;
        check(
          h.nextFile &&
            pos(compared) &&
            nat(equal_rgb) &&
            equal_rgb <= compared &&
            compared <= h.end - h.first &&
            identical === (equal_rgb === compared),
          "Inconsistent RGB comparison.",
        );
        h.reported = { compared, equal: equal_rgb };
      }
      return h;
    });
    if (report.excluded_episodes !== undefined) {
      const ids = report.excluded_episodes;
      check(
        Array.isArray(ids) &&
          ids.length === bad.size &&
          new Set(ids).size === ids.length &&
          ids.every((id) => bad.has(id)),
        "The excluded episodes disagree with the findings.",
      );
    }
    if (report.within_header_bounds !== undefined) {
      const ids = report.within_header_bounds;
      check(
        Array.isArray(ids) &&
          ids.length + bad.size === episodes &&
          new Set(ids).size === ids.length &&
          ids.every((id) => nat(id) && id < episodes && !bad.has(id)),
        "Incomplete episode accounting.",
      );
    }
    const source = report.source;
    const publicPin =
      typeof source?.dataset === "string" &&
      /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(
        source.dataset,
      ) &&
      typeof source.revision === "string" &&
      /^[a-f0-9]{40}$/i.test(source.revision);
    const sourceName = publicPin
      ? source.dataset + " @ " + source.revision.slice(0, 8)
      : "";
    return {
      id: "local",
      title: publicPin ? "Session audit" : "Local audit",
      local: true,
      sourceName,
      fps,
      episodes,
      cameras: cameras.length,
      files: files.length,
      hits,
    };
  }

  function route(frame = 0) {
    if (dataset.local) return "local";
    const p = new URLSearchParams();
    if (frame) p.set("frame", String(frame));
    if (seconds) p.set("unit", "s");
    return idOf(dataset, hit()) + (p.toString() ? "?" + p : "");
  }
  function syncFrame() {
    if (dataset.local) return;
    try {
      history.replaceState(null, "", "#" + route(Number(by("offset").value)));
    } catch {
      /* The copy action still works in a restricted browser. */
    }
  }
  function mountLibrary() {
    const nav = by("datasets");
    for (const d of examples) {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.id = d.id;
      b.innerHTML = `<span>${esc(d.title)}</span><small>${d.hits.length}</small>`;
      b.addEventListener("click", () => select(d, 0));
      nav.append(b);
    }
    by("local-sidebar").onclick = () => select(local, 0);
    by("dataset-mobile").onchange = (e) =>
      select(
        e.currentTarget.value === "local"
          ? local
          : examples.find((d) => d.id === e.currentTarget.value),
        0,
      );
    by("finding").onchange = (e) =>
      select(dataset, Number(e.currentTarget.value));
    by("prev").onclick = () => turn(-1);
    by("next").onclick = () => turn(1);
    by("share").onclick = () => {
      if (dataset.local) return;
      const fragment = route(Number(by("offset").value));
      if (location.protocol === "file:")
        return copy("#" + fragment, "Finding ID");
      const url = new URL(location.href);
      url.search = "";
      url.username = url.password = "";
      url.hash = fragment;
      copy(url.href, "Finding link");
    };
    by("copy-command").onclick = () =>
      copy(by("command").textContent, "Command");
    for (const k of ["frames", "seconds"])
      by(k).onclick = () => {
        seconds = k === "seconds";
        renderDiagram(Number(by("offset").value));
        syncFrame();
      };
    by("offset").oninput = scrub;
    by("offset").onchange = syncFrame;
    by("drawing").onclick = (e) => {
      const zone = e.target.closest(".track .zone");
      if (!zone || !hit()?.nextFile) return;
      const { left, width } = zone.getBoundingClientRect();
      by("offset").value = String(
        Math.floor(((e.clientX - left) / width) * (hit().end - hit().first)),
      );
      scrub();
      syncFrame();
    };
    addEventListener("hashchange", navigate);
    addEventListener("keydown", (e) => {
      if (
        e.defaultPrevented ||
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        e.shiftKey ||
        !["ArrowRight", "ArrowLeft"].includes(e.key) ||
        !dataset.hits.length ||
        e.target.closest(
          "input,textarea,select,button,dialog,[contenteditable],#local-audit-slot",
        )
      )
        return;
      e.preventDefault();
      turn(e.key === "ArrowRight" ? 1 : -1);
    });
  }
  function turn(n) {
    const list = dataset.local ? dataset.hits : all;
    const j = (position() + n + list.length) % list.length;
    if (dataset.local) select(dataset, j);
    else select(all[j].d, all[j].i);
  }
  function select(d, i, update = true) {
    if (!d || (d.hits.length && !d.hits[i])) return;
    dataset = d;
    item = i;
    if (update) {
      const hash = route();
      if (location.hash !== "#" + hash) {
        try {
          history.pushState(null, "", "#" + hash);
        } catch {
          location.hash = hash;
        }
      }
    }
    render();
  }
  function navigate() {
    const [id, query] = location.hash.slice(1).split("?");
    if (id === "local" && local) return select(local, 0, false);
    const target =
      all.find((e) => e.id === id) || all.find((e) => e.d.id === id) || all[0];
    const p = new URLSearchParams(query);
    seconds = p.get("unit") === "s";
    select(target.d, target.i, false);
    if (id === "local" && !local) {
      by("import-error").textContent =
        "Session reports are never saved in the URL. Reopen your audit to view it again. A public example is shown below.";
      by("import-error").hidden = false;
    }
    const frame = Number(p.get("frame"));
    if (
      Number.isSafeInteger(frame) &&
      frame > 0 &&
      frame < hit().end - hit().first
    ) {
      by("offset").value = String(frame);
      scrub();
    }
  }
  function render() {
    const d = dataset;
    const h = hit();
    by("import-error").hidden = true;
    document.title = d.local
      ? "Local audit · RoboSnip"
      : `${d.title} · Episode ${h.episode} · RoboSnip`;
    for (const button of by("datasets").children)
      button.setAttribute(
        "aria-current",
        button.dataset.id === d.id ? "page" : "false",
      );
    by("local-sidebar").hidden = !local || d.local;
    by("dataset-title").textContent = d.title;
    by("dataset-mobile").replaceChildren(
      ...[...examples, ...(local ? [local] : [])].map((e) =>
        option(e.title, e.id, e === d),
      ),
    );
    by("share").hidden = !!d.local;
    by("paging").hidden = d.local && d.hits.length < 2;
    by("ordinal").textContent =
      `${num(position() + 1)} / ${num(d.local ? d.hits.length : all.length)}`;
    const info = [
      count(d.episodes, "episode"),
      count(d.cameras, "camera"),
      count(d.files, "MP4"),
    ];
    const source = d.local
      ? `<span class="local-pill">${icon("lock")} Session</span>${d.sourceName ? '<span class="session-name">' + esc(d.sourceName) + "</span>" : ""}${count(d.hits.length, "finding")}`
      : link(
          "https://huggingface.co/datasets/" + d.repo + "/tree/" + d.revision,
          d.repo + " @ " + d.revision.slice(0, 8),
        );
    by("provenance").innerHTML =
      `${source}<span class="summary">${info.join(" · ")}</span>`;
    by("findings").hidden = !h;
    by("clean").hidden = !!h;
    if (h) {
      const pick = by("finding");
      const entries = document.createDocumentFragment();
      d.hits.forEach((v, i) => {
        const prefix =
          v.camera.length > 12 && matchMedia("(max-width: 680px)").matches
            ? "Ep."
            : "Episode";
        entries.append(
          option(`${prefix} ${v.episode}   ·   ${v.camera}`, i, i === item),
        );
      });
      pick.replaceChildren(entries);
      pick.title =
        "Episode " + h.episode + " · " + h.camera + " · " + num(d.fps) + " fps";
      pick.disabled = d.hits.length < 2;
      by("rate").textContent = num(d.fps) + " fps";
      renderDiagram(0);
    } else {
      by("clean").innerHTML =
        `<div class="proof-title">${icon("check")}<h2>No header findings reported</h2></div>
        <p>The report lists ${count(d.episodes, "episode")} across ${count(d.cameras, "selected camera")}. Header counts alone cannot verify the video content or physical synchronization.</p>`;
    }
    renderEvidence();
    renderCommands();
  }

  function fileRow(file, frames) {
    const label = pathLabel(file);
    const chunk = file[0]
      ? "<small>chunk-" + String(file[0]).padStart(3, "0") + "</small>"
      : "";
    return `<div class="file" title="${label}">${chunk}<strong>${icon("film")}${pathLabel([0, file[1]])}</strong><span>${span(frames)}</span></div>`;
  }
  function renderDiagram(offset) {
    const h = hit(),
      total = h.videoFrames ?? h.first;
    const n = h.end - h.first;
    by("frames").setAttribute("aria-pressed", String(!seconds));
    by("seconds").setAttribute("aria-pressed", String(seconds));
    by("scrubber").hidden = !h.nextFile;
    const title = by("finding-title");
    if (h.nextFile) {
      title.innerHTML = `<em>${span(n)}</em> past the end of the video`;
      by("drawing").innerHTML = `<div class="boundary">
        ${fileRow(h.file, total)}
        <div class="track top-track">
          <span class="tick t-start">${value(h.first)} <small>END</small></span>
          <span class="tick t-end">${value(h.end)}</span>
          <div class="film before"><span>Video</span></div>
          <div class="zone missing">${span(n)} missing</div>
          <i class="cursor"></i>
        </div>
        <div class="bridge"><span>${icon("arrow")} Same length</span></div>
        ${fileRow(h.nextFile, h.nextFrames)}
        <div class="track bottom-track">
          <span class="tick t-start">${value(0)}</span>
          <span class="tick t-end">${value(n)}</span>
          <div class="zone prefix">${span(n)} unclaimed</div>
          ${h.nextFrames > n ? '<div class="film after"><span>Next episode</span></div>' : '<div class="end-note">File end</div>'}
          <i class="cursor"></i>
        </div>
      </div>`;
      by("offset").max = String(n - 1);
      by("offset").disabled = n < 2;
      by("offset").value = String(offset);
      scrub();
    } else {
      const beyond = h.end > total;
      title.textContent = h.reasons
        .map((reason) => {
          if (reason === "overlap" && h.overlapExample !== undefined)
            return "Overlaps episode " + h.overlapExample;
          if (reason === "clock_tolerance" && h.clockError !== undefined)
            return (
              reasons[reason] + " by " + h.clockError.toPrecision(4) + " ms"
            );
          if (reason === "assignment_order" && h.orderWith?.length)
            return reasons[reason] + " with " + h.orderWith.join(", ");
          return reasons[reason];
        })
        .join(" · ");
      const max = Math.max(total, h.end, h.first, 1);
      const pct = (n) => ((100 * n) / max).toFixed(4) + "%";
      by("drawing").innerHTML = `<div class="plain-bounds">
        <div>${fileRow(h.file, total)}<span>Requested [${value(h.first)}, ${value(h.end)})</span></div>
        <div class="scale-row"><div class="film" style="width:${pct(total)}"></div></div>
        <div class="scale-row"><div class="zone missing" style="left:${pct(h.first)};width:${pct(Math.max(n, 0))}"></div></div>
        <p>${beyond ? span(h.end - total) + " past the end. " : ""}${h.length ? "Episode length " + span(h.length) + ". " : ""}No matching unclaimed prefix was reported.</p>
      </div>`;
    }
  }

  function scrub() {
    const h = hit();
    const n = h.end - h.first,
      k = Number(by("offset").value);
    const ratio = n > 1 ? k / (n - 1) : 0;
    by("drawing").style.setProperty("--cursor", 28 + 44 * ratio + "%");
    by("offset-label").textContent = "Frame " + num(k) + " / " + num(n - 1);
    const a = value(h.first + k),
      b = value(k);
    by("offset").setAttribute(
      "aria-valuetext",
      `Frame ${k}. Requested ${a}, candidate ${b}`,
    );
    by("mapping").innerHTML =
      `<span>Requested</span><b>${a}</b>${icon("arrow")}<span>Candidate</span><b>${b}</b>`;
  }

  function renderEvidence() {
    const d = dataset,
      h = hit();
    const panel = by("evidence");
    panel.hidden = !h;
    if (!h) return;
    const n = h.end - h.first,
      reviewed = h.matched === n && !d.local;
    let heading,
      text,
      side,
      note,
      style = "blocked";
    if (reviewed) {
      style = "confirmed";
      heading = num(n) + " of " + num(n) + " RGB frames matched";
      const subject = h.unreferenced
        ? "The entire unreferenced file"
        : "The unclaimed start of " + pathLabel(h.nextFile);
      text =
        subject +
        " matched episode " +
        h.episode +
        " in the v2.1 recording, including frame timing, dimensions and every decoded RGB image.";
      note = `A correction requires a full RGB match. Independent review found no remaining header issues. ${link(notes, "Review method")}`;
      if (d.id === "wash-pan") {
        side = `<div class="controls-grid">
          <h3>Same-length trials <span>RGB matches</span></h3>
          ${[47, 48, 49].map((ep) => `<div class="trial ${ep === 48 ? "match" : ""}"><span>Episode ${ep}</span><div class="meter"></div><strong>${ep === 48 ? "1,100" : "0"} / 1,100</strong></div>`).join("")}
        </div>`;
      } else {
        side = `<div class="facts">${line("Reference pin", d.reference.slice(0, 10))}${line("Before review", count(d.reviewed, "finding"))}${line("After overlay", "0 findings")}</div>`;
      }
    } else if (d.study) {
      style = "study";
      heading = "Evidence across the UR5 dataset";
      text = `The published comparison found ${num(d.study)} matching RGB frames across all 28 affected camera assignments. This view has the aggregate result only.`;
      note = `Recheck this episode against v2.1 before proposing a change. ${link(notes + "#berkeley-ur5", "Study details")}`;
      side = `<div class="facts">${line("Header findings", "28")}${line("Dataset RGB match", "2,721 / 2,721")}${line("Episode evidence", "Run comparison")}</div>`;
    } else {
      heading = "Header evidence only";
      text = h.nextFile
        ? "An unclaimed prefix of the right length is a possible location. Equal lengths alone cannot establish which recording belongs to this episode."
        : "No replacement interval is supported by this report. Check the recording and the episode table before training on this view.";
      if (h.reported) {
        heading =
          h.reported.equal === n
            ? "Match reported by this file"
            : "Incomplete or different frames";
        text = `The report lists ${num(h.reported.equal)} matching RGB frames out of ${num(h.reported.compared)} compared. This browser has not independently verified the source images.`;
      }
      note =
        "No automatic repair. A change requires an independent source and a full frame-by-frame match.";
      side = `<div class="facts">${line("Episode", h.episode)}${line("Requested interval", "[" + num(h.first) + ", " + num(h.end) + ")")}${line("Original MP4", count(h.videoFrames ?? h.first, "frame"))}</div>`;
    }
    panel.className = "panel proof " + style;
    panel.innerHTML = `<div class="proof-body">
       <div class="proof-text"><div class="proof-title"><span>${icon(reviewed ? "check" : d.study ? "info" : "lock")}</span><h2>${heading}</h2></div><p>${text}</p></div>
       ${side}</div><div class="proof-note">${icon(reviewed ? "check" : d.study ? "info" : "lock")}<span>${note}</span></div>`;
  }

  function renderCommands() {
    const d = dataset,
      h = hit();
    const base = "uvx --from git+" + project + ".git robosnip";
    const steps = [];
    if (d.local) {
      steps.push({
        name: "Local scan",
        code: "robosnip audit ./recording --strict --out checked.json",
        note: "With RoboSnip installed, replace ./recording with your local LeRobot v3 folder. Local reports cannot be shared by link.",
      });
    } else {
      const audit =
        base + " audit " + d.repo + " \\\n  --revision " + d.revision;
      steps.push({
        name: "Audit",
        code: audit + " --out audit.json",
        note:
          "Run with uv. The recorded header scan read " +
          num(d.bytes) +
          " response bytes across all cameras.",
      });
      if (d.reference) {
        const compare = audit + " \\\n  --compare-v2 " + d.reference;
        steps.push({
          name: "Compare RGB",
          code:
            compare +
            " \\\n  " +
            (d.study ? "--episode " + h.episode + " " : "--overlay proposed ") +
            "--out compared.json",
          note: d.study
            ? "Compare only episode " +
              h.episode +
              " with the pinned v2.1 recording. No files are changed in the dataset."
            : "Compare all candidates with pinned v2.1 footage. Only complete matches qualify for a separate table overlay. Use fresh output paths.",
        });
        if (!d.study)
          steps.push({
            name: "Review",
            code:
              base +
              " review " +
              d.repo +
              " proposed \\\n  --out reviewed.json",
            note: "Run after Compare RGB. Fetch both revisions again and check the proposed tables without modifying the source.",
          });
      }
    }
    const buttons = steps.map((step, i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = step.name;
      button.onclick = () => {
        buttons.forEach((other, j) =>
          other.setAttribute("aria-pressed", String(i === j)),
        );
        by("command-note").textContent = step.note;
        by("command").textContent = step.code;
      };
      return button;
    });
    by("steps").replaceChildren(...buttons);
    by("steps").hidden = steps.length < 2;
    buttons[0].onclick();
  }

  function showAudit(report) {
    const parsed = parseAudit(report);
    local = parsed;
    select(parsed, 0);
    notify("Opened locally · " + count(parsed.hits.length, "finding"));
    return true;
  }
  window.RoboSnip = Object.freeze({ showAudit });
  let serial = 0;
  async function importFile(file) {
    if (!file) return;
    const request = ++serial;
    try {
      if (file.size > 32 * 1024 * 1024)
        throw new Error("Choose an audit.json no larger than 32 MiB.");
      const text = await file.text();
      if (request !== serial) return;
      showAudit(JSON.parse(text.replace(/^\uFEFF/, "")));
      window.dispatchEvent(new Event("robosnip:file-opened"));
    } catch (error) {
      const notice = by("import-error");
      notice.hidden = false;
      notice.textContent =
        (error instanceof SyntaxError
          ? "Could not read JSON. Choose a complete RoboSnip audit.json."
          : error.message) + " Previous selection still shown.";
      notice.scrollIntoView({ block: "nearest" });
    } finally {
      by("audit-file").value = "";
    }
  }
  by("open-audit").onclick = () => by("audit-file").click();
  by("audit-file").onchange = (e) => importFile(e.currentTarget.files[0]);
  addEventListener("dragover", (e) => {
    if (
      !e.dataTransfer.types.includes("Files") ||
      e.target.closest("#local-audit-slot")
    )
      return;
    e.preventDefault();
    if (
      e.dataTransfer.items.length === 1 &&
      e.dataTransfer.items[0].type === "application/json"
    )
      by("drop").hidden = false;
  });
  addEventListener("dragleave", (e) => {
    if (!e.relatedTarget) by("drop").hidden = true;
  });
  addEventListener("drop", (e) => {
    by("drop").hidden = true;
    if (
      !e.dataTransfer.types.includes("Files") ||
      e.target.closest("#local-audit-slot")
    )
      return;
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file?.name.toLowerCase().endsWith(".json")) importFile(file);
    else notify("Drop an audit.json file here.");
  });
  mountLibrary();
  if (location.protocol === "file:") {
    by("share").setAttribute("aria-label", "Copy finding ID");
    by("share").querySelector("span").textContent = "Copy ID";
  }
  navigate();
})();
