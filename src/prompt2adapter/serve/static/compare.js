/*
 * Copyright IBM Corp. 2026
 *
 * SPDX-License-Identifier: Apache-2.0
 */

// The Compare step: one instance (from what trained, the seeds or the test set, or written on the
// page), and any of the systems run on it, their outputs side by side: the three teachers, the
// student prompted with thinking on and off, and the student with each adapter. The scores over a
// test set are the Evaluate step's (evaluate.js).
//
// Uses index.html's helpers: $, api, esc, el, inputHtml, inputEditor, readInput, assistantTurn,
// setThinking, fmtSeconds, ticker, short, runUrl, loopRun, loopSummary. The student and its adapters
// are served by the student's job (/api/compare/student); the teachers by their own jobs.

// compareRun: the current run, as {task, name}; set on each draw from the run every step shows.
let compareRun = null;

async function renderCompare() {
  // Every run with a contract that the Train step lists; the run picked in Generate and annotate first.
  const list = await api("/api/train/runs");
  const fromLoop = loopRun && list.find((r) => r.task === loopRun.task && r.name === loopRun.name);
  const chosen = fromLoop || list[0] || {};
  if (chosen.task && !fromLoop) setRun(chosen);
  $("view").innerHTML = `<h2>Compare</h2>
    <p>One instance at a time: pick one from the rows the adapters trained on, your seeds, or the test set, or write a new
      one. Then run any of the systems on it, the three teachers, the student prompted with thinking on and off, and the
      student with each adapter, and read their outputs next to each other: the thinking, the label, and the tokens and
      seconds each took. The scores over a whole test set are in Evaluate.</p>
    <div class="form"><label class="field">Run
      <select id="c-run">${list.map((r) => `<option value="${esc(r.task + "/" + r.name)}"${r.task === chosen.task && r.name === chosen.name ? " selected" : ""}>${esc(r.task)} / ${esc(r.name)}</option>`).join("")}</select></label></div>
    <h3>1. The instance</h3>
    <div class="panel" id="c-pick"></div>
    <div class="panel" id="c-input" style="margin-top:10px"></div>
    <h3>2. Who answers</h3>
    <div class="panel" id="c-student"></div>
    <div class="panel" id="c-systems" style="margin-top:10px"></div>
    <div id="c-answers" class="side" style="margin-top:12px"></div>`;
  $("c-run").onchange = () => { const [task, name] = $("c-run").value.split("/"); setRun(list.find((r) => r.task === task && r.name === name) || { task, name }); renderCompare(); };
  compareRun = { task: chosen.task, name: chosen.name };
  if (!chosen.task) { $("c-pick").innerHTML = `<div class="placeholder">No run yet. Start one in Generate and annotate.</div>`; return; }
  // A demo run's summary gives the input editor its shape and the labels; the run chosen here is the
  // run the other steps open. A run made outside the demo has none, and offers no editor.
  loopSummary = null;
  try {
    const s = await api(`/api/runs/${encodeURIComponent(compareRun.task)}/${encodeURIComponent(compareRun.name)}`);
    setRun(s); loopSummary = s;
  } catch (e) {}
  drawPick();
  drawStudent();
  drawSystems();
}

// ---- The instance: picked from a source, or written ------------------------------------------
let compareInstance = null, compareSource = "test", compareRows = null, compareSystemsList = [], compareFilter = "";

// The scored systems' names in the test picker, shortest first for the marks after each row.
const SCORED_NAMES = { prompt_thinking: "thinking on", prompt: "thinking off", lora: "LoRA", alora: "aLoRA" };
const scoredName = (k) => SCORED_NAMES[k] || k;
const isPrompted = (k) => k === "prompt" || k === "prompt_thinking" || k.endsWith(".prompt") || k.endsWith(".prompt_thinking");

// Filters over the test rows from what each scored system answered: a system's mistakes, or the rows
// a prompted system got wrong and an adapter got right. Each is [value, label, test of one row].
function testFilters(rows) {
  const systems = [...new Set(rows.flatMap((x) => Object.keys(x.scored || {})))];
  if (!systems.length) return [];
  const ok = (x, k) => x.scored && x.scored[k] && x.label != null ? x.scored[k].prediction === x.label : null;
  const out = [["", "every test row", () => true],
               ["wrong:any", "any system wrong", (x) => systems.some((k) => ok(x, k) === false)]];
  for (const k of systems) out.push([`wrong:${k}`, `${scoredName(k)} wrong`, (x) => ok(x, k) === false]);
  for (const a of systems.filter(isPrompted)) for (const b of systems.filter((k) => !isPrompted(k)))
    out.push([`flip:${a}:${b}`, `${scoredName(a)} wrong, ${scoredName(b)} right`, (x) => ok(x, a) === false && ok(x, b) === true]);
  return out;
}

// After a test row: each scored system's answer, a check when it matches the label and a cross when not.
function scoredMarks(x) {
  if (!x.scored || x.label == null) return "";
  return " · " + Object.entries(x.scored).map(([k, v]) => `${scoredName(k)} ${v.prediction === x.label ? "\u2713" : "\u2717"}`).join(", ");
}

async function drawPick() {
  const r = await api(`/api/compare/runs/${compareRun.task}/${compareRun.name}/instances`);
  if (current !== "compare" || !$("c-pick")) return;
  compareRows = r.rows;
  const sources = loopSummary ? ["train", "seed", "test", "write"] : ["train", "seed", "test"];
  const tab = (k) => `<button class="c-src b-opt${compareSource === k ? " chosen" : ""}" data-k="${k}">${esc(k === "write" ? "write a new one" : r.sources[k])} ${k === "write" ? "" : `(${(compareRows[k] || []).length})`}</button>`;
  if (compareSource === "write" && !loopSummary) compareSource = "test";
  const rows = compareSource === "write" ? [] : compareRows[compareSource] || [];
  const filters = compareSource === "test" ? testFilters(rows) : [];
  if (!filters.some((f) => f[0] === compareFilter)) compareFilter = "";
  const keep = (filters.find((f) => f[0] === compareFilter) || [, , () => true])[2];
  // The row numbers stay those of the whole source, so row 17 is row 17 under any filter.
  const shown = rows.map((x, i) => [x, i]).filter(([x]) => keep(x));
  $("c-pick").innerHTML = `<div class="actions-row">${sources.map(tab).join("")}</div>
    ${compareSource === "write" ? `<div class="form" id="c-own" style="margin-top:8px">${inputEditor({}, "cw")}
        <div class="actions-row">Your label (optional) <select id="cw-label"><option value="">none</option>${loopSummary.labels.map((n) => `<option>${esc(n)}</option>`).join("")}</select>
          <button class="primary" id="cw-use">Use this instance</button><span id="cw-status" class="problems"></span></div></div>`
      : rows.length ? `${filters.length ? `<div class="actions-row" style="margin-top:8px"><label>Show <select id="c-filter">${filters.map(([v, l]) => `<option value="${esc(v)}"${v === compareFilter ? " selected" : ""}>${esc(l)} (${rows.filter(filters.find((f) => f[0] === v)[2]).length})</option>`).join("")}</select></label>
          <span class="help">The marks are the answers scored in Evaluate, in batches. Run here one at a time, a long answer with thinking can come out differently.</span></div>` : ""}
        ${shown.length ? `<div class="actions-row" style="margin-top:8px"><select id="c-row" style="max-width:100%">${shown.map(([x, i]) => `<option value="${i}">${i + 1}. ${esc(x.label || "no label")} · ${x.documents == null ? "" : x.documents ? plural(x.documents, "document") + " · " : "no documents · "}${esc(x.preview.slice(0, 80))}${esc(scoredMarks(x))}</option>`).join("")}</select>
          <button id="c-random">Random</button></div>` : `<p class="muted">No test rows match.</p>`}`
      : `<p class="muted">No rows here.</p>`}`;
  for (const b of $("c-pick").querySelectorAll(".c-src")) b.onclick = () => { compareSource = b.dataset.k; drawPick(); };
  if (compareSource === "write") {
    $("cw-use").onclick = () => {
      const row = readInput($("c-own"), "cw"), label = $("cw-label").value || null;
      compareInstance = { source: "write", row, label, id: "written" };
      showInstance();
    };
    return;
  }
  if ($("c-filter")) $("c-filter").onchange = () => { compareFilter = $("c-filter").value; drawPick(); };
  if (!shown.length) return;
  const pick = async (i) => {
    $("c-row").value = i;
    const x = rows[i];
    const full = await api(`/api/compare/runs/${compareRun.task}/${compareRun.name}/instances/${compareSource}/${encodeURIComponent(x.id)}`);
    if (current !== "compare" || !$("c-input")) return;
    compareInstance = { source: compareSource, id: x.id, row: full, label: full.label };
    showInstance();
  };
  $("c-row").onchange = () => pick(+$("c-row").value);
  $("c-random").onclick = () => pick(shown[Math.floor(Math.random() * shown.length)][1]);
  const at = compareInstance && compareInstance.source === compareSource ? shown.findIndex(([x]) => x.id === compareInstance.id) : -1;
  pick(shown[at >= 0 ? at : 0][1]);
}

function showInstance() {
  const x = compareInstance;
  if (!x) { $("c-input").innerHTML = ""; return; }
  const where = x.source === "write" ? "written by you" : { train: "a row the adapters trained on", seed: "one of your seeds", test: "a test row" }[x.source];
  $("c-input").innerHTML = `<div class="muted" style="font-size:13px;margin-bottom:6px">${esc(where)} · ${x.label ? `label <b>${esc(x.label)}</b>` : "no label"}</div>${inputHtml(x.row).html}`;
  $("c-answers").innerHTML = "";
  for (const b of document.querySelectorAll(".c-sys-go")) b.disabled = !b.dataset.ready;
}

// ---- Who answers: each system, run on its own or all at once ----------------------------------
async function drawSystems() {
  try { compareSystemsList = await api(`/api/compare/systems?run=${encodeURIComponent(compareRun.task + "/" + compareRun.name)}`); if (current !== "compare" || !$("c-systems")) return; }
  catch (e) { $("c-systems").innerHTML = `<p class="problems">${esc(e.message)}</p>`; return; }
  const row = (x) => `<div class="teacher"><span class="dot ${x.ready ? "ready" : "stopped"}"></span><b>${esc(x.title)}</b>
      <span class="muted">${esc(x.subtitle)}${x.ready ? "" : " · needs " + esc(x.needs)}</span>
      <button class="c-sys-go" data-id="${esc(x.id)}" style="margin-left:auto"${x.ready ? ' data-ready="1"' : " disabled"}>Run</button></div>`;
  const groups = [["teacher", "Teachers"], ["prompted", "The student, prompted"], ["adapter", "The student with an adapter"]];
  $("c-systems").innerHTML = groups.map(([k, t]) => {
    const xs = compareSystemsList.filter((x) => x.kind === k);
    return xs.length ? `<b style="font-size:13px">${t}</b><div class="teachers">${xs.map(row).join("")}</div>` : "";
  }).join("") + `<div class="actions-row" style="margin-top:8px"><button class="primary" id="c-all">Run every ready system</button>
      <button id="c-clear">Clear the answers</button><button id="c-refresh">Check again</button><span id="c-status" class="muted"></span></div>`;
  for (const b of $("c-systems").querySelectorAll(".c-sys-go")) b.onclick = () => runSystem(b.dataset.id);
  $("c-all").onclick = () => {
    const ready = compareSystemsList.filter((y) => y.ready);
    if (!ready.length) { $("c-status").textContent = "None is ready: start the student's GPU job above, or the teachers in Generate and annotate."; return; }
    $("c-status").textContent = "";
    for (const x of ready) runSystem(x.id);
  };
  $("c-clear").onclick = () => { $("c-answers").innerHTML = ""; };
  $("c-refresh").onclick = drawSystems;
}

async function runSystem(id) {
  const x = compareInstance;
  if (!x) { $("c-status").textContent = "Pick or write an instance first."; return; }
  const sys = compareSystemsList.find((y) => y.id === id) || { title: id, subtitle: "" };
  const prev = document.querySelector(`#c-answers [data-system="${CSS.escape(id)}"]`); if (prev) prev.remove();
  const t = assistantTurn();
  t.node.dataset.system = id;
  t.node.querySelector(".who").textContent = `${sys.title}, ${sys.subtitle}`;
  t.node.querySelector(".who").title = id;
  $("c-answers").append(t.node);
  const thinks = id === "prompt_thinking" || (sys.kind === "teacher" && /granite/i.test(id));
  const stop = ticker(t.meta, "Asking:", thinks ? "it thinks first, often 10 seconds to 2 minutes" : "usually a few seconds");
  const body = { run: compareRun.task + "/" + compareRun.name, system: id };
  if (x.source === "write") body.row = x.row; else { body.source = x.source; body.id = x.id; }
  try {
    const a = await api("/api/compare/answer", body).finally(stop);
    if (a.error) { t.meta.textContent = "error: " + a.error; t.meta.classList.add("error"); return; }
    const right = x.label ? (a.label === x.label ? "right" : "wrong") : "";
    t.answer.innerHTML = `<b class="${!x.label ? "" : a.label === x.label ? "saved" : "problems"}">${esc(a.label || "no label")}</b>` + (a.answer && a.answer !== a.label ? ` <span class="muted">(${esc(a.answer.slice(0, 200))})</span>` : "");
    setThinking(t, a.reasoning, true, null);
    // Collapsed: several answers sit side by side, and the thinking is long.
    t.think.open = false;
    t.meta.textContent = [right, `${a.completion_tokens == null ? "?" : a.completion_tokens} output tokens`,
      a.seconds < 10 ? (+a.seconds).toFixed(1) + " s" : fmtSeconds(a.seconds), `prompt: ${a.prompt_format === "contract" ? "the task's prompt" : a.prompt_format}`].filter(Boolean).join(" · ");
  } catch (e) { t.meta.textContent = e.message; t.meta.classList.add("error"); }
}


async function drawStudent() {
  const s = await api(`/api/compare/student?run=${encodeURIComponent(compareRun.task + "/" + compareRun.name)}`);
  // The page may have changed while the status was asked for.
  if (current !== "compare" || !$("c-student")) return;
  const adapters = s.adapters.map((a) => `${esc(a.name)} (${esc(a.prompt_format)}${s.loaded[a.name] ? ", " + esc(s.loaded[a.name]) : ""})`).join(", ") || "none for this run";
  const ready = s.state === "ready";
  $("c-student").innerHTML = `<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
      <b>Student</b> <span>${esc(s.model || "")}</span>
      <span class="muted">${esc(s.state)}${s.state === "pending" && s.queued_at ? " " + since(s.queued_at, s.now) : ""}${s.state === "starting" && s.running_since ? " " + since(s.running_since, s.now) + ", loading usually takes 4 to 6 minutes" : ""}${s.node ? " on " + esc(s.node.split(".")[0]) : ""}${s.estimated_start && s.state === "pending" ? ", estimated to start " + esc(new Date(s.estimated_start + "Z").toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })) : ""}</span>
      <span class="muted">· adapters: ${adapters}</span>
      <span class="actions" style="margin-left:auto;display:flex;gap:6px">
        ${s.state === "stopped" || s.state === "failed" ? `<button class="primary" id="c-start">Start student GPU</button>` : ""}
        ${ready && s.adapters.some((a) => !s.loaded[a.name]) ? `<button class="primary" id="c-load">Load adapters</button>` : ""}
        ${s.state !== "stopped" ? `<button id="c-stop">Stop</button>` : ""}</span></div>`;
  if ($("c-start")) $("c-start").onclick = async () => { $("c-start").disabled = true; await api("/api/compare/student/start", { run: compareRun.task + "/" + compareRun.name }).catch((e) => alert(e.message)); drawStudent(); };
  if ($("c-load")) $("c-load").onclick = async () => { $("c-load").disabled = true; await api("/api/compare/student/load", { run: compareRun.task + "/" + compareRun.name }).catch((e) => alert(e.message)); drawStudent(); drawSystems(); };
  if ($("c-stop")) $("c-stop").onclick = async () => { await api("/api/compare/student/stop", {}); drawStudent(); };
  if (!ready && s.state !== "stopped" && s.state !== "failed") setTimeout(() => { if (current === "compare") { drawStudent(); drawSystems(); } }, 5000);
}
