/*
 * Copyright IBM Corp. 2026
 *
 * SPDX-License-Identifier: Apache-2.0
 */

// The Evaluate step: a test set the person provides or creates, then every system scored on it, the
// prompted student (thinking on and off) and each adapter, with output tokens and seconds per
// decision beside the headline metrics, and the tradeoff between them.
//
// Uses index.html's helpers ($, api, esc, short, fmtSeconds, since, loopRun, usableRuns,
// drawTest), train.js's trainStudent and studentLabel, and the test set panel (index.html).
// Status comes from /api/evaluate/<task>/<name>; the table from /api/compare/runs/<task>/<name>.

// evalErrors: why a system's last submission was refused, by system name, shown until it is submitted.
// evalSystemOrder: the systems' names in section 3's order, which the scores tables follow.
let evalRun = null, evalTimer = null, evalErrors = {}, evalSystemOrder = [];

async function renderEvaluate() {
  const [runsList, students] = await Promise.all([api("/api/runs"), api("/api/students")]);
  trainStudents = students;
  const usable = usableRuns(runsList);
  $("view").innerHTML = `<h2>Evaluate</h2>
    <p>First the test set: the rows every system is scored on, with labels that are yours. Then each system on it: the student
      prompted with thinking on (the baseline) and off, and each adapter from Train. Beside accuracy and F1, each shows the
      output tokens and seconds one decision takes, which is the tradeoff between prompting and an adapter.</p>
    <div class="loop-top"><label class="field">Run
      <span class="help">The same run as in Generate and annotate and Train.</span>
      <select id="e-run"><option value="">(none)</option>${usable.map((r) => `<option value="${esc(r.task + "/" + r.name)}">${esc(r.title)} · ${esc(r.name)}</option>`).join("")}</select></label>
      <div class="field" id="e-student"></div></div>
    <h3>1. The test set</h3>
    <div class="panel" id="g-test"></div>
    <h3>2. The prompted baseline's prompt</h3>
    <div class="panel" id="e-prompt"></div>
    <h3>3. Run each system on it</h3>
    <div id="e-jobs" class="examples"></div>
    <h3>4. Scores, tokens and time</h3>
    <div id="e-table"><p class="muted">Scoring… the first time takes up to a minute on a large test set; after that it is kept until something changes.</p></div>
    <div id="e-plot"></div>
    <h3>5. What to try next</h3>
    <div class="panel" id="e-advice"></div>`;
  if (loopRun) $("e-run").value = `${loopRun.task}/${loopRun.name}`;
  $("e-run").onchange = () => {
    const v = $("e-run").value;
    loopRun = v ? usable.find((r) => `${r.task}/${r.name}` === v) : null;
    try { localStorage.setItem("p2a.run", v); } catch (e) {}
    resetRun(); loopSummary = null; trainRun = null; evalErrors = {}; renderEvaluate();
  };
  if (!loopRun) { $("g-test").innerHTML = `<div class="placeholder">No run yet. Start one in Generate and annotate.</div>`; return; }
  evalRun = { task: loopRun.task, name: loopRun.name };
  trainRun = trainRun && trainRun.task === evalRun.task && trainRun.name === evalRun.name ? trainRun
    : (await api("/api/train/runs")).find((r) => r.task === evalRun.task && r.name === evalRun.name) || evalRun;
  try { loopSummary = await api(runUrl()); } catch (e) { $("g-test").innerHTML = `<p class="problems">${esc(e.message)}</p>`; return; }
  // The student: the model every system here runs on, prompted or with an adapter.
  const st = trainStudent();
  $("e-student").innerHTML = `<span style="font-size:13px;font-weight:600">Student</span>
    <div class="student-box"><b>${esc(studentLabel(st))}</b> <span class="muted">${esc(st)}</span></div>
    <span class="help">Chosen in Generate and annotate when the run was made. The prompted systems and every adapter below run on it.</span>`;
  await drawTest();
  if (jobRunning()) pollJob();
  drawPrompt();
  // The table follows section 3's order, so it is drawn once the systems are listed.
  drawAdvice();
  await drawEvalJobs();
  drawEvalTable();
}

// ---- Recommendations ------------------------------------------------------------------------------
// The header's teacher reads what this run measured (scores, accuracy by group of test rows, what the
// adapters trained on) and suggests what to try next. Drafted on request; the last one is kept.
async function drawAdvice() {
  let a;
  try { a = await api(`/api/evaluate/${evalRun.task}/${evalRun.name}/advice`); if (current !== "evaluate" || !$("e-advice")) return; }
  catch (e) { $("e-advice").innerHTML = `<p class="problems">${esc(e.message)}</p>`; return; }
  const saved = a.advice;
  const groups = saved ? saved.facts.accuracy_by_group : null;
  const names = groups && groups.length ? Object.keys(groups[0]).filter((k) => k !== "group" && k !== "rows") : [];
  const groupTable = names.length ? `<details style="margin-top:6px"><summary class="muted" style="font-size:13px">Accuracy by group of test rows, which the teacher read</summary>
      <div style="overflow-x:auto"><table class="ctable" style="margin-top:6px"><thead><tr><th>test rows</th><th>n</th>${names.map((n) => `<th>${esc(systemName(n))}</th>`).join("")}</tr></thead>
      <tbody>${groups.map((g) => `<tr><td>${esc(g.group)}</td><td>${g.rows}</td>${names.map((n) => `<td>${g[n]}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>` : "";
  $("e-advice").innerHTML = `<span class="help">The header's teacher reads what was measured here (each system's scores, its accuracy on groups of test rows,
      and what the adapters trained on) and suggests what to change in Generate and annotate before training again. It is advice to weigh, not a result.</span>
    ${saved ? `<div class="muted" style="font-size:13px">From ${esc(short(saved.model))}, ${esc(saved.written.replace("T", " "))}${a.stale ? ' · <span class="problems">the scores have changed since; ask again</span>' : ""}</div>
      <div style="white-space:pre-wrap;font-size:14px;line-height:1.5">${esc(saved.text)}</div>${groupTable}` : `<p class="muted">No recommendations yet.</p>`}
    <div class="actions-row"><button class="primary" id="ea-go">${saved ? "Ask again" : "Ask the teacher for recommendations"}</button><span id="ea-status" class="muted"></span></div>`;
  $("ea-go").onclick = async () => {
    if (backendState !== "ready") { $("ea-status").className = "problems"; $("ea-status").textContent = "Start the header's teacher first (top right)."; return; }
    $("ea-go").disabled = true;
    const stop = ticker($("ea-status"), "The teacher is reading the scores:", "it thinks first, within the cap set in demo/serve_models.yaml; usually 2 to 4 minutes");
    try { await api(`/api/evaluate/${evalRun.task}/${evalRun.name}/advice`, {}).finally(stop); await drawAdvice(); }
    catch (e) { $("ea-status").className = "problems"; $("ea-status").textContent = e.message; $("ea-go").disabled = false; }
  };
}

// ---- The prompted baseline's prompt ------------------------------------------------------------
// The person chooses it: the prompt built from the task, or one they write or paste, with the
// instance's parts marked by placeholders; the header's teacher can draft one from the task.
// Adapters keep the prompt they were trained on.
async function drawPrompt() {
  let p;
  try { p = await api(`/api/evaluate/${evalRun.task}/${evalRun.name}/prompt`); if (current !== "evaluate" || !$("e-prompt")) return; }
  catch (e) { $("e-prompt").innerHTML = `<p class="problems">${esc(e.message)}</p>`; return; }
  const cur = p.prompt;
  const what = { task: "built from your task description and label definitions", written: "written by you",
                 drafted: "drafted by the teacher, then kept by you", flow: "the task's own baseline prompt" }[cur.source] || cur.source;
  const guide = Object.entries(p.placeholders).map(([k, v]) => `<li><code>{${esc(k)}}</code>: ${esc(v)}</li>`).join("");
  const preview = (p.preview || []).map((m) => `<div class="field-block"><span class="who">${esc(m.role)}</span><div style="white-space:pre-wrap;max-height:220px;overflow:auto;font-size:13px">${esc(m.content)}</div></div>`).join("");
  $("e-prompt").innerHTML = `<span class="help">The student prompted with thinking on and off is the baseline every adapter is compared against, so you choose
      its prompt. The adapters keep the prompt they were trained on. Changing it marks the prompted scores as out of date.</span>
    <div style="font-size:13px;margin-top:6px">Now: <b>${what}</b>${cur.saved ? ` <span class="muted">· set ${esc(cur.saved.replace("T", " "))}</span>` : ""}</div>
    <textarea id="ep-text" rows="12" style="width:100%;font:13px var(--mono);margin-top:8px">${esc(cur.text)}</textarea>
    <details style="margin-top:4px"${cur.source === "task" ? " open" : ""}><summary class="muted" style="font-size:13px">How to write it</summary>
      <div class="help" style="margin-top:4px">The prompt is one message to the student. Mark where each part of the instance goes with these
        placeholders; each is filled from the instance being decided:<ul style="margin:4px 0 4px 18px;padding:0">${guide}</ul>
        Without any placeholder, the instance is put after your prompt. Define each label, say what the decision rests on, and end
        by asking for exactly one label: the answer is read as the last label it names. Check it with "What one row sends" below.</div></details>
    <div class="actions-row" style="margin-top:8px"><button class="primary" id="ep-save">Use this prompt</button>
      <button id="ep-draft" title="The header's teacher writes a prompt from your task description; you edit it, then use it">Draft with the teacher</button>
      ${cur.source !== "task" ? '<button id="ep-reset">Use the prompt built from the task instead</button>' : ""}<span id="ep-status" class="muted"></span></div>
    <details style="margin-top:8px"><summary class="muted" style="font-size:13px">What one ${p.preview ? "row" : "instance"} sends, with the prompt in use</summary>
      <div class="fields" style="margin-top:6px">${preview || '<span class="muted">No test row or seed to show.</span>'}</div></details>`;
  const status = (cls, text) => { $("ep-status").className = cls; $("ep-status").textContent = text; };
  let drafted = false;
  const save = async (body) => {
    try { await api(`/api/evaluate/${evalRun.task}/${evalRun.name}/prompt`, body); await drawPrompt(); drawEvalJobs(); $("ep-status").textContent = "Saved."; }
    catch (e) { status("problems", e.message); }
  };
  $("ep-save").onclick = () => {
    const text = $("ep-text").value;
    save({ source: text.trim() === p.from_task.text.trim() ? "task" : drafted ? "drafted" : "written", text });
  };
  if ($("ep-reset")) $("ep-reset").onclick = () => save({ reset: true });
  $("ep-draft").onclick = async () => {
    if (backendState !== "ready") { status("problems", "Start the header's teacher first (top right)."); return; }
    $("ep-draft").disabled = true;
    const stop = ticker($("ep-status"), "The teacher is drafting a prompt:", "usually 1 to 2 minutes");
    try {
      const r = await api(`/api/evaluate/${evalRun.task}/${evalRun.name}/prompt/draft`, {}).finally(stop);
      $("ep-text").value = r.text; drafted = true;
      status(r.problem ? "problems" : "muted", r.problem ? `Drafted by ${short(r.model)}, but ${r.problem}. Edit it before you use it.`
        : `Drafted by ${short(r.model)}. Read and edit it, then choose "Use this prompt"; nothing is saved until then.`);
    } catch (e) { status("problems", e.message); }
    $("ep-draft").disabled = false;
  };
}

function evalJobHtml(j, now, hasTest) {
  const states = { "not started": "not run", pending: "queued", running: j.stage || "running", done: "done", failed: "failed" };
  let line = `<b>${esc(j.title)}</b> <span class="${j.state === "failed" ? "problems" : j.state === "done" ? "saved" : "muted"}">${esc(states[j.state] || j.state)}</span>`;
  if (j.state === "pending") line += `<span class="muted">${j.submitted ? " " + since(j.submitted, now) : ""} on ${esc(j.queue || "")}${j.estimated_start ? ", estimated to start " + esc(new Date(j.estimated_start + "Z").toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })) : ""}</span>`;
  // Running: one elapsed time (since the job started on its node), then how far through the test rows.
  let bar = "";
  if (j.state === "running") {
    const pr = j.progress;
    const where = !pr ? `loading the model${j.usual ? "; " + esc(j.usual) : ""}`
      : `${pr.pass > 1 ? `scoring each label's probability: ${pr.done} of ${pr.total} requests` : `${pr.done} of ${pr.total} test rows`}${pr.remaining != null && pr.done < pr.total ? ", about " + fmtSeconds(pr.remaining) + " left" : ""}`;
    line += `<span class="muted">${j.stage_started ? " " + since(j.stage_started, now) : ""} · ${where}</span>`;
    bar = `<div class="bar"><div style="width:${pr && pr.total ? Math.round(100 * pr.done / pr.total) : 0}%"></div></div>`;
  }
  if (j.node) line += `<span class="muted"> on ${esc(j.node.split(".")[0])}</span>`;
  if (j.state === "not started" && j.usual) line += `<span class="muted"> · ${esc(j.usual)}</span>`;
  if (j.state === "done" && j.prompt_changed) line += `<span class="problems"> · scored under an earlier prompt; run again</span>`;
  if (j.state === "done" && j.prompt_unknown && !j.adapter) line += `<span class="muted"> · scored before the prompt was recorded</span>`;
  const busy = j.state === "pending" || j.state === "running";
  const actions = busy ? `<button class="e-cancel" data-name="${esc(j.name)}">Cancel</button>`
    : `<button class="e-go" data-name="${esc(j.name)}"${hasTest ? "" : " disabled"}>${j.state === "not started" ? "Run on the test set" : "Run again"}</button>`;
  const tail = j.state === "failed" && j.log_tail ? `<pre class="muted" style="white-space:pre-wrap;font-size:12px;max-height:160px;overflow:auto">${esc(j.log_tail.join("\n"))}</pre>` : "";
  const refused = evalErrors[j.name] ? `<div class="problems" style="font-size:13px">Not submitted: ${esc(evalErrors[j.name])}</div>` : "";
  return `<div class="example"><div class="head">${line}<span class="actions">${actions}</span></div>${bar}${refused}${tail}</div>`;
}

async function drawEvalJobs() {
  if (current !== "evaluate" || !evalRun || !$("e-jobs")) return;
  let s;
  try { s = await api(`/api/evaluate/${evalRun.task}/${evalRun.name}?student=${encodeURIComponent(trainStudent())}`); }
  catch (e) { if ($("e-jobs")) $("e-jobs").innerHTML = `<p class="problems">${esc(e.message)}</p>`; return; }
  // The status takes a few seconds; the page may have changed meanwhile.
  if (current !== "evaluate" || !$("e-jobs")) return;
  evalVersions = s.versions || {};
  const order = s.systems.map((j) => j.name);
  evalSystemOrder = order;
  const hasTest = !!(s.test && s.test.rows);
  const adapters = s.systems.filter((x) => x.adapter).length;
  $("e-jobs").innerHTML = `<div class="muted" style="font-size:13px">
      ${adapters ? "" : "No adapter has finished training yet; train one in Train, and it is listed here."}
      ${hasTest ? "" : '<span class="problems">Choose a test set above first.</span>'}
      <button class="primary" id="e-all"${hasTest ? "" : " disabled"}>Run all</button> <span id="e-status" class="muted"></span></div>`
    + s.systems.map((j) => evalJobHtml(j, s.now, hasTest)).join("");
  const go = async (names) => {
    $("e-status").className = "muted"; $("e-status").textContent = "Submitting…";
    // Each system is submitted on its own, so one refusal does not stop the others; every refusal is
    // kept on the page after the redraw, beside the system it is about.
    const failed = {};
    for (const n of names) {
      try { await api(`/api/evaluate/${evalRun.task}/${evalRun.name}/systems/${encodeURIComponent(n)}`, { student: trainStudent() }); }
      catch (e) { failed[n] = e.message; }
    }
    evalErrors = { ...evalErrors, ...failed };
    for (const n of names) if (!failed[n]) delete evalErrors[n];
    await drawEvalJobs();
    const bad = Object.keys(failed).length;
    $("e-status").className = bad ? "problems" : "muted";
    $("e-status").textContent = bad ? `${bad === names.length ? "Not submitted" : `${names.length - bad} submitted, ${bad} not`}: the reason is under each.` : "Submitted.";
  };
  $("e-all").onclick = () => {
    $("e-all").disabled = true;
    for (const b of $("e-jobs").querySelectorAll(".e-go")) b.disabled = true;
    go(s.systems.filter((j) => !["pending", "running"].includes(j.state)).map((j) => j.name));
  };
  // A submission takes several seconds; the button is disabled meanwhile, so it is not pressed twice.
  for (const b of $("e-jobs").querySelectorAll(".e-go")) b.onclick = () => { b.disabled = true; b.textContent = "Submitting…"; go([b.dataset.name]); };
  // Cancel takes the place of Run once a job is queued, so it asks first: a second click there must not end the job.
  for (const b of $("e-jobs").querySelectorAll(".e-cancel")) b.onclick = async () => {
    if (!confirm(`Cancel the ${b.dataset.name} job? Its GPU job ends, and nothing it predicted is kept.`)) return;
    await api(`/api/evaluate/${evalRun.task}/${evalRun.name}/systems/${encodeURIComponent(b.dataset.name)}/cancel`, { student: trainStudent() });
    drawEvalJobs();
  };
  clearTimeout(evalTimer);
  const busy = s.systems.some((j) => ["pending", "running"].includes(j.state));
  if (busy) evalTimer = setTimeout(() => { if (current === "evaluate") { drawEvalJobs(); drawEvalTable(); } }, 5000);
}

// A system's name as the page shows it.
// "lora@v1" is the LoRA as first trained, kept when it was trained again (serve/train.keep_version).
function systemName(n) {
  if (n === "prompt_thinking") return "prompted, thinking on";
  if (n === "prompt") return "prompted, thinking off";
  const [kind, v] = n.split("@");
  return v ? `${kind} adapter, version ${v.slice(1)}` : `${kind} adapter${evalVersions[kind] ? `, version ${evalVersions[kind] + 1} (latest)` : ""}`;
}
// The number of earlier versions of each adapter kind, from the Train status, so the latest is named.
let evalVersions = {};

// A value with its 95% interval (bootstrap over test rows): the interval is in the value's tooltip,
// and shown beside it only when "Show 95% intervals" is checked.
let showIntervals = false;
try { showIntervals = localStorage.getItem("p2a.intervals") === "1"; } catch (e) {}
// Every number in the table has one digit after the decimal point (29 reads 29.0), so columns line up
// and read alike; McNemar's p is a probability and keeps its own precision.
function fmt1(v) { return v == null || isNaN(v) ? "" : (+v).toFixed(1); }
function fmtCi(ci) { return ci ? `[${fmt1(ci[0])}, ${fmt1(ci[1])}]` : ""; }
function withCi(v, ci, bold) {
  if (v == null) return "";
  const shown = bold ? `<b>${fmt1(v)}</b>` : fmt1(v);
  if (!ci) return shown;
  return `<span title="95% interval ${fmtCi(ci)}">${shown}</span>${showIntervals ? ` <span class="muted">${fmtCi(ci)}</span>` : ""}`;
}
// A paired difference: its sign coloured, and "within noise" when its interval includes zero.
function diffHtml(label, d, ci) {
  if (d == null) return "";
  const noise = ci && ci[0] <= 0 && ci[1] >= 0;
  return `${esc(label)} <span class="${noise ? "muted" : d > 0 ? "saved" : "problems"}" title="95% interval ${fmtCi(ci)}">${d > 0 ? "+" : ""}${fmt1(d)}</span>${noise ? ' <span class="muted">(within noise)</span>' : ""}${showIntervals && ci ? ` <span class="muted">${fmtCi(ci)}</span>` : ""}`;
}

async function drawEvalTable(refresh) {
  if (current !== "evaluate" || !$("e-table")) return;
  if (refresh) $("e-table").innerHTML = `<p class="muted">Scoring again…</p>`;
  const t = await api(`/api/compare/runs/${evalRun.task}/${evalRun.name}${refresh ? "?refresh=true" : ""}`);
  if (current !== "evaluate" || !$("e-table")) return;
  if (!t.rows.length) { $("e-table").innerHTML = `<p class="muted">Nothing scored yet. Run the systems above.</p>`; return; }
  const subsets = [...new Set(t.rows.map((r) => r.subset))];
  // The order of section 3: each system as it is listed there (the prompted student, then the adapters
  // as Train finished them), an adapter's earlier versions just before its latest; anything else after.
  const listed = evalSystemOrder.length ? evalSystemOrder : ["prompt_thinking", "prompt"];
  const order = (n) => {
    const [kind, v] = n.split("@");
    const at = listed.indexOf(kind);
    return `${String(at < 0 ? 999 : at).padStart(3, "0")}${v ? v.slice(1).padStart(4, "0") : "9999"}${kind}`;
  };
  // F1 per label is shown for a task with a few labels, not for one with dozens.
  const perLabel = t.labels.length <= 4;
  const head = t.headline_label;
  const others = perLabel ? t.labels.filter((l) => l !== head) : [];
  $("e-table").innerHTML = subsets.map((sub) => {
    const rows = t.rows.filter((r) => r.subset === sub).sort((a, b) => a.student.localeCompare(b.student) || order(a.name).localeCompare(order(b.name)));
    const tt = t.test || {};
    const what = sub === "no_train_overlap" ? "without the rows close to the training data" : "every row";
    const from = Object.entries(tt.by_source || {}).map(([k, v]) => `${v} ${k === "the task's recorded test split" && tt.recorded_from ? `from the task's recorded test split (<code>${esc(tt.recorded_from)}</code>)` : esc(k)}`).join(", ");
    const writers = (tt.writers || []).length ? ` Written by ${tt.writers.map((w) => esc(short(w))).join(", ")}.` : "";
    const caveat = (tt.teacher_writers || []).length
      ? `<p class="problems" style="font-size:13px">Part of this test was written by ${tt.teacher_writers.map((w) => esc(short(w))).join(", ")}, which also wrote the training data,
          so it shares the training data's style: read the adapters' scores as in distribution, likely higher than on inputs from elsewhere.</p>` : "";
    return `<h3 style="font-size:15px">Test, ${what}</h3>
      <p class="muted" style="font-size:13px">${rows[0] ? rows[0].n : ""} rows labeled by people${tt.labels ? " (" + Object.entries(tt.labels).map(([k, v]) => `${v} ${esc(k)}`).join(", ") + ")" : ""},
        ${from || "no rows"}.${writers}${sub === "all" && tt.overlap ? ` ${tt.overlap} of them are close to the rows the adapters trained on or to a seed; the table below this one leaves them out.` : ""}</p>${caveat}
      <div style="overflow-x:auto"><table class="ctable">
      <thead><tr><th>system</th><th>n</th><th>accuracy</th><th>weighted F1</th>${head ? `<th>F1 ${esc(head)}</th>` : ""}
        <th>output tokens per decision</th><th>seconds per decision</th>${others.map((l) => `<th>F1 ${esc(l)}</th>`).join("")}
        <th>difference from ${esc(systemName("prompt_thinking"))}</th><th title="McNemar's exact test on the rows one system gets right and the other wrong; below 0.05, the difference in accuracy is unlikely to be chance">p</th></tr></thead>
      <tbody>${rows.map((r) => `<tr class="${r.name === "prompt_thinking" ? "base" : r.name.includes("@") ? "older" : ""}">
        <td><b>${esc(systemName(r.name))}</b><br><span class="muted">${esc(r.student)}</span></td><td>${r.n}</td>
        <td>${withCi(r.accuracy, r.accuracy_ci, true)}</td>
        <td>${withCi(r.weighted_f1, r.weighted_f1_ci, true)}</td>
        ${head ? `<td>${withCi(r.f1[head], (r.f1_ci || {})[head], true)}</td>` : ""}
        <td>${r.tokens == null ? "not recorded" : fmt1(r.tokens)}</td><td>${r.seconds == null ? "not recorded" : fmt1(r.seconds)}</td>
        ${others.map((l) => `<td>${withCi(r.f1[l], (r.f1_ci || {})[l], false)}</td>`).join("")}
        <td>${r.diff == null ? (r.name === r.baseline || !r.baseline ? "baseline" : "") : [diffHtml("accuracy", r.diff, r.diff_ci), diffHtml("weighted F1", r.diff_f1, r.diff_f1_ci), head ? diffHtml(`F1 ${head}`, r.diff_headline, r.diff_headline_ci) : ""].filter(Boolean).join("<br>")}</td>
        <td>${r.mcnemar_p == null ? "" : r.mcnemar_p < 0.0001 ? "below 0.0001" : (+r.mcnemar_p).toFixed(4)}</td></tr>`).join("")}</tbody></table></div>`;
  }).join("") + `<div class="actions-row" style="font-size:13px"><label class="muted"><input type="checkbox" id="e-ci"${showIntervals ? " checked" : ""}> Show 95% intervals</label>
      <span class="muted">· scored ${esc((t.cached_at || "").replace("T", " "))}${t.from_cache ? "; scored again on its own when a system's predictions or the test set change" : t.seconds ? ` in ${fmtSeconds(t.seconds)}` : ""}</span>
      <button id="e-rescore">Score again</button></div>
    <p class="muted" style="font-size:13px">Each score is on this test set; its 95% interval, from resampling the test rows, is shown when you hover
      over it, or beside it with the box above. A difference marked "within noise" has an interval that includes zero, so the test set
      cannot tell the two systems apart on it. Tokens and seconds are means per decision. Seconds are each request's own time
      while its job ran many at once, as each system is run: the prompted student and LoRA on vLLM, hundreds at a time;
      aLoRA through transformers, one at a time. They compare what one decision takes, not throughput.</p>`;
  $("e-rescore").onclick = () => drawEvalTable(true);
  $("e-ci").onchange = () => { showIntervals = $("e-ci").checked; try { localStorage.setItem("p2a.intervals", showIntervals ? "1" : "0"); } catch (e) {} drawEvalTable(); };
  const all = t.rows.filter((r) => r.subset === "all");
  drawTradeoff(all, t.labels, head);
}

// The plot's score: weighted F1, the headline, unless the person picks another (kept in this browser).
let tradeoffMetric = "weighted_f1";
try { tradeoffMetric = localStorage.getItem("p2a.tradeoff_metric") || "weighted_f1"; } catch (e) {}
function drawTradeoff(rows, labels, head) {
  const metrics = [["weighted_f1", "weighted F1 (headline)"], ["accuracy", "accuracy"],
                   ...labels.map((l) => [`f1:${l}`, `F1 ${l}${l === head ? " (headline label)" : ""}`])];
  if (!metrics.some(([k]) => k === tradeoffMetric)) tradeoffMetric = "weighted_f1";
  const label = (metrics.find(([k]) => k === tradeoffMetric) || metrics[0])[1].replace(/ \(.*\)$/, "");
  const value = (r) => tradeoffMetric.startsWith("f1:") ? r.f1[tradeoffMetric.slice(3)] : r[tradeoffMetric];
  const choose = `<label class="muted" style="font-size:13px">Score <select id="e-metric">${metrics.map(([k, t]) =>
    `<option value="${esc(k)}"${k === tradeoffMetric ? " selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`;
  // The score is chosen once, above the first plot, and both plots show it.
  $("e-plot").innerHTML = tradeoffSvg(rows, value, label, choose, COST_AXES.seconds) + tradeoffSvg(rows, value, label, "", COST_AXES.tokens);
  const sel = $("e-metric");
  if (sel) sel.onchange = () => {
    tradeoffMetric = sel.value;
    try { localStorage.setItem("p2a.tradeoff_metric", tradeoffMetric); } catch (e) {}
    drawTradeoff(rows, labels, head);
  };
}

// The two axes a score is plotted against, both on a log scale since the systems span orders of
// magnitude: seconds per decision (0.3 s for an adapter, a minute for the thinking baseline) and
// output tokens per decision (3 against about a thousand).
const COST_AXES = {
  seconds: { field: "seconds", title: "The tradeoff in time", label: "seconds per decision", unit: " s", floor: 0.01, better: "left is faster" },
  tokens: { field: "tokens", title: "The tradeoff in output tokens", label: "output tokens per decision", unit: "", floor: 1, better: "left is fewer tokens" },
};

// One plot: the chosen score (0 to 100) against a cost axis on a log scale, one point per system.
// Labels that would overlap another are moved down, with a line back to their point, so systems close
// together stay readable.
function tradeoffSvg(rows, value, ylab, choose, axis) {
  const pts = rows.filter((r) => r[axis.field] != null && r[axis.field] > 0 && value(r) != null)
    .map((r) => ({ name: r.name, c: r[axis.field], y: value(r), s: r.seconds, tok: r.tokens }));
  if (pts.length < 2) return "";
  // A system with none of this cost (a reference model that generates nothing) has no place on a log axis.
  const off = rows.filter((r) => r[axis.field] === 0 && value(r) != null).map((r) => systemName(r.name));
  const offNote = off.length ? ` Not shown, having no ${esc(axis.label.replace(" per decision", ""))}: ${off.map(esc).join(", ")}.` : "";
  const W = 640, H = 260, L = 48, R = 150, T = 14, B = 40;
  const lx = (v) => Math.log10(Math.max(v, axis.floor));
  const xs = pts.map((p) => lx(p.c));
  const x0 = Math.floor(Math.min(...xs)), x1 = Math.max(x0 + 1, Math.ceil(Math.max(...xs)));
  // The score axis is always 0 to 100, so systems and runs are read on the same scale.
  const X = (v) => L + (W - L - R) * (lx(v) - x0) / (x1 - x0), Y = (v) => T + (H - T - B) * (1 - v / 100);
  const ticks = []; for (let e = x0; e <= x1; e++) ticks.push(Math.pow(10, e));
  const tick = (v) => `${v < 1 ? v : v.toLocaleString()}${axis.unit}`;
  const placed = [];
  const labels = pts.slice().sort((a, b) => Y(a.y) - Y(b.y)).map((p) => {
    const x = X(p.c) + 8, w = 7 * systemName(p.name).length;
    let y = Y(p.y) - 6;
    while (placed.some((q) => Math.abs(q.y - y) < 13 && x < q.x + q.w && q.x < x + w)) y += 13;
    placed.push({ x, y, w });
    // A label moved off its point is tied back to it by a thin line.
    const leader = y > Y(p.y) - 6 ? `<line x1="${X(p.c) + 3}" y1="${Y(p.y) + 3}" x2="${x - 2}" y2="${y - 4}" stroke="var(--muted)" stroke-width="1"/>` : "";
    return `${leader}<text x="${x}" y="${y}" font-size="11" fill="var(--ink)">${esc(systemName(p.name))}</text>`;
  });
  return `<div class="panel" style="margin-top:12px"><div class="actions-row"><b style="font-size:13px">${esc(axis.title)}</b>${choose}</div>
    <span class="help">Each system on every test row: ${esc(ylab)} against ${esc(axis.label)}, on a log scale (each step right is ten times more). Up is better; ${esc(axis.better)}.${offNote}</span>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto" role="img" aria-label="${esc(ylab)} against ${esc(axis.label)}, log scale">
      <line x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}" stroke="var(--line)"/><line x1="${L}" y1="${T}" x2="${L}" y2="${H - B}" stroke="var(--line)"/>
      ${ticks.map((v) => `<text x="${X(v)}" y="${H - B + 16}" font-size="11" text-anchor="middle" fill="var(--muted)">${tick(v)}</text>`).join("")}
      ${[0, 25, 50, 75, 100].map((v) => `<line x1="${L}" y1="${Y(v)}" x2="${W - R}" y2="${Y(v)}" stroke="var(--line)" stroke-dasharray="${v ? "2 3" : ""}"/><text x="${L - 6}" y="${Y(v) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${v}</text>`).join("")}
      <text x="${(L + W - R) / 2}" y="${H - 4}" font-size="11" text-anchor="middle" fill="var(--muted)">${esc(axis.label)} (log scale)</text>
      ${pts.map((p) => `<circle cx="${X(p.c)}" cy="${Y(p.y)}" r="5" fill="${p.name.startsWith("prompt") ? "var(--warn)" : "var(--accent)"}" stroke="var(--panel)" stroke-width="2"><title>${esc(systemName(p.name))}: ${fmt1(p.y)}, ${p.s == null ? "?" : fmt1(p.s)} s, ${p.tok == null ? "?" : fmt1(p.tok)} output tokens</title></circle>`).join("")}
      ${labels.join("")}
    </svg></div>`;
}

