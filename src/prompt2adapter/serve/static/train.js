/*
 * Copyright IBM Corp. 2026
 *
 * SPDX-License-Identifier: Apache-2.0
 */

// The Train step: a run's training rows, and its adapters trained on the student.
//
// Uses index.html's helpers: $, api, esc, fmtSeconds, since. The run and the student come from the Generate step (the
// run picked there, and p2a.student_choice in this browser). Progress comes from /api/train/<task>/<name>,
// which reads each job's progress.jsonl as it trains; the page asks again every few seconds while a
// job is queued or running.

// trainRun: the current run's entry in /api/train/runs (it carries the run's student); set on each draw.
let trainRun = null, trainTimer = null, trainConfirmed = false;

let trainStudents = [];

function trainStudent() {
  // The run's own student (chosen in Generate and annotate when the run was made), then the
  // person's choice there, then the default.
  if (trainRun && trainRun.student) return trainRun.student;
  try { return localStorage.getItem("p2a.student_choice") || "ibm-granite/granite-4.2-8b"; } catch (e) { return "ibm-granite/granite-4.2-8b"; }
}

function studentLabel(model) { const m = trainStudents.find((x) => x.model === model); return m ? m.label : model; }

// What each part of a training job usually takes on one H200, for a run of about a hundred rows.
const STAGE_HINTS = { transforming: "usually 1 to 2 minutes", training: "", predicting: "usually 4 to 6 minutes, test rows on vLLM (a job from before Evaluate)",
                      finishing: "up to a minute", starting: "loading" };

// Where a training row's label comes from, as a colored box: seeds, the person, a mode, certification.
function sourceClass(k) {
  if (k === "seed" || k === "seeds") return "src-seed";
  if (["good", "relabeled", "edited"].includes(k)) return "src-person";
  if (k.indexOf("trust") >= 0) return "src-trust";
  if (k.indexOf("problematic") >= 0 || k.indexOf("review all") >= 0) return "src-problematic";
  if (k.indexOf("certification") >= 0) return "src-certify";
  return "src-other";
}

// The loss curve: training loss as a line, eval loss as dots, steps on x. Inline SVG, no library.
function lossSvg(p, kind) {
  const w = 360, h = 120, pad = 28;
  const pts = (p.train_curve || []).concat(p.eval_curve || []);
  if (!pts.length) return `<div class="muted" style="font-size:12px">No loss logged yet.</div>`;
  const maxStep = Math.max(p.max_steps || 0, ...pts.map((q) => q.step), 1);
  const maxLoss = Math.max(...pts.map((q) => q.loss), 1e-6);
  const x = (s) => pad + (w - 2 * pad) * (s / maxStep), y = (l) => h - pad + (2 * pad - h) * (l / maxLoss);
  const line = (p.train_curve || []).map((q, i) => `${i ? "L" : "M"}${x(q.step).toFixed(1)},${y(q.loss).toFixed(1)}`).join(" ");
  const dots = (p.eval_curve || []).map((q) => `<circle cx="${x(q.step).toFixed(1)}" cy="${y(q.loss).toFixed(1)}" r="3.5" fill="var(--warn)"><title>eval loss ${q.loss.toFixed(4)} at step ${q.step}</title></circle>`).join("");
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:${w}px;display:block" role="img" aria-label="loss curve">
    <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="var(--line)"/>
    <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="var(--line)"/>
    <text x="${pad}" y="${pad - 8}" font-size="10" fill="var(--muted)">${maxLoss.toFixed(2)}</text>
    <text x="${w - pad}" y="${h - pad + 14}" font-size="10" fill="var(--muted)" text-anchor="end">step ${maxStep}</text>
    <path d="${line}" fill="none" stroke="var(--accent)" stroke-width="1.6"/>${dots}</svg>
    <div class="muted" style="font-size:12px">Line: training loss.${(p.eval_curve || []).length ? " Dots: eval loss on the validation fold, at each epoch's end." : " Eval loss appears at the end of each epoch."}</div>`;
}

// Copy an adapter's path to the clipboard. The page is served on localhost, where the clipboard is
// allowed; where it is not, the path is selected in a prompt to copy by hand.
async function copyPath(el) {
  const path = el.dataset.path; if (!path) return;
  try {
    await navigator.clipboard.writeText(path);
    const was = el.textContent; el.textContent = "Copied"; setTimeout(() => { el.textContent = was; }, 1500);
  } catch (e) { window.prompt("The adapter's path:", path); }
}

function trainJobHtml(j, now) {
  const p = j.progress;
  let body = "";
  const states = { "not started": "not started", pending: "queued", running: j.stage || "running", done: "done", failed: "failed" };
  let line = `<b>${esc(j.kind)}</b> <span class="${j.state === "failed" ? "problems" : j.state === "done" ? "saved" : "muted"}">${esc(states[j.state] || j.state)}</span>`;
  if (j.state === "pending") line += `<span class="muted">${j.submitted ? " " + since(j.submitted, now) : ""} on ${esc(j.queue || "")}${j.estimated_start ? ", estimated to start " + esc(new Date(j.estimated_start + "Z").toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })) : ""}${j.reason && j.reason !== "None" ? " (" + esc(j.reason) + ")" : ""}</span>`;
  if (j.state === "running" && !p) {
    const what = { transforming: "turning the rows into training data (tokenizing each prompt and label)", starting: "loading the student model",
                   training: "loading the student model; the first step follows", finishing: "saving the best checkpoint" }[j.stage];
    if (what) body += `<div class="muted" style="font-size:13px;margin-top:6px">${what}</div>`;
  }
  if (j.state === "running") {
    const hint = STAGE_HINTS[j.stage];
    // While training, the step line below carries the elapsed time; otherwise the stage's own.
    if (!(j.stage === "training" && p)) line += `<span class="muted">${j.stage_started ? " for " + since(j.stage_started, now) : ""}${hint ? ", " + hint : ""}</span>`;
  }
  if (j.node) line += `<span class="muted"> on ${esc(j.node.split(".")[0])}</span>`;
  // Local mode: the models stopped to make room for training, so the person knows why they are gone.
  if (j.stopped_models && j.stopped_models.length) body += `<div class="muted" style="font-size:12px">Stopped to make room on ${typeof mode !== "undefined" && mode.engine === "vllm" ? "this machine's GPU" : "this Mac"}: ${esc(j.stopped_models.map((m) => m.split("/").pop()).join(", "))}; start them again from the header or Generate when you need them.</div>`;
  // What a step is: one weight update, on rows_per_step training rows (batch times accumulation).
  const st = j.settings;
  const stepsPerEpoch = p && p.max_steps && st && st.epochs ? Math.round(p.max_steps / st.epochs) : null;
  const stepMeaning = st ? `One step is one update of the adapter's weights, from ${st.rows_per_step} training rows`
      + (st.accumulation > 1 ? ` (${st.batch} at a time, gradients summed over ${st.accumulation})` : "")
      + `; an epoch is one pass over every training row.`
      + (st.evaluates ? ` The validation fold is scored at the end of each ${st.evaluates === "epoch" ? "epoch" : st.evaluates}, and the best epoch is kept` + (st.early_stopping ? `; training stops early when the eval loss stops improving.` : ".") : "") : "";
  if (p) {
    const pct = p.max_steps ? Math.min(100, Math.round(100 * p.step / p.max_steps)) : 0;
    const ep = p.epoch == null ? "" : `epoch ${(+p.epoch).toFixed(1)} of ${p.epochs}`;
    body += `<div style="margin:8px 0 4px;height:8px;border-radius:4px;background:var(--line);overflow:hidden">
        <div style="width:${p.finished ? 100 : pct}%;height:100%;background:var(--accent)"></div></div>
      <div style="font-size:13px"><b>${p.finished ? "Training finished" : "Training"}: step ${p.step} of ${p.max_steps || "?"}</b>
        <span class="muted">· ${ep}${stepsPerEpoch ? ` (${stepsPerEpoch} steps an epoch)` : ""} · ${fmtSeconds(p.elapsed)} elapsed${p.finished ? (p.stopped_early ? " · stopped early: the eval loss stopped improving" : "") : p.remaining != null ? " · about " + fmtSeconds(p.remaining) + " left" : ""}</span></div>
      ${stepMeaning ? `<div class="muted" style="font-size:12px">${stepMeaning}</div>` : ""}
      <div class="muted" style="font-size:13px">${p.loss != null ? "training loss " + p.loss.toFixed(4) + " (on the latest steps' rows)" : ""}${p.eval_loss != null ? " · eval loss " + p.eval_loss.toFixed(4) + " (on the validation fold, at the latest epoch's end)" : ""}</div>
      <div style="margin-top:6px">${lossSvg(p, j.kind)}</div>`;
  }
  if (j.state === "failed" && j.log_tail) body += `<pre class="muted" style="white-space:pre-wrap;font-size:12px;max-height:160px;overflow:auto">${esc(j.log_tail.join("\n"))}</pre>`;
  if (j.log) body += `<div class="muted" style="font-size:12px">log: ${esc(j.log)}</div>`;
  const busy = j.state === "pending" || j.state === "running";
  const actions = busy ? `<button class="t-cancel" data-kind="${esc(j.kind)}">Cancel</button>`
    : `<button class="t-go" data-kind="${esc(j.kind)}" title="${j.state === "not started" ? "" : "The adapter trained now is kept as an earlier version, with its scores"}">${j.state === "not started" ? "Train" : "Train again"}</button>`;
  // A finished adapter's path on disk is behind a Copy path button (the path in its tooltip), so the
  // card shows no long path; earlier versions' paths are in their own tooltips.
  const copy = j.state === "done" && j.adapter_path
    ? `<button class="t-copy" data-path="${esc(j.adapter_path)}" title="${esc(j.adapter_path)}">Copy path</button>` : "";
  const done = j.state === "done" ? `<a href="#evaluate">Trained: evaluate it</a> ${copy}` : "";
  // Earlier versions, kept when the kind was trained again: what each trained on, the path in a tooltip.
  const vs = (j.versions || []).map((v) => `<span class="t-copy-version" data-path="${esc(v.adapter_path || "")}" title="${esc(v.adapter_path || "")}; click to copy" style="text-decoration:underline dotted;cursor:copy">version ${v.version}${v.trained_on ? ` (${v.trained_on.rows} rows)` : ""}</span>`);
  if (vs.length) body += `<div class="muted" style="font-size:12px">Earlier versions kept, scored beside this one in Evaluate: ${vs.join(", ")}. This one is version ${vs.length + 1}.</div>`;
  return `<div class="example"><div class="head">${line}<span class="actions">${done} ${actions}</span></div>${body}</div>`;
}

async function renderTrain() {
  const [list, students] = await Promise.all([api("/api/train/runs"), api("/api/students")]);
  trainStudents = students;
  // The run every step shows; when it has nothing to train, the first run that does.
  trainRun = (loopRun && list.find((r) => r.task === loopRun.task && r.name === loopRun.name)) || list[0] || null;
  if (trainRun && (!loopRun || trainRun.task !== loopRun.task || trainRun.name !== loopRun.name)) setRun(trainRun);
  $("view").innerHTML = `<h2>Train</h2>
    <p>${typeof mode !== "undefined" && mode.local && mode.engine !== "vllm"
      ? "A LoRA adapter for the student on the run's training rows, trained on this Mac with mlx-lm (learning rate 1e-5). aLoRA trains with CUDA. While it trains, the models in the header are stopped if the student would not fit beside them."
      : `Adapters for the student on the run's training rows: LoRA and aLoRA on every student${typeof mode !== "undefined" && mode.local ? `, on ${esc(mode.where)}; while one trains it has the GPU, and the models in the header are stopped` : ""}.`}
      Each job turns the rows into training data and trains; Evaluate then scores each adapter on a test set.</p>
    <div class="form"><label class="field">Run
      <select id="t-run">${list.map((r) => `<option value="${esc(r.task + "/" + r.name)}"${trainRun && r.task === trainRun.task && r.name === trainRun.name ? " selected" : ""}>${esc(r.task)} / ${esc(r.name)}</option>`).join("")}</select></label>
      <div class="field" style="font-size:13px;font-weight:600">Student
        <div class="student-box"><b>${esc(studentLabel(trainStudent()))}</b> <span class="muted" style="font-weight:400">${esc(trainStudent())}</span></div>
        <span class="help" style="font-weight:400">${trainRun && trainRun.student ? "Chosen in Generate and annotate when this run was made." : "This run does not record a student; this is the one chosen in Generate and annotate."}</span></div></div>
    <div id="t-rows" class="panel" style="margin-top:12px"><span class="muted">Counting rows…</span></div>
    <div id="t-jobs" class="examples" style="margin-top:12px"></div>`;
  $("t-run").onchange = () => { const [task, name] = $("t-run").value.split("/"); setRun(list.find((r) => r.task === task && r.name === name)); renderTrain(); };
  if (!trainRun) { $("t-rows").innerHTML = `<div class="placeholder">No run yet. Start one in Generate and annotate.</div>`; return; }
  drawTrain();
}

async function drawTrain() {
  if (current !== "train" || !trainRun) return;
  const run = trainRun;
  const s = await api(`/api/train/${run.task}/${run.name}?student=${encodeURIComponent(trainStudent())}`);
  // The person may have left Train, or chosen another run, while the request was out.
  if (current !== "train" || !$("t-rows") || trainRun !== run) return;
  const r = s.rows || { rows: 0, labels: {}, sources: {} };
  const labels = Object.entries(r.labels).map(([k, v]) => `${esc(k)} ${v}`).join(", ");
  const sources = Object.entries(r.sources).filter(([, v]) => v).map(([k, v]) => `${esc(k.replace(/_/g, " "))} ${v}`).join(", ");
  // A demo run counts its rows by where each label comes from, as Generate and annotate shows them.
  const REVIEW_TITLES = { good: "marked good by you", relabeled: "relabeled by you", edited: "edited by you", seed: "seeds" };
  const byReview = (m) => Object.entries(m || {}).sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `<span class="src ${sourceClass(k)}"><b>${v}</b> ${esc(REVIEW_TITLES[k] || k)}</span>`).join("");
  const yours = r.by_review ? ["good", "relabeled", "edited"].reduce((n, k) => n + (r.by_review[k] || 0), 0) : 0;
  const teacherRows = r.rows - yours;
  const certLine = r.certified
    ? `<p class="${r.strata && Object.values(r.strata).some((v) => v.decision === "open") ? "muted" : "saved"}" style="margin:6px 0">Certification ${r.strata && Object.values(r.strata).some((v) => v.decision === "open") ? "is under way" : "is done"}: rows on the teachers' labels train only from strata the sequential test accepted${r.strata ? " (" + Object.entries(r.strata).filter(([k]) => k !== "reviewed").map(([k, v]) => `${esc(k.replace("unanimous:", ""))} ${esc(v.decision)}`).join(", ") + ")" : ""}; the rows you labeled train regardless.</p>`
    : "";
  const warn = r.certified || (r.by_review && !teacherRows) ? certLine : `<p class="problems" style="margin:6px 0">Not certified: ${r.by_review ? `${teacherRows} of these rows train on` : "these rows train on"} the teachers' majority label,
      untested by the sequential test. Fine for trying the pipeline, not for a reported result. Certify in Generate and annotate first, or confirm to train on them.</p>
      <label><input type="checkbox" id="t-confirm"${trainConfirmed ? " checked" : ""}> Train on uncertified teacher labels</label>`;
  const vfold = r.validation_from === "person"
    ? `Validated on the ${r.validation_rows} rows you labeled.`
    : `Validated on ${r.validation_rows} of these rows, held out from training: you have labeled fewer than 20 rows.`;
  // Which teacher wrote the rows that train; seeds have no writer.
  const byWriter = (m) => Object.entries(m || {}).sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `<span class="src ${k === "seed" ? "src-seed" : "src-other"}"><b>${v}</b> ${esc(k === "seed" ? "seeds" : k.split("/").pop())}</span>`).join("");
  const trainWriters = byWriter(r.by_writer) ? `<div class="sources"><span class="muted">Train, by writer</span>${byWriter(r.by_writer)}</div>` : "";
  const foldWriters = byWriter(r.validation_by_writer) ? `<div class="sources"><span class="muted">Validation fold, by writer</span>${byWriter(r.validation_by_writer)}</div>` : "";
  const what = r.by_review ? `<div class="sources"><span class="muted">Train, by source</span>${byReview(r.by_review)}</div>${trainWriters}
    ${r.validation_by_review ? `<div class="sources"><span class="muted">Validation fold, by source</span>${byReview(r.validation_by_review)}</div>` : ""}${foldWriters}` : "";
  $("t-rows").innerHTML = `<b>${r.rows} rows to train on</b> <span class="muted">of ${r.filtered} ${r.by_review ? "you or a mode accepted" : "after filtering"} · ${labels}${!r.by_review && sources ? " · " + sources : ""}</span>${what}${r.by_review ? "" : trainWriters + foldWriters}
    <div class="muted" style="font-size:13px">${vfold}</div>${warn}
    <div style="margin-top:8px"><button class="primary" id="t-all">Train all kinds</button> <span id="t-status" class="muted"></span></div>`;
  if ($("t-confirm")) $("t-confirm").onchange = () => { trainConfirmed = $("t-confirm").checked; };
  $("t-jobs").innerHTML = s.kinds.map((j) => trainJobHtml(j, s.now)).join("");
  const allowed = () => r.certified || trainConfirmed;
  const go = async (kinds) => {
    if (!allowed()) { $("t-status").className = "problems"; $("t-status").textContent = "Confirm training on uncertified labels first."; return; }
    $("t-status").className = "muted"; $("t-status").textContent = "Submitting…";
    try {
      for (const kind of kinds) await api(`/api/train/${trainRun.task}/${trainRun.name}/${kind}`, { student: trainStudent(), uncertified: !r.certified });
      $("t-status").textContent = "Submitted.";
    } catch (e) { $("t-status").className = "problems"; $("t-status").textContent = e.message; }
    drawTrain();
  };
  $("t-all").onclick = () => go(s.kinds.filter((j) => j.state !== "pending" && j.state !== "running").map((j) => j.kind));
  for (const b of $("t-jobs").querySelectorAll(".t-go")) b.onclick = () => go([b.dataset.kind]);
  for (const b of $("t-jobs").querySelectorAll(".t-copy, .t-copy-version")) b.onclick = () => copyPath(b);
  for (const b of $("t-jobs").querySelectorAll(".t-cancel")) b.onclick = async () => {
    if (!confirm(`Cancel training ${b.dataset.kind}? Its GPU job ends, and the adapter is not kept.`)) return;
    await api(`/api/train/${trainRun.task}/${trainRun.name}/${b.dataset.kind}/cancel`, { student: trainStudent() });
    drawTrain();
  };
  clearTimeout(trainTimer);
  if (s.kinds.some((j) => j.state === "pending" || j.state === "running")) trainTimer = setTimeout(drawTrain, 5000);
}
