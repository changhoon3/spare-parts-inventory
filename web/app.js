// 화면 동작: API를 부르고 받은 값을 그리기만 한다 (계산은 전부 서버 Python).
const T = window.CONTENT;
const $ = (s) => document.querySelector(s);
const state = { ov: null, ds: null, testCls: null, result: null };
const ROW_LIMIT = 300;

// ---------- 공통 ----------
const fmt = {
  int: (v) => (v === null || v === undefined ? T.common.none : Math.round(v).toLocaleString("ko-KR")),
  num: (v, d = 1) => (v === null || v === undefined ? T.common.none : Number(v).toLocaleString("ko-KR", { maximumFractionDigits: d })),
  pct: (v) => (v === null || v === undefined ? T.common.none : `${(v * 100).toFixed(1)}%`),
  won: (v) => (v === null || v === undefined ? T.common.none : `${Math.round(v).toLocaleString("ko-KR")}${T.common.won}`),
};
const get = (path) => path.split(".").reduce((o, k) => (o ? o[k] : undefined), T);
const fill = (tpl, v) => tpl.replace(/\{(\w+)\}/g, (_, k) => (v[k] === null || v[k] === undefined ? T.common.none : v[k]));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const rich = (text) => esc(text).replace(/\n/g, "<br>");
function toast(msg, good = false) {
  const el = $("#toast");
  el.textContent = msg; el.className = good ? "toast good" : "toast"; el.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => (el.hidden = true), good ? 4000 : 9000);
}
async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : await res.text();
  if (!res.ok) { const e = new Error(body.error || String(body)); e.body = body; throw e; }
  return body;
}
const table = (head, rows, numCols = []) => `<table><thead><tr>${head.map((h, i) =>
  `<th class="${numCols.includes(i) ? "num" : ""}">${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) =>
  `<tr>${r.map((c, i) => `<td class="${numCols.includes(i) ? "num" : ""}">${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
const groupOf = (key) => (state.ov?.groups || []).find((g) => g.key === key);
const groupTag = (key) => { const g = groupOf(key);
  return g ? `<span class="swatch" style="background:${g.color}"></span>${esc(g.title)}` : esc(T.test.noDemand); };

// ---------- 고정 문구 ----------
function renderStatic() {
  document.title = T.title; $("#app-title").textContent = T.title;
  $("#nav").innerHTML = T.nav.map(([id, name]) => `<a href="#${id}">${name}</a>`).join("");
  document.querySelectorAll("[data-text]").forEach((el) => { el.innerHTML = rich(get(el.dataset.text) || ""); });
}

// ---------- 그룹 정보 (이름·색·모델은 API에서) ----------
async function loadOverview() {
  try { state.ov = await api("/api/overview"); } catch (e) { toast(e.message); return false; }
  $("#filter-group").innerHTML = `<option value="">${T.test.allGroups}</option>` +
    state.ov.groups.map((g) => `<option value="${g.key}">${esc(g.title)}</option>`).join("");
  return true;
}

// ---------- ① 데이터 관리 ----------
function fileRows(files, role) {
  const locked = state.ds.retraining || state.ds.locked;
  return files.filter((f) => f.role === role).map((f) => [
    role === "test" && f.kind === "history"
      ? `<input type="radio" name="active" value="${f.id}" ${f.id === state.ds.active_test ? "checked" : ""} ${locked ? "disabled" : ""}>` : "",
    `${f.protected ? `<span title="${T.data.protectedTip}">🔒</span> ` : ""}${esc(f.id)}`, T.data.kinds[f.kind] || f.kind,
    `${f.date_min} ~ ${f.date_max}`, fmt.int(f.rows), `${fmt.int(f.n_parts)} · ${fmt.int(f.n_sites)}`, (f.added_at || "").slice(0, 10),
    f.protected ? "" : `<button class="danger" data-del="${f.id}" ${locked ? "disabled" : ""}>${T.data.del}</button>`]);
}
async function loadDatasets() {
  state.ds = await api("/api/datasets");
  const d = state.ds, busy = d.retraining || d.locked;
  $("#train-table").innerHTML = table(T.data.cols, fileRows(d.files, "train"), [4]);
  $("#test-table").innerHTML = table(T.data.cols, fileRows(d.files, "test"), [4]);
  $("#retrain-banner").hidden = !d.needs_retrain || busy;
  document.querySelectorAll("input[type=file]").forEach((i) => i.parentElement.classList.toggle("disabled", busy));
  document.querySelectorAll(".stale-banner").forEach((b) => (b.hidden = !d.needs_retrain));
  $("#validate-btn").disabled = d.needs_retrain || busy;
  $("#validate-note").textContent = d.needs_retrain ? T.test.staleDisabled : "";
  document.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", () => removeFile(b.dataset.del)));
  document.querySelectorAll("input[name=active]").forEach((r) => r.addEventListener("change", () => activate(r.value)));
  if (d.job && d.job.status === "running") pollJob(d.job.job_id);
}
async function guarded(fn) { try { await fn(); } catch (e) { toast(T.common.error + e.message); } }
const removeFile = (id) => guarded(async () => {
  if (!confirm(fill(T.data.confirmDelete, { id }))) return;
  await api(`/api/datasets/${encodeURIComponent(id)}`, { method: "DELETE" });
  await refreshAll();
});
const activate = (id) => guarded(async () => { await api(`/api/datasets/${encodeURIComponent(id)}/activate`, { method: "POST" }); await refreshAll(); });
function showReport(r, ok) {
  const D = T.data, dropped = Object.entries(r.dropped || {});
  $("#upload-report").innerHTML = `<div class="report"><b>${D.reportTitle}</b> — ${ok
    ? fill(D.reportOk, { file: esc(r.file), rows: fmt.int(r.rows_saved) }) : `<span class="bad">${D.reportFail}</span>`}
    <ul>${(r.errors || []).map((e) => `<li class="bad">${esc(e)}</li>`).join("")}
    ${dropped.map(([k, n]) => `<li>${D.reportDropped}: ${esc(k)} ${fmt.int(n)}</li>`).join("")}
    ${(r.warnings || []).map((w) => `<li>${D.reportWarn}: ${esc(w)}</li>`).join("")}</ul></div>`;
}
async function upload(input) {
  const f = input.files[0]; if (!f) return;
  const body = new FormData(); body.append("file", f);
  try { showReport(await api(`/api/datasets/${input.dataset.role}`, { method: "POST", body }), true); await refreshAll(); }
  catch (e) { if (e.body?.report) showReport(e.body.report, false); toast(e.message); }
  input.value = "";
}
async function startRetrain() {
  await guarded(async () => { const r = await api("/api/retrain", { method: "POST" }); await loadDatasets(); pollJob(r.job_id); });
}
async function pollJob(id) {
  if (pollJob.active === id) return; pollJob.active = id;
  $("#retrain-progress").hidden = false; $("#retrain-banner").hidden = true;
  while (true) {
    let j; try { j = await api(`/api/jobs/${id}`); } catch (e) { toast(e.message); break; }
    $("#retrain-msg").textContent = `${T.data.retraining} (${T.data.stages[j.stage] || j.stage})`;
    $("#retrain-bar").style.width = `${Math.round(j.progress * 100)}%`;
    if (j.status === "done") { toast(T.data.retrainDone, true); break; }
    if (j.status === "error") { toast(T.common.error + j.error); break; }
    await new Promise((r) => setTimeout(r, 1500));
  }
  pollJob.active = null; $("#retrain-progress").hidden = true;
  await refreshAll();
}

// ---------- ② 시험 처리 ----------
async function loadTest() {
  const [ov, cls] = await Promise.all([api("/api/test/overview"), api("/api/test/classification")]);
  const ex = ov.excluded;
  $("#test-check").innerHTML = `<p class="interpret">${fill(T.test.check, { file: esc(ov.test_file), start: ov.period[0],
    end: ov.period[1], weeks: ov.n_weeks, rows: fmt.int(ov.rows), series: fmt.int(ov.n_series), target: fmt.int(ov.n_target) })}</p>` +
    (ex.length ? `<b>${T.test.excludedTitle}</b><ul>${ex.map((e) => `<li>${esc(e.reason)}: ${fmt.int(e.n)}개 (${esc(e.examples.join(", "))}…)</li>`).join("")}</ul>`
      : `<p class="muted">${T.test.checkNone}</p>`);
  state.testCls = cls;
  $("#split-line").textContent = fill(T.test.splitLine, { n: fmt.int(cls.n), changed: fmt.int(cls.n_changed), share: fmt.pct(cls.n_changed / cls.n) });
  $("#split-legend").textContent = [T.test.legendTrain, T.test.legendTest, T.test.legendChanged].join(" · ");
  drawTestScatter();
  const head = ["", ...cls.crosstab.cols.map((k) => groupTag(k))];
  $("#crosstab").innerHTML = table(head, cls.crosstab.rows.map((k, i) => [groupTag(k), ...cls.crosstab.values[i].map(fmt.int)]),
    cls.crosstab.cols.map((_, i) => i + 1));
  $("#model-flow").innerHTML = ov.flow.map((f) => { const g = groupOf(f.key);
    return `<div class="box" style="border-color:${g.color}">${esc(g.title)} · ${fmt.int(f.n)}개</div><div class="arrow">→</div>
      <div class="box">${esc(g.model_name)}<div class="muted small">${esc(g.model_plain)}</div></div>`; }).join("");
}
const drawTestScatter = () => state.testCls && Charts.testScatter("test-scatter", state.testCls.points, state.ov.groups,
  state.testCls.margin, $("#changed-only").checked);

async function runValidate() {
  const btn = $("#validate-btn"); btn.disabled = true; btn.textContent = T.test.running;
  try { state.result = await api("/api/validate", { method: "POST" }); renderResult(); await loadRuns(); }
  catch (e) { toast(e.message); }
  btn.textContent = T.test.run; btn.disabled = state.ds?.needs_retrain;
}
function renderResult() {
  const { summary: s } = state.result, o = s.overall;
  $("#validate-result").hidden = false;
  const saving = o.saving_pct;
  $("#result-line").textContent = fill(T.test.resultLine, {
    n: fmt.int(o.n), met: fmt.int(o.n_met), share: fmt.pct(o.met_share),
    saving: saving === null ? T.common.none : `${Math.abs(saving).toFixed(1)}%`, dir: saving >= 0 ? T.test.less : T.test.more });
  $("#current-note").textContent = `${s.current_note || ""} ${s.cost_basis} · ${s.elapsed_sec}s`;
  const vals = [fmt.pct(o.met_share), fmt.won(o.total_cost), saving === null ? T.common.none : `${saving.toFixed(1)}%`, fmt.pct(s.retention)];
  $("#result-cards").innerHTML = T.test.cards.map((c, i) => `<div class="card"><div class="num">${vals[i]}</div><div class="label">${c}</div></div>`).join("");
  const M = T.test.methods, base = o.baselines || {};
  const line = (name, b, saving) => [name, fmt.pct(b.met_share), fmt.pct(b.mean_fill_rate), fmt.won(b.holding_cost),
    fmt.won(b.ordering_cost), fmt.won(b.shortage_cost), `<b>${fmt.won(b.total_cost)}</b>`, saving];
  const pctTxt = (v) => (v === null || v === undefined ? T.common.none : `${v >= 0 ? "" : "−"}${Math.abs(v).toFixed(1)}%`);
  $("#compare-table").innerHTML = table(T.test.compareCols, [line(M.proposed, o, T.common.none),
    ...["copy", "standard"].filter((k) => base[k]).map((k) => line(M[k], base[k], pctTxt(base[k].saving_pct)))],
    [1, 2, 3, 4, 5, 6, 7]);
  Charts.groupChart("group-chart", s.by_group, state.ov.groups, fmt);
  $("#download-csv").href = `/api/runs/${s.run_id}/items.csv`;
  renderSeriesTable();
}
function renderSeriesTable() {
  if (!state.result) return;
  const g = $("#filter-group").value;
  const items = state.result.items.filter((r) => !g || r.train_quadrant === g);
  ["copy", "standard"].forEach((b) => renderCompareTable(b, items));
}
// 나의 방식 vs 비교 기준 b(copy | standard) — 열 값은 items의 `${b}_...`
function renderCompareTable(b, items) {
  const cost = (r) => r[`${b}_total_cost`], fillB = (r) => r[`${b}_fill_rate`];
  const rows = items.filter((r) => cost(r) !== null && cost(r) !== undefined);
  if (!rows.length) { $(`#table-summary-${b}`).textContent = T.common.none; $(`#series-table-${b}`).innerHTML = ""; return; }
  const cut = (r) => (cost(r) > 0 ? (cost(r) - r.total_cost) / cost(r) : null);
  const up = (r) => r.fill_rate - fillB(r);
  rows.sort((x, y) => (cut(y) ?? -1e9) - (cut(x) ?? -1e9));
  const signed = (v, txt) => (v === null ? T.common.none : `<span class="${v >= 0 ? "ok" : "bad"}">${v >= 0 ? "+" : "−"}${txt}</span>`);
  const sum = (f) => rows.reduce((a, r) => a + f(r), 0);
  const costCut = 1 - sum((r) => r.total_cost) / sum(cost);              // + = 나의 방식이 쌈
  const fillGap = (sum((r) => r.fill_rate) - sum(fillB)) / rows.length;   // + = 나의 방식이 높음
  $(`#table-summary-${b}`).textContent = fill(T.test.tableSummary, { base: T.test.baseLong[b], n: fmt.int(rows.length),
    cost: `${Math.abs(costCut * 100).toFixed(1)}%`, costDir: costCut >= 0 ? T.test.lower : T.test.higher,
    fill: `${Math.abs(fillGap * 100).toFixed(1)}%p`, fillDir: fillGap >= 0 ? T.test.fillUp : T.test.fillDown });
  const head = T.test.cols.map((c) => fill(c, { base: T.test.baseShort[b] }));
  $(`#series-table-${b}`).innerHTML = table(head, rows.slice(0, ROW_LIMIT).map((r) => [esc(r.part_id), esc(r.site_id),
    groupTag(r.train_quadrant), signed(up(r), `${Math.abs(up(r) * 100).toFixed(1)}%p`),
    `${fmt.int(r[`${b}_stockout_weeks`])} → <b>${fmt.int(r.stockout_weeks)}</b>`, fmt.won(cost(r)),
    `<b>${fmt.won(r.total_cost)}</b>`, signed(cut(r), `${Math.abs((cut(r) ?? 0) * 100).toFixed(1)}%`)]), [3, 4, 5, 6, 7]) +
    (rows.length > ROW_LIMIT ? `<p class="muted small">${fill(T.test.more_rows, { n: ROW_LIMIT })}</p>` : "");
}
async function loadRuns() {
  const runs = await api("/api/runs");
  $("#recent-runs").innerHTML = runs.map((r) => `<li>${fill(T.test.recentLine, { time: (r.created_at || "").replace("T", " "),
    file: esc(r.test_file), share: fmt.pct(r.overall?.met_share), cost: fmt.won(r.overall?.total_cost) })}
    <a href="/api/runs/${r.run_id}/items.csv">CSV</a></li>`).join("");
}

// ---------- 시작 ----------
async function refreshAll() {
  await guarded(loadDatasets);
  if (await loadOverview()) {
    await Promise.all([guarded(loadTest), guarded(loadRuns)]);
  }
}
renderStatic();
document.querySelectorAll("input[type=file]").forEach((i) => i.addEventListener("change", () => upload(i)));
$("#retrain-btn").addEventListener("click", startRetrain);
$("#validate-btn").addEventListener("click", runValidate);
$("#changed-only").addEventListener("change", drawTestScatter);
$("#filter-group").addEventListener("change", renderSeriesTable);
refreshAll();
