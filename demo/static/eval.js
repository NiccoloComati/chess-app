"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pts = (x, d = 1) => (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(d);
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
let SUM = null, SHOW_ALL = false;

// ---------- tooltip ----------
const tip = $("tooltip");
document.addEventListener("mousemove", (e) => {
  const el = e.target.closest("[data-tip]");
  if (!el) { tip.hidden = true; return; }
  tip.innerHTML = el.dataset.tip;
  tip.hidden = false;
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + pad, y = e.clientY + pad;
  if (x + w > innerWidth - 8) x = e.clientX - w - pad;
  if (y + h > innerHeight - 8) y = e.clientY - h - pad;
  tip.style.left = x + "px"; tip.style.top = y + "px";
});
const attr = (html) => esc(html);

// ---------- sections ----------
function tiles(s) {
  const sig = s.ci[0] > 0 ? "Pick scores better" : s.ci[1] < 0 ? "Stockfish #1 scores better" : "No clear difference";
  const t = [
    [sig, `${pts(s.mean_diff)} pts`, `per 100 games when the moves differ · 95% CI ${pts(s.ci[0])} to ${pts(s.ci[1])}`],
    ["Pick better in", pct(s.share_better, 0), `of positions · worse in ${pct(s.share_worse, 0)}`],
    ["Pick differs in", `${s.differ} of ${s.positions}`, `positions (${pct(s.differ / s.positions, 0)}) · ${s.simulated} simulated`],
    ["Across all positions", `${pts(s.overall_effect, 2)} pts`, "per 100 games, counting zero where the moves agree"],
  ];
  $("tiles").innerHTML = t.map(([k, v, sub]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${sub}</div></div>`).join("");
}

function wdl(s) {
  const rows = [["Stockfish #1", s.wdl.sf1], ["Pick", s.wdl.pick]];
  $("wdl").innerHTML = rows.map(([name, t]) => {
    const n = t.w + t.d + t.l;
    const segs = [["Win", t.w, "var(--div-pos)", "#fff"], ["Draw", t.d, "var(--div-mid)", "var(--text-primary)"], ["Loss", t.l, "var(--div-neg)", "#fff"]];
    return `<div class="row"><div class="lab">${name}</div><div class="track" style="height:26px"><div class="strip">${segs.map(([k, c, col, ink]) =>
      `<div class="seg" style="flex:${c} 1 0;background:${col};color:${ink}" data-tip="${attr(`<div class='t'>${name}: ${k}</div>${c} of ${n} games (${pct(c / n)})`)}">${c / n >= 0.06 ? `${k} ${pct(c / n, 0)}` : ""}</div>`).join("")}</div></div>
      <div class="val">${pct((t.w + 0.5 * t.d) / n)} score</div></div>`;
  }).join("") + `<div class="legend" style="margin-top:8px"><span><i style="background:var(--div-pos)"></i>Win</span><span><i style="background:var(--div-mid)"></i>Draw</span><span><i style="background:var(--div-neg)"></i>Loss</span>
    <span>Adjudicated: ${pct(s.wdl.sf1.adjudicated / (s.wdl.sf1.w + s.wdl.sf1.d + s.wdl.sf1.l))} and ${pct(s.wdl.pick.adjudicated / (s.wdl.pick.w + s.wdl.pick.d + s.wdl.pick.l))}</span></div>`;
}

function hist(s) {
  const W = 760, H = 240, L = 40, R = 10, T = 14, B = 34;
  const e = s.hist.edges, c = s.hist.counts;
  const lo = e[0], hi = e[e.length - 1];
  const n = c.reduce((a, b) => a + b, 0);
  const bw = e[1] - e[0];
  // noise-only reference: Normal(0, noise_sd) scaled to the same count
  const dens = [];
  for (let i = 0; i <= 160; i++) {
    const x = lo + (hi - lo) * i / 160;
    dens.push([x, n * bw * Math.exp(-0.5 * (x / s.noise_sd) ** 2) / (s.noise_sd * Math.sqrt(2 * Math.PI))]);
  }
  const ymax = Math.max(...c, ...dens.map((d) => d[1])) * 1.1;
  const X = (v) => L + (v - lo) / (hi - lo) * (W - L - R);
  const Y = (v) => T + (1 - v / ymax) * (H - T - B);
  let g = "";
  const yt = niceStep(ymax);
  for (let v = 0; v <= ymax; v += yt) g += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end" class="ax">${v}</text>`;
  c.forEach((k, i) => {
    const x0 = X(e[i]) + 1, x1 = X(e[i + 1]) - 1, y = Y(k);
    const lab = `${pts(e[i], 0)} to ${pts(e[i + 1], 0)}`;
    g += `<rect x="${x0}" y="${Math.min(y, Y(0) - (k ? 2 : 0))}" width="${x1 - x0}" height="${Math.max(Y(0) - y, k ? 2 : 0)}" rx="3" fill="var(--seq-fill)"
      data-tip="${attr(`<div class='t'>${lab} points</div>${k} positions`)}"/>`;
  });
  g += `<polyline fill="none" stroke="var(--text-secondary)" stroke-width="2" stroke-dasharray="5 4" points="${dens.map(([x, y]) => `${X(x)},${Y(y)}`).join(" ")}"/>`;
  g += `<line x1="${X(0)}" x2="${X(0)}" y1="${T}" y2="${Y(0)}" stroke="var(--text-primary)" stroke-width="1"/>`;
  g += `<line x1="${X(s.mean_diff)}" x2="${X(s.mean_diff)}" y1="${T}" y2="${Y(0)}" stroke="var(--series-2)" stroke-width="2"/>
        <text x="${X(s.mean_diff) + 5}" y="${T + 10}" class="ax" style="fill:var(--text-primary)">mean ${pts(s.mean_diff)}</text>`;
  for (let v = -40; v <= 40; v += 10) g += `<text x="${X(v / 100)}" y="${H - B + 16}" text-anchor="middle" class="ax">${v > 0 ? "+" : ""}${v}</text>`;
  g += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle" class="ax">Pick minus Stockfish #1 (points per 100 games) · Stockfish #1 better ← → Pick better</text>`;
  $("hist").innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart-svg" role="img" aria-label="Histogram of per-position differences">${g}</svg>
    <div class="legend" style="margin-left:${L}px"><span><i style="background:var(--seq-fill);border-radius:2px"></i>Positions</span>
    <span><i style="background:none;border-top:2px dashed var(--text-secondary);border-radius:0;height:0;width:16px;vertical-align:3px"></i>Noise only (sd ${(s.noise_sd * 100).toFixed(1)})</span>
    <span><i style="background:var(--series-2);border-radius:0;width:3px"></i>Mean</span>
    <span>Observed sd ${(s.sd_diff * 100).toFixed(1)}</span></div>`;
}
function niceStep(max) {
  const raw = max / 4, p = 10 ** Math.floor(Math.log10(raw || 1));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) || p * 10;
}

function groups(s) {
  const sets = [["Rating band", s.by_band], ["Position (Stockfish eval)", s.by_eval], ["Maia-3's predicted gain", s.by_pred]];
  const all = sets.flatMap(([, g]) => g).flatMap((r) => r.ci).concat([s.ci[0], s.ci[1], 0]);
  let lo = Math.min(...all), hi = Math.max(...all);
  const pad = (hi - lo) * 0.08 || 0.02;
  lo -= pad; hi += pad;
  const X = (v) => ((v - lo) / (hi - lo)) * 100;
  const step = [0.01, 0.02, 0.05, 0.1, 0.2].find((st) => (hi - lo) / st <= 8);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(+v.toFixed(3));
  const grid = ticks.map((t) => `<div class="gridline" style="left:${X(t)}%${Math.abs(t) < 1e-9 ? ";border-left:1px solid var(--text-secondary)" : ""}"></div>`).join("");
  const rowHtml = (label, r) => {
    const tipH = `<div class='t'>${esc(label)}</div>Mean ${pts(r.mean)} points per 100 games<br>95% CI ${pts(r.ci[0])} to ${pts(r.ci[1])}<br>${r.n} positions`;
    return `<div class="row" data-tip="${attr(tipH)}"><div class="lab" style="font-weight:500">${esc(label)}</div><div class="track">${grid}
      <div class="whisker" style="left:${X(r.ci[0])}%;width:${X(r.ci[1]) - X(r.ci[0])}%"></div>
      <div class="dot practical" style="left:${X(r.mean)}%"></div></div><div class="val">${pts(r.mean)} <span style="opacity:.7">n=${r.n}</span></div></div>`;
  };
  let html = rowHtml("All positions", { mean: s.mean_diff, ci: s.ci, n: s.simulated });
  for (const [title, g] of sets) html += `<div class="group-title">${title}</div>` + g.map((r) => rowHtml(r.group, r)).join("");
  html += `<div class="row"><div></div><div class="axis">${ticks.map((t) => `<span style="left:${X(t)}%">${pts(t, 0)}</span>`).join("")}</div><div></div></div>`;
  $("groups").innerHTML = html;
}

function sanity(s) {
  const rows = s.sanity.by_eval;
  const X = (v) => v * 100;
  $("legend-sanity").innerHTML = `<span><i style="background:var(--series-3)"></i>Simulated (Maia-2 play-outs)</span><span><i style="background:var(--series-4)"></i>Real game result</span>`;
  const grid = [0, 0.25, 0.5, 0.75, 1].map((t) => `<div class="gridline" style="left:${X(t)}%"></div>`).join("");
  $("sanity").innerHTML = rows.map((r) => `<div class="row" data-tip="${attr(`<div class='t'>Eval ${esc(r.bucket)}</div>Simulated ${pct(r.sim)}<br>Real ${pct(r.real)}<br>${r.n} positions`)}">
      <div class="lab" style="font-weight:500">${esc(r.bucket)}</div><div class="track">${grid}
      <div class="connector" style="left:${Math.min(X(r.sim), X(r.real))}%;width:${Math.abs(X(r.sim) - X(r.real))}%"></div>
      <div class="dot" style="left:${X(r.real)}%;background:var(--series-4)"></div>
      <div class="dot" style="left:${X(r.sim)}%;background:var(--series-3)"></div></div>
      <div class="val">${pct(r.sim, 0)} / ${pct(r.real, 0)} <span style="opacity:.7">n=${r.n}</span></div></div>`).join("") +
    `<div class="row"><div></div><div class="axis">${[0, 0.25, 0.5, 0.75, 1].map((t) => `<span style="left:${X(t)}%;transform:translateX(${t === 0 ? "0" : t === 1 ? "-100%" : "-50%"})">${pct(t, 0)}</span>`).join("")}</div><div></div></div>`;
  $("sanity-note").textContent = `Per position, simulated score vs real result: r = ${s.sanity.r_real.toFixed(2)}; vs Maia-3's expectation: r = ${s.sanity.r_root.toFixed(2)}.`;
}

function real(s) {
  const r = s.real || {};
  const rows = [["Played Stockfish #1", r.sf1], ["Played the pick", r.pick]].filter(([, v]) => v);
  $("real").innerHTML = rows.length ? `<table class="data"><thead><tr><th>Player chose</th><th>Positions</th><th>Actual score</th><th>vs Maia-3 expectation</th><th>95% CI</th></tr></thead><tbody>${rows.map(([k, v]) =>
    `<tr><td>${k}</td><td>${v.n}</td><td>${pct(v.score)}</td><td>${pts(v.vs_expected)} pts</td><td>${pts(v.ci[0])} to ${pts(v.ci[1])}</td></tr>`).join("")}</tbody></table>`
    : `<p class="footnote">No positions where the player chose either move.</p>`;
}

function positions(s) {
  const rows = [...s.per_position].sort((a, b) => (b.pick_score - b.sf1_score) - (a.pick_score - a.sf1_score));
  const shown = SHOW_ALL ? rows : rows.slice(0, 15).concat(rows.length > 30 ? rows.slice(-15) : rows.slice(15));
  $("all-toggle").textContent = SHOW_ALL ? "Show best and worst 15" : `Show all ${rows.length}`;
  $("all-toggle").hidden = rows.length <= 30;
  const link = (p) => {
    const side = p.fen.split(" ")[1];
    const [w, b] = side === "w" ? [p.self_elo, p.oppo_elo] : [p.oppo_elo, p.self_elo];
    return `/?moves=${p.moves.join(",")}&white=${w}&black=${b}${side === "b" ? "&flip=1" : ""}&analyze=1`;
  };
  $("positions").innerHTML = `<table class="data clickable"><thead><tr><th>Position</th><th>Ratings (you–opp)</th><th>Stockfish #1</th><th>Pick</th><th>cp given up</th>
    <th>Predicted gain</th><th>After SF #1</th><th>After pick</th><th>Difference</th></tr></thead><tbody>${shown.map((p) => {
      const d = p.pick_score - p.sf1_score;
      return `<tr onclick="window.open('${link(p)}','_blank')"><td>${esc(p.id)}, move ${Math.floor(p.moves.length / 2) + 1}</td><td>${p.self_elo}–${p.oppo_elo}</td>
        <td>${esc(p.sf1)}</td><td>${esc(p.pick)}</td><td>${p.cp_given}</td><td>${pts(p.pred)}</td><td>${pct(p.sf1_score, 0)}</td><td>${pct(p.pick_score, 0)}</td>
        <td><b>${pts(d, 0)}</b></td></tr>`;
    }).join("")}</tbody></table>`;
}

function render() {
  const s = SUM;
  $("empty").hidden = !!(s && s.simulated);
  $("content").hidden = !(s && s.simulated);
  if (!s || !s.simulated) return;
  document.querySelectorAll("[data-maxplies]").forEach((e) => (e.textContent = (s.settings && s.settings.max_plies) || 160));
  tiles(s); wdl(s); hist(s); groups(s); sanity(s); real(s); positions(s);
  const st = s.settings || {};
  $("settings").textContent = `Run "${s.run}": ${s.positions} positions sampled (one per game, move 11 on, ≥30 s on the clock), ` +
    `${s.rollouts} play-outs per move, margin ${st.margin}cp, Stockfish depth ${st.depth} (≤${st.time_cap}s), ranker ${st.maia3}, play-outs by Maia-2 blitz. ` +
    `No clocks in play-outs, so no losses on time.`;
}

async function load(run) {
  const r = await fetch("/api/eval" + (run ? `?run=${encodeURIComponent(run)}` : ""));
  const j = await r.json();
  $("run").innerHTML = j.runs.map((n) => `<option ${n === j.run ? "selected" : ""}>${esc(n)}</option>`).join("");
  $("run").hidden = j.runs.length < 2;
  SUM = j.summary;
  render();
}
$("run").onchange = (e) => load(e.target.value);
$("all-toggle").onclick = () => { SHOW_ALL = !SHOW_ALL; positions(SUM); };
const q = new URLSearchParams(location.search);
if (q.get("theme")) document.documentElement.dataset.theme = q.get("theme");
load(q.get("run"));
