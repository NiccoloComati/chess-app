"use strict";

// ---------- state ----------
const S = {
  startFen: null,      // null = standard start
  moves: [],           // full game line (uci)
  ply: 0,              // number of moves shown
  flipped: false,
  info: null,          // /api/position result for the shown position
  analysis: null,      // /api/analyze result for the shown position (or null)
  selected: null,      // selected square name
  hover: null,         // {cand, reply} | {instinct}
  outcome: "maia",     // layer 3 colouring
  table: false,
  busy: false,
};
const cache = new Map();
const $ = (id) => document.getElementById(id);
const FILES = "abcdefgh";

// ---------- helpers ----------
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const css = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
function fmtCp(cp) {
  if (cp === null || cp === undefined) return "–";
  if (Math.abs(cp) >= 9000) return cp > 0 ? "mate" : "mated";
  return (cp >= 0 ? "+" : "") + (cp / 100).toFixed(2);
}
async function api(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function setStatus(text, kind = "") {
  const el = $("status");
  el.textContent = text;
  el.className = "status " + kind;
}

// colour: OKLab interpolation for the diverging scale
function hexToRgb(h) { h = h.replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255); }
const toLin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const fromLin = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
function rgbToOklab([r, g, b]) {
  r = toLin(r); g = toLin(g); b = toLin(b);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
          1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
          0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
function oklabToRgb([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
          -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
          -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s].map((c) => Math.min(1, Math.max(0, fromLin(c))));
}
let DOMAIN = [0.25, 0.75]; // set per analysis in renderLayer3: symmetric around CENTER (grey); red = worse for you than now, blue = better
let CENTER = 0.5;
function divColor(score) {
  const t = Math.max(-1, Math.min(1, ((score - CENTER) / (DOMAIN[1] - CENTER))));
  const mid = rgbToOklab(hexToRgb(css("--div-mid")));
  const end = rgbToOklab(hexToRgb(css(t < 0 ? "--div-neg" : "--div-pos")));
  const k = Math.abs(t);
  const rgb = oklabToRgb(mid.map((v, i) => v + (end[i] - v) * k));
  return { css: `rgb(${rgb.map((c) => Math.round(c * 255)).join(",")})`, ink: luminance(rgb) > 0.4 ? "#191919" : "#ffffff" };
}
function luminance(rgb) { const [r, g, b] = rgb.map(toLin); return 0.2126 * r + 0.7152 * g + 0.0722 * b; }

// ---------- board ----------
function parseFen(fen) {
  const pieces = {};
  const rows = fen.split(" ")[0].split("/");
  rows.forEach((row, i) => {
    let f = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) { f += +ch; continue; }
      pieces[FILES[f] + (8 - i)] = ch;
      f++;
    }
  });
  return pieces;
}
function sqXY(name) {
  const f = FILES.indexOf(name[0]), r = +name[1] - 1;
  const col = S.flipped ? 7 - f : f, row = S.flipped ? r : 7 - r;
  return [col * 100 + 50, row * 100 + 50];
}
function arrow(from, to, color, width, opacity = 1) {
  const [x1, y1] = sqXY(from), [x2, y2] = sqXY(to);
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len;
  const head = Math.max(22, width * 2.4), hw = Math.max(16, width * 1.9);
  const sx = x1 + ux * 18, sy = y1 + uy * 18;
  const ex = x2 - ux * 12, ey = y2 - uy * 12;
  const bx = ex - ux * head, by = ey - uy * head;
  const px = -uy, py = ux;
  return `<g opacity="${opacity}" pointer-events="none">
    <line x1="${sx}" y1="${sy}" x2="${bx}" y2="${by}" stroke="${color}" stroke-width="${width}" stroke-linecap="round"/>
    <polygon points="${ex},${ey} ${bx + px * hw},${by + py * hw} ${bx - px * hw},${by - py * hw}" fill="${color}"/></g>`;
}
function renderBoard() {
  if (!S.info) return;
  const A = S.analysis;
  let fen = S.info.fen, last = S.info.last_move, arrows = "", note = "";
  const h = S.hover;
  const cand = A && h && h.cand ? A.candidates.find((c) => c.uci === h.cand) : null;
  if (cand) {
    fen = cand.fen_after;
    last = cand.uci;
    const col = cand.uci === A.pick ? css("--series-2") : cand.uci === A.sf_pick ? css("--series-1") : css("--text-secondary");
    arrows += arrow(cand.uci.slice(0, 2), cand.uci.slice(2, 4), col, 10, 0.35);
    for (const r of cand.replies) {
      const on = h.reply ? (h.reply === r.uci ? 0.95 : 0.12) : 0.3 + 0.6 * r.p;
      arrows += arrow(r.uci.slice(0, 2), r.uci.slice(2, 4), css("--reply-arrow"), 3 + 22 * r.p, on);
    }
    note = `After ${esc(cand.san)}: opponent's likely replies` + (h.reply ? "" : " (arrow width = probability)");
  } else if (A && h && h.instinct) {
    arrows += arrow(h.instinct.slice(0, 2), h.instinct.slice(2, 4), css("--seq-strong"), 14, 0.85);
  } else if (A) {
    const sf = A.sf_pick, pk = A.pick;
    if (sf) arrows += arrow(sf.slice(0, 2), sf.slice(2, 4), css("--series-1"), sf === pk ? 18 : 13, 0.9);
    if (pk) arrows += arrow(pk.slice(0, 2), pk.slice(2, 4), css("--series-2"), sf === pk ? 7 : 13, 0.95);
  }
  const pieces = parseFen(fen);
  const targets = new Set();
  if (S.selected && !cand) for (const m of S.info.legal) if (m.from === S.selected) targets.add(m.to);
  let svg = "";
  for (let row = 0; row < 8; row++) for (let col = 0; col < 8; col++) {
    const f = S.flipped ? 7 - col : col, r = S.flipped ? row : 7 - row;
    const name = FILES[f] + (r + 1);
    const light = (f + r) % 2 === 1;
    svg += `<rect class="sq" data-sq="${name}" x="${col * 100}" y="${row * 100}" width="100" height="100" fill="${light ? css("--sq-light") : css("--sq-dark")}"/>`;
    if (last && (name === last.slice(0, 2) || name === last.slice(2, 4)))
      svg += `<rect x="${col * 100}" y="${row * 100}" width="100" height="100" fill="${css("--sq-last")}" pointer-events="none"/>`;
    if (name === S.selected && !cand)
      svg += `<rect x="${col * 100}" y="${row * 100}" width="100" height="100" fill="${css("--sq-hi")}" pointer-events="none"/>`;
    if (col === 0) svg += `<text x="6" y="${row * 100 + 20}" font-size="16" fill="${light ? css("--sq-dark") : css("--sq-light")}" pointer-events="none">${r + 1}</text>`;
    if (row === 7) svg += `<text x="${col * 100 + 86}" y="794" font-size="16" fill="${light ? css("--sq-dark") : css("--sq-light")}" pointer-events="none">${FILES[f]}</text>`;
  }
  for (const [sq, p] of Object.entries(pieces)) {
    const [x, y] = sqXY(sq);
    const code = (p === p.toUpperCase() ? "w" : "b") + p.toUpperCase();
    svg += `<image href="/pieces/${code}.svg" x="${x - 50}" y="${y - 50}" width="100" height="100" pointer-events="none"/>`;
  }
  for (const t of targets) {
    const [x, y] = sqXY(t);
    const occ = pieces[t];
    svg += occ ? `<circle cx="${x}" cy="${y}" r="44" fill="none" stroke="rgba(0,0,0,.28)" stroke-width="7" pointer-events="none"/>`
               : `<circle cx="${x}" cy="${y}" r="15" fill="rgba(0,0,0,.25)" pointer-events="none"/>`;
  }
  svg += arrows;
  $("board").innerHTML = svg;
  const pn = $("preview-note");
  pn.hidden = !note;
  pn.innerHTML = note;
}

function onBoardClick(e) {
  const sq = e.target.getAttribute && e.target.getAttribute("data-sq");
  if (!sq || !S.info || S.busy) return;
  const legal = S.info.legal;
  if (S.selected) {
    const ms = legal.filter((m) => m.from === S.selected && m.to === sq);
    if (ms.length) {
      const m = ms.find((x) => x.uci.length === 4) || ms.find((x) => x.uci.endsWith("q")) || ms[0];
      playMove(m.uci);
      return;
    }
  }
  S.selected = legal.some((m) => m.from === sq) ? (S.selected === sq ? null : sq) : null;
  renderBoard();
}

function playMove(uci) {
  S.moves = S.moves.slice(0, S.ply).concat([uci]);
  S.ply = S.moves.length;
  S.selected = null;
  refresh();
}

// ---------- position & navigation ----------
function settings() {
  const turn = S.info ? S.info.turn : "w";
  const we = +$("white-elo").value || 1500, be = +$("black-elo").value || 1500;
  return {
    self_elo: turn === "w" ? we : be, oppo_elo: turn === "w" ? be : we,
    model: $("model").value, margin: +$("margin").value, multipv: +$("multipv").value,
    depth: +$("depth").value, leaf_engine: $("leaf-engine").checked,
  };
}
const shownMoves = () => S.moves.slice(0, S.ply);
const analysisKey = () => JSON.stringify([S.startFen, shownMoves(), settings()]);

async function refresh() {
  try {
    S.info = await api("/api/position", { fen: S.startFen, moves: shownMoves() });
  } catch (err) { setStatus(err.message, "error"); return; }
  S.analysis = cache.get(analysisKey()) || null;
  S.hover = null;
  renderBoard();
  renderMoves();
  renderLayers();
  const side = S.info.turn === "w" ? "White" : "Black";
  if (!S.busy) setStatus(S.info.game_over ? `Game over (${S.info.result})` : `${side} to move${S.analysis ? "" : ": press Analyse"}`);
}

function renderMoves() {
  const el = $("movelist");
  const sans = S.info.history_san;
  // history_san covers shown moves only; show the full line using cached SAN where possible
  const all = S.fullSan && S.fullSan.length >= S.moves.length ? S.fullSan.slice(0, S.moves.length) : sans;
  const startBlack = (S.startFen || "").split(" ")[1] === "b";
  const startNo = S.startFen ? +S.startFen.split(" ")[5] || 1 : 1;
  let html = "";
  all.forEach((san, i) => {
    const idx = i + (startBlack ? 1 : 0);
    if (idx % 2 === 0) html += `<span class="no">${startNo + idx / 2}.</span>`;
    else if (i === 0) html += `<span class="no">${startNo}...</span>`;
    html += `<span class="mv${i + 1 === S.ply ? " cur" : ""}" data-ply="${i + 1}">${esc(san)}</span> `;
  });
  el.innerHTML = html || `<span class="no">No moves yet. Click a piece to move.</span>`;
  const cur = el.querySelector(".cur");
  if (cur) cur.scrollIntoView({ block: "nearest" });
  if (S.ply === S.moves.length) S.fullSan = sans.slice();
}

function go(ply) {
  S.ply = Math.max(0, Math.min(S.moves.length, ply));
  S.selected = null;
  refresh();
}

// ---------- analysis ----------
async function analyse() {
  if (!S.info || S.busy || S.info.game_over) return;
  const key = analysisKey();
  const st = settings();
  S.busy = true;
  $("analyze").disabled = true;
  setStatus(`Analysing: Stockfish depth ${st.depth}, then ${st.model} replies and outcomes${st.leaf_engine ? ", then Stockfish on each reply" : ""}…`, "busy");
  const t0 = performance.now();
  try {
    const res = await api("/api/analyze", { fen: S.startFen, moves: shownMoves(), ...st });
    cache.set(key, res);
    if (analysisKey() === key) S.analysis = res;
    setStatus(`Done in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
  } catch (err) {
    setStatus(err.message, "error");
  } finally {
    S.busy = false;
    $("analyze").disabled = false;
    renderBoard();
    renderLayers();
  }
}

// ---------- tooltip ----------
const tip = $("tooltip");
function showTip(html, e) {
  tip.innerHTML = html;
  tip.hidden = false;
  moveTip(e);
}
function moveTip(e) {
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + pad, y = e.clientY + pad;
  if (x + w > innerWidth - 8) x = e.clientX - w - pad;
  if (y + h > innerHeight - 8) y = e.clientY - h - pad;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}
const hideTip = () => { tip.hidden = true; };
const kv = (rows) => `<table>${rows.map(([k, v]) => `<tr><td class="k">${k}</td><td>${v}</td></tr>`).join("")}</table>`;

// ---------- layers ----------
function tags(c, A) {
  let t = "";
  if (c.uci === A.sf_pick) t += `<span class="tag" style="color:var(--series-1)">SF #1</span>`;
  if (c.uci === A.pick) t += `<span class="tag" style="color:var(--series-2)">Pick</span>`;
  return t;
}
function row(attrs, lab, track, val, cls = "") {
  return `<div class="row ${cls}" ${attrs}><div class="lab">${lab}</div><div class="track">${track}</div><div class="val">${val}</div></div>`;
}

function renderLayers() {
  const A = S.analysis;
  $("empty").hidden = !!A;
  $("layers").hidden = !A;
  renderVerdict();
  if (!A) return;
  const st = A.settings;
  document.querySelectorAll("[data-you-elo]").forEach((e) => (e.textContent = st.self_elo));
  document.querySelectorAll("[data-opp-elo]").forEach((e) => (e.textContent = st.oppo_elo));
  document.querySelectorAll("[data-mass]").forEach((e) => (e.textContent = pct(st.mass, 0)));
  const engineOk = A.candidates.some((c) => c.engine_value !== null && c.engine_value !== undefined);
  if (!engineOk && S.outcome === "engine") S.outcome = "maia";
  document.querySelectorAll("[data-outcome]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.outcome === S.outcome));
    b.disabled = b.dataset.outcome === "engine" && !engineOk;
  });
  renderLayer0(A); renderLayer1(A); renderLayer2(A); renderLayer3(A); renderLayer4(A);
  const t = A.timings;
  const parts = [["Stockfish candidates", t.stockfish_candidates], ["Maia replies", t.maia_replies],
                 ["Maia outcomes", t.maia_outcomes], ["Stockfish on replies", t.stockfish_leaves]]
    .filter(([, v]) => v !== undefined).map(([k, v]) => `${k} ${v.toFixed(2)}s`);
  $("timings").textContent = "Timings: " + parts.join(" · ") + ".";
}

function renderVerdict() {
  const el = $("verdict");
  const A = S.analysis;
  if (!A || !A.pick) { el.hidden = true; return; }
  const c = Object.fromEntries(A.candidates.map((x) => [x.uci, x]));
  const pk = c[A.pick], sf = c[A.sf_pick];
  const st = A.settings;
  el.hidden = false;
  if (A.pick === A.sf_pick) {
    el.className = "verdict agree";
    el.innerHTML = `<b>Agrees with Stockfish: ${esc(pk.san)}</b>
      <div class="meta">Expected score ${pct(pk.value)} for ${A.you} (${st.self_elo}) against a ${st.oppo_elo}-rated opponent. Hover over any row to see the position and replies.</div>`;
  } else {
    const gain = (pk.value - sf.value) * 100, loss = sf.cp - pk.cp;
    el.className = "verdict";
    el.innerHTML = `<b>Practical pick: ${esc(pk.san)}</b> instead of Stockfish's ${esc(sf.san)}
      <div class="meta">+${gain.toFixed(1)} points per 100 games by the human model (${pct(pk.value)} vs ${pct(sf.value)}), giving up ${loss}cp by Stockfish.
      Small gaps are within the noise of a one-reply look-ahead.</div>`;
  }
}

function renderLayer0(A) {
  const rows = A.instinct.filter((r, i) => r.p >= 0.01 || i < 3).slice(0, 8);
  const max = Math.max(...rows.map((r) => r.p));
  $("chart0").innerHTML = rows.map((r) =>
    row(`data-instinct="${r.uci}" data-tip='${esc(JSON.stringify(r))}'`, esc(r.san),
        `<div class="bar" style="width:${(r.p / max) * 100}%;background:var(--seq-fill)"></div>`, pct(r.p, 0))).join("") +
    `<div class="val" style="text-align:left;margin:8px 0 0 106px">Maia-3's own expected score for you here: ${pct(A.root_score)} (W ${pct(A.root_wdl[0], 0)} · D ${pct(A.root_wdl[1], 0)} · L ${pct(A.root_wdl[2], 0)})</div>`;
}

function renderLayer1(A) {
  const best = A.candidates[0].cp, margin = A.settings.margin;
  const maxLoss = Math.max(...A.candidates.map((c) => best - c.cp));
  const scale = Math.max(margin * 2, Math.min(maxLoss, 600), 20);
  const mpos = Math.min(margin / scale, 1) * 100;
  $("chart1").innerHTML = A.candidates.map((c) => {
    const loss = best - c.cp;
    const w = loss <= 0 ? 0 : Math.max(0.6, Math.min(loss / scale, 1) * 100);
    const track = `<div class="bar" style="width:${w}%;background:var(--series-1)"></div>
      ${c.sf_rank === 1 ? `<div class="marker" style="left:${mpos}%"><span>margin ${margin}cp</span></div>` : `<div class="marker" style="left:${mpos}%"></div>`}`;
    return row(`data-cand="${c.uci}" data-layer="1"`, esc(c.san) + tags(c, A), track,
               `${fmtCp(c.cp)}${loss > 0 ? ` <span style="opacity:.7">(−${loss})</span>` : ""}`, c.eligible ? "" : "dim");
  }).join("") + axisHtml([[0, "best"], [0.5, `${Math.round(scale / 2)}cp below`], [1, `${Math.round(scale)}cp below`]]);
}

function strip(c, colorFn, labelFn, tipKind) {
  if (c.terminal) return `<div class="strip"><div class="term">${c.terminal === "checkmate" ? "Checkmate: no reply" : "Draw: no reply"}</div></div>`;
  return `<div class="strip">${c.replies.map((r) => {
    const col = colorFn(r);
    const lab = r.p >= 0.07 ? labelFn(r) : "";
    return `<div class="seg" data-cand="${c.uci}" data-reply="${r.uci}" data-tipkind="${tipKind}"
      style="flex:${r.p} 1 0;background:${col.css};color:${col.ink}">${esc(lab)}</div>`;
  }).join("")}</div>`;
}

function renderLayer2(A) {
  const neutral = { css: "var(--seg-neutral)", ink: "var(--text-primary)" };
  $("chart2").innerHTML = A.candidates.map((c) =>
    row(`data-cand="${c.uci}" data-layer="2"`, esc(c.san) + tags(c, A),
        strip(c, () => neutral, (r) => r.san, "reply"),
        c.terminal ? "" : `${c.replies.length} repl${c.replies.length === 1 ? "y" : "ies"} · ${pct(c.coverage, 0)}`, c.eligible ? "" : "dim")).join("");
}

function scoreOf(r) { return S.outcome === "engine" ? r.engine_score : r.score; }

function renderLayer3(A) {
  // Colour relative to the current position: grey = your expected score now (Maia value head, or
  // Stockfish's best move converted to a score in the engine view). The half-width is the
  // probability-weighted 90th percentile of deviations, so one rare reply cannot wash the scale out.
  const best = A.candidates[0];
  CENTER = S.outcome === "engine" ? best.engine_score : A.root_score;
  const devs = A.candidates.flatMap((c) => c.replies.map((r) => [Math.abs(scoreOf(r) - CENTER), r.p]))
    .filter(([d]) => !Number.isNaN(d)).sort((x, y) => x[0] - y[0]);
  const totW = devs.reduce((s, [, w]) => s + w, 0);
  let acc = 0, q90 = devs.length ? devs[devs.length - 1][0] : 0.05;
  for (const [d, w] of devs) { acc += w; if (acc >= 0.9 * totW) { q90 = d; break; } }
  const half = Math.min(0.5, Math.max(0.03, Math.ceil(q90 * 100 - 1e-9) / 100));
  DOMAIN = [CENTER - half, CENTER + half];
  $("chart3").innerHTML = A.candidates.map((c) => {
    const sc = c.replies.map(scoreOf).filter((x) => x !== null && x !== undefined);
    const lo3 = pct(Math.min(...sc), 0), hi3 = pct(Math.max(...sc), 0);
    const val = c.terminal ? "" : lo3 === hi3 ? lo3 : `${lo3}–${hi3}`;
    return row(`data-cand="${c.uci}" data-layer="3"`, esc(c.san) + tags(c, A),
               strip(c, (r) => divColor(scoreOf(r)), (r) => Math.round(scoreOf(r) * 100), "outcome"), val, c.eligible ? "" : "dim");
  }).join("");
  const stops = [];
  for (let i = 0; i <= 10; i++) stops.push(divColor(DOMAIN[0] + (DOMAIN[1] - DOMAIN[0]) * i / 10).css);
  $("legend3").innerHTML = `<span>≤${pct(DOMAIN[0], 0)} worse than now</span>
    <div class="grad" style="background:linear-gradient(90deg,${stops.join(",")})"></div><span>≥${pct(DOMAIN[1], 0)} better</span>
    <span class="note">Grey = ${pct(CENTER, 0)}, ${S.outcome === "engine" ? "Stockfish's view of" : "Maia's expected score in"} the current position</span>`;
}

function niceTicks(lo, hi) {
  const span = hi - lo;
  const step = [0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2].find((s) => span / s <= 6) || 0.25;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(4));
  return out;
}
function tickDecimals(ticks) {
  const step = ticks.length > 1 ? Math.round((ticks[1] - ticks[0]) * 1000) / 10 : 1; // in percentage points
  return Number.isInteger(step) ? 0 : 1;
}
function axisHtml(ticks) {
  const tf = (x) => (x <= 0.001 ? "translateX(0)" : x >= 0.999 ? "translateX(-100%)" : "translateX(-50%)");
  return `<div class="row"><div></div><div class="axis">${ticks.map(([x, l]) =>
    `<span style="left:${x * 100}%;transform:${tf(x)}">${l}</span>`).join("")}</div><div></div></div>`;
}

function renderLayer4(A) {
  const hasEng = A.candidates.some((c) => c.engine_value !== null && c.engine_value !== undefined);
  const vals = A.candidates.flatMap((c) => [c.value, hasEng ? c.engine_value : null]).filter((v) => v !== null && v !== undefined);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = Math.max(0.01, (hi - lo) * 0.12);
  lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
  const X = (v) => ((v - lo) / (hi - lo)) * 100;
  const ticks = niceTicks(lo, hi);
  const grid = ticks.map((t) => `<div class="gridline" style="left:${X(t)}%"></div>`).join("");
  $("legend4").innerHTML = `<span><i style="background:var(--series-2)"></i>Expected score: human replies × human-game outcomes</span>` +
    (hasEng ? `<span><i style="background:var(--series-1)"></i>Same replies × Stockfish-implied outcomes</span>` : "");
  const order = [...A.candidates].sort((a, b) => b.value - a.value);
  $("chart4").innerHTML = order.map((c) => {
    let track = grid;
    if (hasEng && c.engine_value !== null) {
      const a = Math.min(X(c.value), X(c.engine_value)), b = Math.max(X(c.value), X(c.engine_value));
      track += `<div class="connector" style="left:${a}%;width:${b - a}%"></div><div class="dot engine" style="left:${X(c.engine_value)}%"></div>`;
    }
    track += `<div class="dot practical" style="left:${X(c.value)}%"></div>`;
    return row(`data-cand="${c.uci}" data-layer="4"`, esc(c.san) + tags(c, A), track, pct(c.value), c.eligible ? "" : "dim");
  }).join("") + axisHtml(ticks.map((t) => [X(t) / 100, pct(t, tickDecimals(ticks))]));

  const sf = A.candidates.find((c) => c.uci === A.sf_pick);
  $("table4").innerHTML = `<table class="data"><thead><tr><th>Move</th><th>SF rank</th><th>SF eval</th><th>In margin</th>
    <th>Expected score</th><th>Stockfish-implied</th><th>vs SF #1 (pts/100 games)</th></tr></thead><tbody>${order.map((c) =>
    `<tr><td>${esc(c.san)}${c.uci === A.pick ? " (pick)" : ""}</td><td>${c.sf_rank}</td><td>${fmtCp(c.cp)}</td><td>${c.eligible ? "yes" : "no"}</td>
     <td>${pct(c.value)}</td><td>${c.engine_value === null || c.engine_value === undefined ? "–" : pct(c.engine_value)}</td>
     <td>${((c.value - sf.value) * 100).toFixed(1)}</td></tr>`).join("")}</tbody></table>`;
  $("chart4").hidden = S.table;
  $("legend4").hidden = S.table;
  $("table4").hidden = !S.table;
  $("table-toggle").textContent = S.table ? "Show as chart" : "Show as table";
  $("table-toggle").setAttribute("aria-pressed", String(S.table));
}

// ---------- hover linking ----------
function setHover(h) {
  const same = JSON.stringify(h) === JSON.stringify(S.hover);
  if (same) return;
  S.hover = h;
  document.querySelectorAll(".row.hover").forEach((r) => r.classList.remove("hover"));
  document.querySelectorAll(".seg.hl").forEach((r) => r.classList.remove("hl"));
  if (h && h.cand) {
    document.querySelectorAll(`.row[data-cand="${h.cand}"]`).forEach((r) => r.classList.add("hover"));
    if (h.reply) document.querySelectorAll(`.seg[data-cand="${h.cand}"][data-reply="${h.reply}"]`).forEach((s) => s.classList.add("hl"));
  }
  if (h && h.instinct) document.querySelectorAll(`.row[data-instinct="${h.instinct}"]`).forEach((r) => r.classList.add("hover"));
  renderBoard();
}

function tipFor(target) {
  const A = S.analysis;
  if (!A) return null;
  const st = A.settings;
  if (target.dataset.instinct) {
    const r = JSON.parse(target.dataset.tip);
    return `<div class="t">${esc(r.san)}</div>` + kv([[`Maia-3 at ${st.self_elo}`, pct(r.p)],
      ["Stockfish", r.cp === null || r.cp === undefined ? `not in top ${st.multipv}` : fmtCp(r.cp)]]);
  }
  const c = A.candidates.find((x) => x.uci === target.dataset.cand);
  if (!c) return null;
  if (target.dataset.reply) {
    const r = c.replies.find((x) => x.uci === target.dataset.reply);
    const rows = [[`P(reply) at ${st.oppo_elo}`, `${pct(r.p)} <span class="k">(raw ${pct(r.raw_p)})</span>`],
      ["Human-game W / D / L for you", `${pct(r.wdl[0], 0)} / ${pct(r.wdl[1], 0)} / ${pct(r.wdl[2], 0)}`],
      ["Expected score (Maia)", pct(r.score)]];
    if (r.engine_score !== null && r.engine_score !== undefined)
      rows.push(["Stockfish eval for you", fmtCp(r.engine_cp)], ["Stockfish-implied score", pct(r.engine_score)]);
    if (r.terminal) rows.push(["Result", r.terminal]);
    return `<div class="t">${esc(c.san)} … ${esc(r.san)}</div>` + kv(rows);
  }
  const best = A.candidates[0].cp;
  const sf = A.candidates.find((x) => x.uci === A.sf_pick);
  const rows = [["Stockfish eval for you", `${fmtCp(c.cp)} (rank ${c.sf_rank})`],
    ["Below Stockfish's best", `${best - c.cp}cp ${c.eligible ? "(inside margin)" : "(outside margin)"}`],
    ["Expected score (human model)", pct(c.value)]];
  if (c.engine_value !== null && c.engine_value !== undefined) rows.push(["Stockfish-implied, same replies", pct(c.engine_value)]);
  rows.push(["vs Stockfish #1", `${((c.value - sf.value) * 100).toFixed(1)} pts / 100 games`]);
  if (!c.terminal) rows.push(["Replies kept", `${c.replies.length}, covering ${pct(c.coverage, 0)}`]);
  return `<div class="t">${esc(c.san)}</div>` + kv(rows);
}

function bindHover() {
  const right = document.querySelector(".right");
  right.addEventListener("mousemove", (e) => {
    const seg = e.target.closest(".seg");
    const r = e.target.closest(".row[data-cand], .row[data-instinct]");
    const el = seg || r;
    if (!el) { setHover(null); hideTip(); return; }
    if (seg) setHover({ cand: seg.dataset.cand, reply: seg.dataset.reply });
    else if (r.dataset.cand) setHover({ cand: r.dataset.cand });
    else setHover({ instinct: r.dataset.instinct });
    const html = tipFor(el);
    if (html) showTip(html, e); else hideTip();
  });
  right.addEventListener("mouseleave", () => { setHover(null); hideTip(); });
}

// ---------- wiring ----------
function init() {
  $("board").addEventListener("click", onBoardClick);
  $("nav-start").onclick = () => go(0);
  $("nav-back").onclick = () => go(S.ply - 1);
  $("nav-fwd").onclick = () => go(S.ply + 1);
  $("nav-end").onclick = () => go(S.moves.length);
  $("flip").onclick = () => { S.flipped = !S.flipped; renderBoard(); };
  $("reset").onclick = () => { S.startFen = null; S.moves = []; S.ply = 0; S.fullSan = []; refresh(); };
  $("movelist").addEventListener("click", (e) => { const p = e.target.dataset.ply; if (p) go(+p); });
  $("analyze").onclick = analyse;
  $("table-toggle").onclick = () => { S.table = !S.table; renderLayers(); };
  document.querySelectorAll("[data-outcome]").forEach((b) => (b.onclick = () => { S.outcome = b.dataset.outcome; renderLayers(); }));
  $("controls").addEventListener("change", () => { S.analysis = cache.get(analysisKey()) || null; renderBoard(); renderLayers(); });
  $("fen-load").onclick = async () => {
    const fen = $("fen-input").value.trim();
    if (!fen) return;
    try { await api("/api/position", { fen, moves: [] }); } catch (err) { setStatus(err.message, "error"); return; }
    S.startFen = fen; S.moves = []; S.ply = 0; S.fullSan = [];
    refresh();
  };
  $("pgn-load").onclick = async () => {
    try {
      const g = await api("/api/import", { pgn: $("pgn-input").value });
      S.startFen = g.fen; S.moves = g.moves; S.fullSan = null;
      if (g.white_elo) $("white-elo").value = g.white_elo;
      if (g.black_elo) $("black-elo").value = g.black_elo;
      // build the full SAN line once, then show the start
      S.ply = S.moves.length;
      await refresh();
      go(0);
    } catch (err) { setStatus(err.message, "error"); }
  };
  document.addEventListener("keydown", (e) => {
    if (/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return;
    if (e.key === "ArrowLeft") go(S.ply - 1);
    else if (e.key === "ArrowRight") go(S.ply + 1);
    else if (e.key === "Home") go(0);
    else if (e.key === "End") go(S.moves.length);
    else if (e.key === "f") { S.flipped = !S.flipped; renderBoard(); }
    else if (e.key === "a") analyse();
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { renderBoard(); renderLayers(); });
  bindHover();
  // Optional link parameters: ?fen=...&moves=e2e4,e7e5&white=1600&black=1500&flip=1&analyze=1&theme=light&hover=d8a5
  const q = new URLSearchParams(location.search);
  if (q.get("theme")) document.documentElement.dataset.theme = q.get("theme");
  if (q.get("fen")) S.startFen = q.get("fen");
  if (q.get("moves")) { S.moves = q.get("moves").split(/[ ,]+/).filter(Boolean); S.ply = S.moves.length; }
  if (q.get("white")) $("white-elo").value = q.get("white");
  if (q.get("black")) $("black-elo").value = q.get("black");
  if (q.get("flip") === "1") S.flipped = true;
  // hover=<cand uci>[,<reply uci>] previews a candidate after analysis (handy for screenshots and links)
  refresh().then(async () => {
    if (q.get("analyze") === "1") await analyse();
    if (q.get("hover") && S.analysis) {
      const [cand, reply] = q.get("hover").split(",");
      setHover(reply ? { cand, reply } : { cand });
    }
  });
}
init();
