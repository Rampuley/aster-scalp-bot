const $ = (id) => document.getElementById(id);
let activeSym = "ASTERUSDT";
let lastSnap = null;

function setPill(el, text) {
  el.textContent = text;
  el.className = "pill " + (text === "LONG" ? "long" : text === "SHORT" ? "short" : "neutral");
}

function renderSetups(setups) {
  const container = $("setup-list");
  container.replaceChildren();
  if (!setups || setups.length === 0) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.textContent = "Data candle 1H belum mencukupi.";
    container.appendChild(empty);
    return;
  }
  for (const s of setups) {
    const row = document.createElement("div");
    row.className = "setup-row" + (s.ready ? " ready" : "");
    const left = document.createElement("span");
    left.className = "setup-name";
    left.textContent = s.name.replace("_", " ");
    const right = document.createElement("span");
    right.className = "setup-status";
    right.textContent = s.status;
    row.append(left, right);
    container.appendChild(row);
  }
}

function renderPosition(pos) {
  const badge = $("pos-side");
  const body = $("pos-body");
  if (!pos) {
    setPill(badge, "TIDAK ADA POSISI");
    body.className = "pos-empty";
    body.textContent = "Menunggu sinyal 1H ASTERUSDT...";
    return;
  }
  setPill(badge, pos.side);
  body.className = "pos-grid";
  body.replaceChildren();

  const items = [
    ["Setup & Skor", `${pos.setup} (${pos.score})`],
    ["Ukuran / Leverage", `${pos.rem_qty} ASTER (${pos.leverage}x)`],
    ["Entry / Mark", `${Number(pos.entry_price).toFixed(4)} / ${Number(pos.mark_price).toFixed(4)}`],
    ["ROE / PnL", `${Number(pos.roe_pct).toFixed(2)}% ($${Number(pos.unrealized_pnl).toFixed(2)})`],
    ["Stop Loss", `${Number(pos.stop_price).toFixed(4)} ${pos.tp1_hit ? "(BE/Trail)" : ""}`],
    ["TP1 / TP2", `${Number(pos.tp1_price).toFixed(4)} / ${Number(pos.tp2_price).toFixed(4)}`],
  ];
  for (const [k, v] of items) {
    const box = document.createElement("div");
    box.className = "pos-item";
    const lbl = document.createElement("span");
    lbl.textContent = k;
    const val = document.createElement("strong");
    val.textContent = v;
    box.append(lbl, val);
    body.appendChild(box);
  }
}

function renderTradesTable(targetId, rows) {
  const host = $(targetId);
  host.replaceChildren();
  if (!rows || rows.length === 0) {
    const p = document.createElement("div");
    p.className = "muted";
    p.textContent = "Belum ada riwayat transaksi.";
    host.appendChild(p);
    return;
  }
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const hdr = document.createElement("tr");
  for (const h of ["Waktu Tutup", "Aset", "Arah", "Setup", "Qty", "Lev", "Net PnL", "R", "Ekuitas"]) {
    const th = document.createElement("th");
    th.textContent = h;
    hdr.appendChild(th);
  }
  thead.appendChild(hdr);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const r of rows) {
    const tr = document.createElement("tr");
    const pnl = Number(r.net_pnl || 0);
    const rMult = Number(r.r_multiple || 0);
    const cells = [
      String(r.exit_time || "").slice(0, 19).replace("T", " "),
      r.symbol || "ASTERUSDT",
      r.side || "-",
      (r.setup || "-") + (r.tf ? ` (${r.tf})` : ""),
      r.qty || "-",
      (r.leverage || "-") + "x",
      (pnl >= 0 ? "+" : "") + "$" + pnl.toFixed(2),
      (rMult >= 0 ? "+" : "") + rMult.toFixed(2) + "R",
      "$" + Number(r.equity_after || 0).toFixed(2),
    ];
    cells.forEach((c, idx) => {
      const td = document.createElement("td");
      td.textContent = c;
      if (idx === 6 || idx === 7) td.className = pnl >= 0 ? "pos-num" : "neg-num";
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  host.appendChild(table);
}

function renderChart(points) {
  const canvas = $("equity-canvas");
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 800;
  const height = 220;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  if (!points || points.length < 2) {
    ctx.fillStyle = "#9ca3af";
    ctx.font = "13px sans-serif";
    ctx.fillText("Jalankan backtest atau live Testnet untuk menampilkan kurva ekuitas.", 16, 110);
    return;
  }

  const vals = points.map((p) => Number(p.equity));
  const minV = Math.min(...vals) * 0.98;
  const maxV = Math.max(...vals) * 1.02;
  const span = Math.max(maxV - minV, 1e-6);
  const pad = { top: 18, right: 20, bottom: 26, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  ctx.strokeStyle = "#1f2937";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = pad.top + (plotH * i) / 3;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    const labelVal = maxV - (span * i) / 3;
    ctx.fillStyle = "#9ca3af";
    ctx.font = "11px monospace";
    ctx.fillText("$" + labelVal.toFixed(0), 6, y + 4);
  }

  ctx.beginPath();
  points.forEach((p, idx) => {
    const x = pad.left + (idx / (points.length - 1)) * plotW;
    const y = pad.top + ((maxV - p.equity) / span) * plotH;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function updateUI(snap) {
  lastSnap = snap;
  const radars = snap.radars || {};
  const curRadar = radars[activeSym] || snap.radar || {};
  const curPx = Number(curRadar.price || snap.market.price || 0);
  $("live-price").textContent = curPx >= 10 ? curPx.toFixed(2) : curPx.toFixed(4);
  const badge = $("bot-badge");
  badge.textContent = snap.bot_status;
  badge.className = "badge " + (snap.bot_status === "LIVE" ? "live" : "standby");

  const htf = curRadar.htf || {};
  setPill($("bias-main"), htf.bias || "NEUTRAL");
  setPill($("bias-1h"), htf.bias_1h || "NEUTRAL");
  setPill($("bias-4h"), htf.bias_4h || "NEUTRAL");
  $("adx-1h").textContent = Number(htf.adx_1h || 0).toFixed(1);

  const acc = snap.account;
  $("goal-text").textContent = `${acc.multiplier.toFixed(2)}x ($${acc.equity.toFixed(2)} | 2x: $${acc.target_2x_usdt.toFixed(0)} | 4x: $${acc.target_4x_usdt.toFixed(0)})`;
  $("goal-bar").style.width = `${acc.progress_4x_pct}%`;

  $("kpi-equity").textContent = `$${acc.equity.toFixed(2)}`;
  $("kpi-peak").textContent = `Peak: $${acc.peak_equity.toFixed(2)} | DD: ${acc.drawdown_pct.toFixed(1)}%`;

  const perf = snap.performance || {};
  const wr = Number(perf.win_rate_pct || 0);
  const wrEl = $("kpi-winrate");
  wrEl.textContent = `${wr.toFixed(2)}%`;
  wrEl.className = "card-value " + (perf.total_trades ? (wr >= 50 ? "pos-num" : "neg-num") : "");
  const srcLabel = perf.source === "LIVE" ? "Live" : perf.source === "BACKTEST" ? "Backtest" : "-";
  $("kpi-winrate-sub").textContent = `${perf.wins || 0}W / ${perf.losses || 0}L (${perf.total_trades || 0} trade) | PF ${Number(perf.profit_factor || 0).toFixed(2)} | ${srcLabel}`;

  const gp = Number(perf.growth_pct || 0);
  const gu = Number(perf.growth_usdt || 0);
  const gm = Number(perf.multiplier || 1);
  const grEl = $("kpi-growth");
  grEl.textContent = `${gp >= 0 ? "+" : ""}${gp.toFixed(2)}% (${gm.toFixed(2)}x)`;
  grEl.className = "card-value " + (gp >= 0 ? "pos-num" : "neg-num");
  $("kpi-growth-sub").textContent = `$${Number(perf.initial_asset || 0).toFixed(2)} → $${Number(perf.current_asset || 0).toFixed(2)} (${gu >= 0 ? "+" : "-"}$${Math.abs(gu).toFixed(2)}) | ${srcLabel}`;

  $("kpi-risk").textContent = `${acc.effective_risk_pct.toFixed(1)}%`;
  $("kpi-lev").textContent = `Margin/Entry: $${acc.min_entry_margin.toFixed(2)}–$${acc.max_entry_margin.toFixed(2)} | Maks ${acc.max_leverage}x Isolated`;

  const guard = snap.guard || {};
  $("kpi-guard").textContent = `${Number(guard.daily_r || 0).toFixed(2)}R`;
  $("kpi-guard-sub").textContent = `${guard.reason || "OK"} | Kalah beruntun: ${guard.consecutive_losses || 0}`;

  const bt = snap.backtest_summary;
  if (bt) {
    $("kpi-bt").textContent = `${bt.multiplier.toFixed(2)}x (${bt.total_return_pct >= 0 ? "+" : ""}${bt.total_return_pct}%)`;
    $("kpi-bt-sub").textContent = `${bt.total_trades} trade | WR ${bt.win_rate_pct}% | PF ${bt.profit_factor} | DD ${bt.max_drawdown_pct}%`;
  }

  const ind = curRadar.indicators || {};
  $("radar-sym").textContent = activeSym;
  $("radar-updated").textContent = String(curRadar.updated_at || "").slice(11, 19) + " UTC";
  $("ind-rsi7").textContent = ind.rsi7_15m ? Number(ind.rsi7_15m).toFixed(1) : "-";
  $("ind-rvol15").textContent = ind.rvol_15m ? Number(ind.rvol_15m).toFixed(2) + "x" : "-";
  $("ind-rsi").textContent = ind.rsi14 ? Number(ind.rsi14).toFixed(1) : "-";
  $("ind-adx").textContent = ind.adx14 ? Number(ind.adx14).toFixed(1) : "-";
  $("ind-ema21").textContent = ind.bb_mid ? Number(ind.bb_mid).toFixed(curPx >= 10 ? 2 : 4) : "-";
  $("ind-atr").textContent = ind.atr14 ? Number(ind.atr14).toFixed(curPx >= 10 ? 2 : 5) : "-";

  renderSetups(curRadar.setups);
  const posMap = snap.positions || {};
  renderPosition(posMap[activeSym] || snap.position);

  $("chart-source").textContent = snap.live_trades.length ? "Sumber: Live Testnet" : "Sumber: Simulasi Backtest";
  renderChart(snap.equity_points);
  renderTradesTable("tab-live", snap.live_trades);
  renderTradesTable("tab-backtest", snap.backtest_trades);

  const logHost = $("tab-logs");
  logHost.replaceChildren();
  const box = document.createElement("div");
  box.className = "log-box";
  box.textContent = (snap.logs && snap.logs.length) ? snap.logs.join("\n") : "Belum ada log live.py.";
  logHost.appendChild(box);
}

document.querySelectorAll(".sym-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".sym-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeSym = btn.dataset.sym;
    if (lastSnap) updateUI(lastSnap);
  });
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    $("tab-" + btn.dataset.tab).classList.add("active");
  });
});

fetch("/api/state").then((r) => r.json()).then(updateUI).catch(() => {});
const es = new EventSource("/api/stream");
es.onmessage = (ev) => {
  try { updateUI(JSON.parse(ev.data)); } catch (_) {}
};
