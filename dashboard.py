"""Server dashboard pemantauan real-time (SSE) untuk ASTERUSDT Scalping Bot."""
import csv
import json
import mimetypes
import os
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from binance_client import BinanceFutures
from data import klines_from_binance_rest
from risk import effective_risk_pct
from strategy import (
    compute_htf_bias,
    inspect_entry_setups,
    prepare_15m_features,
    prepare_entry_features,
)

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
STATE_FILE = os.path.join(HERE, "state_live.json")
RESULTS_DIR = os.path.join(HERE, "results")
LOG_DIR = os.path.join(HERE, "logs")
WEB_DIR = os.path.join(HERE, "web")

_MARKET_CACHE = {"ts": 0.0, "data": None}


def _load_json(path, default=None):
    if not os.path.exists(path):
        return default
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _read_csv_all(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _read_csv_tail(path, limit=50):
    rows = _read_csv_all(path)
    return rows[-limit:][::-1]


def _read_log_tail(path, lines=40):
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            all_lines = f.read().splitlines()
        return all_lines[-lines:]
    except OSError:
        return []


def _fetch_public_radars(cfg):
    """Ambil data publik ASTERUSDT & XAUUSDT Testnet (di-cache 5 detik)."""
    now = time.time()
    if _MARKET_CACHE["data"] is not None and (now - _MARKET_CACHE["ts"]) < 5.0:
        return _MARKET_CACHE["data"]

    client = BinanceFutures(cfg["live"]["base_url"])
    symbols_cfg = cfg.get("symbols") or {cfg["symbol"]: cfg["spec"]}
    radars = {}
    for symbol, spec in symbols_cfg.items():
        raw_15m = client.klines(symbol, "15m", limit=200)
        raw_1h = client.klines(symbol, "1h", limit=200)
        raw_4h = client.klines(symbol, "4h", limit=90)

        df_15m_all = klines_from_binance_rest(raw_15m)
        df_15m = df_15m_all.iloc[:-1] if len(df_15m_all) > 2 else df_15m_all
        df_1h = klines_from_binance_rest(raw_1h)
        df_1h = df_1h.iloc[:-1] if len(df_1h) > 2 else df_1h
        df_4h = klines_from_binance_rest(raw_4h)
        df_4h = df_4h.iloc[:-1] if len(df_4h) > 2 else df_4h

        price = float(df_15m_all["close"].iloc[-1]) if not df_15m_all.empty else 0.0
        htf = compute_htf_bias(df_1h, df_4h)
        feat_1h = prepare_entry_features(df_1h, cfg["strategy"])
        feat_15m = prepare_15m_features(df_15m, cfg["strategy"])
        radar_entry = inspect_entry_setups(
            feat_1h, htf, cfg["strategy"], cfg["exits"],
            df_15m_feat=feat_15m, sym_spec=spec,
        )
        radars[symbol] = {
            "symbol": symbol,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "price": round(price, 5),
            "min_leverage": spec.get("min_leverage", 1),
            "max_leverage": spec.get("max_leverage", 15),
            "htf": htf,
            "indicators": radar_entry["indicators"],
            "setups": radar_entry["setups"],
            "active_signal": radar_entry["active_signal"],
        }

    _MARKET_CACHE["ts"] = now
    _MARKET_CACHE["data"] = radars
    return radars


def _state_is_fresh(state, max_age_sec=25):
    if not state or not state.get("radar"):
        return False
    updated = state["radar"].get("updated_at")
    if not updated:
        return False
    try:
        dt = datetime.fromisoformat(updated)
        age = (datetime.now(timezone.utc) - dt).total_seconds()
        return age <= max_age_sec
    except ValueError:
        return False


def build_snapshot():
    """Bangun payload JSON lengkap untuk frontend dashboard & API."""
    cfg = _load_json(CONFIG_PATH, {})
    state = _load_json(STATE_FILE, {}) or {}
    bt_summary = _load_json(os.path.join(RESULTS_DIR, "aster_summary.json"), None)
    all_live_trades = _read_csv_all(os.path.join(LOG_DIR, "trades_live.csv"))
    all_bt_trades = _read_csv_all(os.path.join(RESULTS_DIR, "aster_trades.csv"))
    live_trades = all_live_trades[-40:][::-1]
    bt_trades = all_bt_trades[-40:][::-1]
    logs = _read_log_tail(os.path.join(LOG_DIR, "live.log"), lines=35)

    bot_live = _state_is_fresh(state, max_age_sec=35)
    if bot_live and state.get("radars"):
        radars = state["radars"]
    else:
        try:
            radars = _fetch_public_radars(cfg)
        except Exception as e:
            radars = state.get("radars") or {
                "ASTERUSDT": {
                    "symbol": "ASTERUSDT",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "price": 0.0,
                    "htf": {"bias": "NEUTRAL", "bias_1h": "NEUTRAL", "bias_4h": "NEUTRAL", "adx_1h": 0.0},
                    "indicators": {},
                    "setups": [],
                    "active_signal": None,
                    "error": str(e),
                }
            }
    radar = radars.get("ASTERUSDT") or next(iter(radars.values()))

    initial_eq = float(cfg.get("backtest", {}).get("initial_equity", 10.0))
    equity = float(state.get("equity", initial_eq))
    peak_equity = float(state.get("peak_equity", equity))
    risk_cfg = cfg.get("risk", {})
    eff_risk = effective_risk_pct(equity, peak_equity, risk_cfg)
    dd_pct = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
    min_entry_margin = equity * (float(risk_cfg.get("min_margin_pct", 30.0)) / 100.0)
    max_entry_margin = equity * (float(risk_cfg.get("max_margin_pct", 50.0)) / 100.0)

    # Ringkasan Win Rate & Growth Asset murni dari Live Testnet (tidak dicampur Backtest)
    if all_live_trades:
        pnls = [float(t.get("net_pnl", 0.0)) for t in all_live_trades]
        wins = sum(1 for p in pnls if p > 0)
        losses = len(pnls) - wins
        gw = sum(p for p in pnls if p > 0)
        gl = abs(sum(p for p in pnls if p <= 0))
        pf = round(gw / gl, 2) if gl > 0 else 99.9
        start_asset = float(state.get("start_equity") or max(float(all_live_trades[0].get("equity_after", equity)) - pnls[0], 0.01))
    else:
        wins, losses, pf = 0, 0, 0.0
        start_asset = float(state.get("start_equity") or (equity if equity > 0 else initial_eq))

    cur_asset = equity
    total_perf_trades = wins + losses
    win_rate_pct = round((wins / total_perf_trades) * 100.0, 2) if total_perf_trades > 0 else 0.0
    growth_usdt = round(cur_asset - start_asset, 2)
    growth_pct = round(((cur_asset - start_asset) / start_asset) * 100.0, 2) if start_asset > 0 else 0.0
    growth_mult = round(cur_asset / start_asset, 2) if start_asset > 0 else 1.0

    target_2x = start_asset * 2.0
    target_4x = start_asset * 4.0
    mult = growth_mult

    performance = {
        "source": "LIVE",
        "total_trades": total_perf_trades,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate_pct,
        "profit_factor": pf,
        "initial_asset": round(start_asset, 2),
        "current_asset": round(cur_asset, 2),
        "growth_usdt": growth_usdt,
        "growth_pct": growth_pct,
        "multiplier": growth_mult,
    }

    # Bangun kurva ekuitas: prioritaskan live trades bila tersedia, atau dari backtest
    curve_src = list(reversed(live_trades)) if live_trades else list(reversed(bt_trades))
    equity_points = []
    if curve_src:
        start_val = float(bt_summary["initial_equity"]) if (not live_trades and bt_summary) else initial_eq
        equity_points.append({"label": "Start", "equity": start_val})
        for t in curve_src[-60:]:
            equity_points.append({
                "label": str(t.get("exit_time", ""))[:16],
                "equity": float(t.get("equity_after", start_val)),
            })

    return {
        "server_time": datetime.now(timezone.utc).isoformat(),
        "bot_status": "LIVE" if bot_live else "STANDBY",
        "market": {
            "symbol": cfg.get("symbol", "ASTERUSDT"),
            "price": radar.get("price", 0.0),
        },
        "account": {
            "initial_equity": round(start_asset, 2),
            "equity": round(equity, 2),
            "peak_equity": round(peak_equity, 2),
            "drawdown_pct": round(dd_pct, 2),
            "effective_risk_pct": round(eff_risk, 2),
            "max_leverage": cfg.get("risk", {}).get("max_leverage", 15),
            "multiplier": round(mult, 2),
            "target_2x_usdt": round(target_2x, 2),
            "target_4x_usdt": round(target_4x, 2),
            "progress_2x_pct": round(min(100.0, max(0.0, (equity - start_asset) / max(start_asset, 1e-6) * 100.0)), 1),
            "progress_4x_pct": round(min(100.0, max(0.0, (equity - start_asset) / max(start_asset * 3.0, 1e-6) * 100.0)), 1),
            "min_entry_margin": round(min_entry_margin, 2),
            "max_entry_margin": round(max_entry_margin, 2),
        },
        "guard": state.get("guard") or {
            "daily_r": 0.0,
            "consecutive_losses": 0,
            "cooldown_remaining": 0,
            "allowed": True,
            "reason": "OK",
        },
        "position": state.get("position"),
        "positions": state.get("positions") or ({cfg.get("symbol", "ASTERUSDT"): state["position"]} if state.get("position") else {}),
        "performance": performance,
        "radar": radar,
        "radars": radars,
        "backtest_summary": bt_summary,
        "live_trades": live_trades,
        "backtest_trades": bt_trades,
        "equity_points": equity_points,
        "logs": logs,
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # senyapkan log akses HTTP standar

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file(self, rel_path):
        safe_path = os.path.normpath(os.path.join(WEB_DIR, rel_path.lstrip("/")))
        if not safe_path.startswith(WEB_DIR) or not os.path.isfile(safe_path):
            self.send_error(404)
            return
        mime, _ = mimetypes.guess_type(safe_path)
        with open(safe_path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/state":
            self._send_json(build_snapshot())
            return
        if path == "/api/trades":
            snap = build_snapshot()
            self._send_json({"live": snap["live_trades"], "backtest": snap["backtest_trades"]})
            return
        if path == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    payload = json.dumps(build_snapshot())
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(3)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        target = "index.html" if path == "/" else path
        self._serve_file(target)


def main():
    cfg = _load_json(CONFIG_PATH, {})
    dash_cfg = cfg.get("dashboard", {})
    host = dash_cfg.get("host", "127.0.0.1")
    port = int(dash_cfg.get("port", 8081))
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"ASTERUSDT Scalping Dashboard berjalan di http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard dihentikan.")
        server.server_close()


if __name__ == "__main__":
    main()
