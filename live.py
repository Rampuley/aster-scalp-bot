"""Bot eksekusi live Binance USDT-M Futures Testnet — Hybrid 15m Fast Scalp + 1h Sniper.

Mendukung multi-aset (ASTERUSDT & XAUUSDT dengan leverage minimal 15x pada XAUUSDT).

Contoh:
    python live.py --dry-run --once
    python live.py --verify-order XAUUSDT
    python live.py
"""
import argparse
import csv
import json
import logging
import math
import os
import time
from datetime import datetime, timezone

import notify
from binance_client import BinanceError, BinanceFutures
from data import klines_from_binance_rest
from risk import (
    RiskGuard,
    calc_compounding_size,
    calc_roe_pct,
    round_to_tick,
)
from strategy import (
    compute_htf_bias,
    evaluate_15m_bar,
    evaluate_entry_bar,
    inspect_entry_setups,
    prepare_15m_features,
    prepare_entry_features,
)

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
STATE_FILE = os.path.join(HERE, "state_live.json")
LOG_DIR = os.path.join(HERE, "logs")
FALLBACK_ENV = os.path.abspath(os.path.join(HERE, "..", "trading-bot-v2", ".env"))

log = logging.getLogger("live")


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_env():
    """Muat .env lokal, atau fallback ke ../trading-bot-v2/.env bila lokal belum ada."""
    local_env = os.path.join(HERE, ".env")
    target = local_env if os.path.exists(local_env) else FALLBACK_ENV
    if not os.path.exists(target):
        return None
    with open(target, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())
    return target


def setup_logging():
    os.makedirs(LOG_DIR, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    root = logging.getLogger()
    if root.handlers:
        return
    root.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join(LOG_DIR, "live.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(ch)


def load_state(initial_equity=10.0):
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, encoding="utf-8") as f:
            st = json.load(f)
            st.setdefault("positions", {})
            st.setdefault("radars", {})
            st.setdefault("last_15m_ms", {})
            st.setdefault("last_1h_ms", {})
            st.setdefault("guard", {})
            st.setdefault("equity", initial_equity)
            st.setdefault("peak_equity", initial_equity)
            # Migrasi state lama 1 simbol jika ada
            if st.get("position") and not st["positions"]:
                st["positions"]["ASTERUSDT"] = st["position"]
            return st
    return {
        "position": None,
        "positions": {},
        "guard": {},
        "last_15m_ms": {},
        "last_1h_ms": {},
        "equity": initial_equity,
        "peak_equity": initial_equity,
        "radar": {},
        "radars": {},
    }


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def journal_trade(row):
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, "trades_live.csv")
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def fmt_price(price, tick):
    decimals = max(0, -int(math.floor(math.log10(tick))))
    rounded = round_to_tick(price, tick)
    return f"{rounded:.{decimals}f}"


def fmt_qty(qty, step):
    if step >= 1:
        return int(round(qty))
    decimals = max(0, -int(math.floor(math.log10(step))))
    return f"{round(qty, decimals):.{decimals}f}"


def _drop_forming_candle(df):
    if len(df) <= 2:
        return df
    return df.iloc[:-1]


class HybridLiveBot:
    def __init__(self, cfg, client, dry_run=False):
        self.cfg = cfg
        self.client = client
        self.dry_run = dry_run
        self.state = load_state(cfg["backtest"]["initial_equity"])
        self.guard = RiskGuard.from_dict(self.state.get("guard"), cfg["risk"])

    def has_auth(self):
        return bool(self.client.api_key and self.client.api_secret)

    def _symbols_cfg(self):
        return self.cfg.get("symbols") or {self.cfg["symbol"]: self.cfg["spec"]}

    def fetch_symbol_frames(self, symbol):
        live_cfg = self.cfg["live"]
        raw_15m = self.client.klines(symbol, "15m", limit=int(live_cfg.get("kline_15m_limit", 240)))
        raw_1h = self.client.klines(symbol, "1h", limit=int(live_cfg.get("kline_1h_limit", 260)))
        raw_4h = self.client.klines(symbol, "4h", limit=int(live_cfg.get("kline_4h_limit", 100)))

        df_15m_all = klines_from_binance_rest(raw_15m)
        df_15m = _drop_forming_candle(df_15m_all)
        df_1h = _drop_forming_candle(klines_from_binance_rest(raw_1h))
        df_4h = _drop_forming_candle(klines_from_binance_rest(raw_4h))
        live_price = float(df_15m_all["close"].iloc[-1]) if not df_15m_all.empty else 0.0
        return df_15m, df_1h, df_4h, live_price

    def _replace_tp_order(self, symbol, spec, close_side, tp_price):
        tick = float(spec["tick_size"])
        for o in self.client.open_conditional_orders(symbol):
            if o.get("orderType") == "TAKE_PROFIT_MARKET" or o.get("type") == "TAKE_PROFIT_MARKET":
                algo_id = o.get("algoId")
                if algo_id is not None:
                    self.client.cancel_conditional(symbol, algo_id)
        self.client.conditional_order(
            symbol, close_side, "TAKE_PROFIT_MARKET", fmt_price(tp_price, tick), close_position=True
        )

    def _reconcile_symbol(self, symbol, spec, df_1h_feat, now_utc):
        if not self.has_auth() or self.dry_run:
            return

        positions = self.state["positions"]
        saved = positions.get(symbol)
        live_pos = self.client.position_info(symbol)

        # Posisi sudah tertutup di server Binance
        if saved is not None and live_pos is None:
            self.client.cancel_all_conditional(symbol)
            start_ms = int(saved.get("entry_ms", int(time.time() * 1000) - 86_400_000))
            trades = self.client.user_trades(symbol, start_ms)
            realized = sum(float(t.get("realizedPnl", 0)) for t in trades)
            commission = sum(float(t.get("commission", 0)) for t in trades if t.get("commissionAsset") == "USDT")
            net_pnl = realized - commission
            risk_usdt = max(float(saved.get("risk_usdt", 1.0)), 1e-6)
            r_mult = net_pnl / risk_usdt

            equity = self.client.usdt_balance()
            self.state["equity"] = round(equity, 4)
            self.state["peak_equity"] = round(max(float(self.state.get("peak_equity", equity)), equity), 4)
            self.guard.record_trade(r_mult, now_utc, was_stop_loss=(net_pnl < 0))

            row = {
                "symbol": symbol,
                "tf": saved.get("tf", "1h"),
                "entry_time": saved.get("entry_time"),
                "exit_time": now_utc.isoformat(),
                "side": saved.get("side"),
                "setup": saved.get("setup"),
                "qty": saved.get("init_qty"),
                "leverage": saved.get("leverage"),
                "entry_price": saved.get("entry_price"),
                "net_pnl": round(net_pnl, 4),
                "r_multiple": round(r_mult, 3),
                "equity_after": round(equity, 4),
            }
            journal_trade(row)
            log.info("CLOSE %s %s (%s) | Net: $%.2f (%.2fR) | Ekuitas: $%.2f",
                     symbol, saved.get("side"), saved.get("setup"), net_pnl, r_mult, equity)
            notify.send(f"[{symbol}] CLOSE {saved.get('side')} ({saved.get('setup')}) | PnL ${net_pnl:+.2f} ({r_mult:+.2f}R) | Eq ${equity:.2f}")
            del positions[symbol]
            return

        # Posisi masih terbuka di server
        if saved is not None and live_pos is not None:
            tick = float(spec["tick_size"])
            step = float(spec["qty_step"])
            exit_cfg = self.cfg["exits"]
            side = saved["side"]
            close_side = "SELL" if side == "LONG" else "BUY"

            # Update target BB Mid dinamis khusus setup 1h
            if saved.get("use_bb_mid_tp") and not df_1h_feat.empty:
                latest_1h_ms = int(df_1h_feat.index[-1].timestamp() * 1000)
                if latest_1h_ms > int(saved.get("last_tp_bar_ms", 0)):
                    bb_mid = float(df_1h_feat.iloc[-1]["bb_mid"])
                    mark_px = float(live_pos["mark_price"])
                    if (side == "LONG" and mark_px >= bb_mid) or (side == "SHORT" and mark_px <= bb_mid):
                        log.info("%s Mark %.4f melewati BB Mid %.4f -> tutup profit", symbol, mark_px, bb_mid)
                        self.client.cancel_all_conditional(symbol)
                        self.client.market_order(symbol, close_side, fmt_qty(live_pos["qty"], step), reduce_only=True)
                        return
                    new_tp = round_to_tick(bb_mid, tick)
                    if abs(new_tp - float(saved["tp2_price"])) >= 2 * tick:
                        self._replace_tp_order(symbol, spec, close_side, new_tp)
                        saved["tp2_price"] = new_tp
                        log.info("%s Target BB Mid diperbarui ke %s", symbol, fmt_price(new_tp, tick))
                    saved["last_tp_bar_ms"] = latest_1h_ms

            # Time-stop sesuai timeframe entry (15m = 8 jam, 1h = 48 jam)
            if saved.get("tf") == "15m":
                max_hold_min = int(exit_cfg.get("max_hold_bars_15m", 32)) * 15
            else:
                max_hold_min = int(exit_cfg.get("max_hold_bars", 48)) * 60
            held_min = (int(time.time() * 1000) - int(saved["entry_ms"])) / 60_000.0
            if held_min >= max_hold_min:
                log.info("%s Time-stop tercapai (%.0f menit) -> tutup posisi", symbol, held_min)
                self.client.cancel_all_conditional(symbol)
                self.client.market_order(symbol, close_side, fmt_qty(live_pos["qty"], step), reduce_only=True)
                return

            saved["mark_price"] = live_pos["mark_price"]
            saved["unrealized_pnl"] = live_pos["unrealized_pnl"]
            saved["roe_pct"] = round(
                calc_roe_pct(live_pos["entry_price"], live_pos["mark_price"], live_pos["qty"], side, saved["leverage"]),
                2,
            )

    def _open_position(self, symbol, spec, sig, sizing):
        tick = float(spec["tick_size"])
        step = float(spec["qty_step"])
        exit_cfg = self.cfg["exits"]

        side = sig["side"]
        open_side = "BUY" if side == "LONG" else "SELL"
        close_side = "SELL" if side == "LONG" else "BUY"
        qty_str = fmt_qty(sizing["qty"], step)

        self.client.set_isolated(symbol)
        self.client.set_leverage(symbol, sizing["leverage"])
        self.client.cancel_all_conditional(symbol)

        order_res = self.client.market_order(symbol, open_side, qty_str)
        fill_price = float(order_res.get("avgPrice") or 0.0) or sig["entry_ref"]
        stop_dist = abs(sig["entry_ref"] - sig["stop_price"])
        stop_px = round_to_tick(fill_price - stop_dist if side == "LONG" else fill_price + stop_dist, tick)

        tp2_r = float(sig.get("tp2_r", exit_cfg.get("take_profit_r", 2.2)))
        use_bb_mid = bool(sig.get("use_bb_mid_tp"))
        if use_bb_mid:
            bb_mid_px = round_to_tick(float(sig["bb_mid"]), tick)
            if (side == "LONG" and bb_mid_px > fill_price * 1.003) or (side == "SHORT" and bb_mid_px < fill_price * 0.997):
                tp2_px = bb_mid_px
            else:
                tp2_px = round_to_tick(fill_price + 0.8 * stop_dist if side == "LONG" else fill_price - 0.8 * stop_dist, tick)
        else:
            tp2_px = round_to_tick(fill_price + tp2_r * stop_dist if side == "LONG" else fill_price - tp2_r * stop_dist, tick)

        try:
            self.client.conditional_order(
                symbol, close_side, "STOP_MARKET", fmt_price(stop_px, tick), close_position=True
            )
        except Exception as e:
            log.error("%s GAGAL pasang STOP_MARKET (%s) -> tutup darurat!", symbol, e)
            self.client.market_order(symbol, close_side, qty_str, reduce_only=True)
            raise

        self.client.conditional_order(
            symbol, close_side, "TAKE_PROFIT_MARKET", fmt_price(tp2_px, tick), close_position=True
        )

        now_ms = int(time.time() * 1000)
        self.state["positions"][symbol] = {
            "symbol": symbol,
            "tf": sig.get("tf", "1h"),
            "side": side,
            "setup": sig["setup"],
            "score": sig["score"],
            "init_qty": sizing["qty"],
            "rem_qty": sizing["qty"],
            "leverage": sizing["leverage"],
            "margin_used": sizing["margin_used"],
            "risk_usdt": sizing["risk_usdt"],
            "risk_pct": sizing["risk_pct"],
            "entry_price": round(fill_price, 5),
            "mark_price": round(fill_price, 5),
            "stop_price": stop_px,
            "tp1_price": tp2_px,
            "tp2_price": tp2_px,
            "use_bb_mid_tp": use_bb_mid,
            "last_tp_bar_ms": int(self.state["last_1h_ms"].get(symbol, 0)),
            "roe_pct": 0.0,
            "unrealized_pnl": 0.0,
            "entry_ms": now_ms,
            "entry_time": datetime.now(timezone.utc).isoformat(),
        }
        log.info("ENTRY %s [%s] %s %s qty=%s lev=%dx @ %s | SL %s | TP %s",
                 symbol, sig.get("tf"), side, sig["setup"], qty_str, sizing["leverage"],
                 fmt_price(fill_price, tick), fmt_price(stop_px, tick), fmt_price(tp2_px, tick))
        notify.send(
            f"[{symbol}] ENTRY {side} ({sig['setup']} {sig.get('tf')}) qty={qty_str} {sizing['leverage']}x @ {fmt_price(fill_price, tick)}\n"
            f"SL={fmt_price(stop_px, tick)} | TP={fmt_price(tp2_px, tick)}"
        )

    def run_cycle(self):
        self.cfg = load_config()
        now_utc = datetime.now(timezone.utc)
        symbols_cfg = self._symbols_cfg()
        max_open = int(self.cfg["risk"].get("max_open_positions", 2))

        if self.has_auth() and not self.dry_run:
            equity = self.client.usdt_balance()
            if not self.state.get("start_equity"):
                self.state["start_equity"] = round(equity, 4)
            self.state["equity"] = round(equity, 4)
            self.state["peak_equity"] = round(max(float(self.state.get("peak_equity", equity)), equity), 4)
        else:
            equity = float(self.state.get("equity", self.cfg["backtest"]["initial_equity"]))

        any_new_bar = False
        log_parts = []
        for symbol, spec in symbols_cfg.items():
            df_15m, df_1h, df_4h, live_price = self.fetch_symbol_frames(symbol)
            htf = compute_htf_bias(df_1h, df_4h)
            df_1h_feat = prepare_entry_features(df_1h, self.cfg["strategy"])
            df_15m_feat = prepare_15m_features(df_15m, self.cfg["strategy"])
            radar = inspect_entry_setups(
                df_1h_feat, htf, self.cfg["strategy"], self.cfg["exits"],
                df_15m_feat=df_15m_feat, sym_spec=spec,
            )

            self._reconcile_symbol(symbol, spec, df_1h_feat, now_utc)

            bar_15m_ms = int(df_15m.index[-1].timestamp() * 1000) if not df_15m.empty else 0
            bar_1h_ms = int(df_1h.index[-1].timestamp() * 1000) if not df_1h.empty else 0
            new_15m = bar_15m_ms > int(self.state["last_15m_ms"].get(symbol, 0))
            new_1h = bar_1h_ms > int(self.state["last_1h_ms"].get(symbol, 0))
            if new_15m:
                self.state["last_15m_ms"][symbol] = bar_15m_ms
                any_new_bar = True
            if new_1h:
                self.state["last_1h_ms"][symbol] = bar_1h_ms

            allowed, guard_reason = self.guard.can_trade(now_utc)
            sig = None
            if symbol not in self.state["positions"] and len(self.state["positions"]) < max_open:
                if new_1h:
                    sig = evaluate_entry_bar(df_1h_feat, len(df_1h_feat) - 1, htf, self.cfg["strategy"], self.cfg["exits"], sym_spec=spec)
                if sig is None and new_15m:
                    sig = evaluate_15m_bar(df_15m_feat, len(df_15m_feat) - 1, htf, self.cfg["strategy"], self.cfg["exits"], sym_spec=spec)

                if sig is not None:
                    used_margin = sum(float(p.get("margin_used", 0)) for p in self.state["positions"].values())
                    avail_eq = max(0.0, equity - used_margin * 0.5)
                    sizing = calc_compounding_size(
                        avail_eq, float(self.state.get("peak_equity", equity)),
                        sig["entry_ref"], sig["stop_price"], spec, self.cfg["risk"]
                    )
                    if sizing is not None and (used_margin + sizing["margin_used"]) <= equity * 0.90:
                        if allowed and not self.dry_run and self.has_auth():
                            self._open_position(symbol, spec, sig, sizing)

            self.state["radars"][symbol] = {
                "symbol": symbol,
                "updated_at": now_utc.isoformat(),
                "price": round(live_price, 5),
                "min_leverage": spec.get("min_leverage", 1),
                "max_leverage": spec.get("max_leverage", 15),
                "htf": htf,
                "indicators": radar["indicators"],
                "setups": radar["setups"],
                "active_signal": sig or radar["active_signal"],
            }
            px_fmt = f"{live_price:.4f}" if live_price < 10 else f"{live_price:.2f}"
            log_parts.append(
                f"{symbol}={px_fmt}(4h:{htf['bias_4h']} RSI7:{radar['indicators'].get('rsi7_15m', 0):.0f} Sig:{sig['setup'] if sig else 'NONE'})"
            )

        if any_new_bar:
            self.guard.tick_bar(now_utc)

        allowed, guard_reason = self.guard.can_trade(now_utc)
        self.state["guard"] = self.guard.to_dict()
        self.state["guard"]["allowed"] = allowed
        self.state["guard"]["reason"] = guard_reason
        self.state["radar"] = self.state["radars"].get("ASTERUSDT") or next(iter(self.state["radars"].values()), {})
        self.state["position"] = next(iter(self.state["positions"].values()), None)

        if not self.dry_run:
            save_state(self.state)

        log.info(" | ".join(log_parts) + f" | Guard={guard_reason}")
        return self.state


def verify_order_flow(cfg, client, symbol="ASTERUSDT"):
    """Uji end-to-end di Testnet: buka posisi kecil -> cek SL/TP -> tutup bersih."""
    symbols_cfg = cfg.get("symbols") or {cfg["symbol"]: cfg["spec"]}
    spec = symbols_cfg[symbol]
    tick = float(spec["tick_size"])
    step = float(spec["qty_step"])
    min_lev = int(spec.get("min_leverage", 5))
    price = client.mark_price(symbol)
    raw_qty = max(float(spec["min_qty"]), math.ceil((6.0 / price) / step) * step)
    qty_str = fmt_qty(raw_qty, step)
    sl_px = fmt_price(price * 0.985, tick)
    tp_px = fmt_price(price * 1.015, tick)

    log.info("VERIFY %s: mark=%.4f | qty=%s | lev=%dx | SL=%s | TP=%s", symbol, price, qty_str, max(5, min_lev), sl_px, tp_px)
    client.set_isolated(symbol)
    client.set_leverage(symbol, max(5, min_lev))
    client.cancel_all_conditional(symbol)

    client.market_order(symbol, "BUY", qty_str)
    client.conditional_order(symbol, "SELL", "STOP_MARKET", sl_px, close_position=True)
    client.conditional_order(symbol, "SELL", "TAKE_PROFIT_MARKET", tp_px, close_position=True)

    orders = client.open_conditional_orders(symbol)
    log.info("VERIFY %s: %d conditional orders aktif di server Testnet", symbol, len(orders))

    client.cancel_all_conditional(symbol)
    amt = client.position_amount(symbol)
    if abs(amt) > 0:
        client.market_order(symbol, "SELL" if amt > 0 else "BUY", fmt_qty(abs(amt), step), reduce_only=True)
    log.info("VERIFY SELESAI %s: posisi bersih (amt=%.4f)", symbol, client.position_amount(symbol))


def main():
    setup_logging()
    env_used = load_env()
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Live Testnet bot Hybrid 15m+1h (ASTERUSDT & XAUUSDT)")
    parser.add_argument("--dry-run", action="store_true", help="Evaluasi sinyal tanpa mengirim order")
    parser.add_argument("--once", action="store_true", help="Jalankan satu siklus lalu berhenti")
    parser.add_argument("--verify-order", nargs="?", const="ASTERUSDT", default=None, help="Uji order nyata kecil di Testnet (ASTERUSDT atau XAUUSDT)")
    args = parser.parse_args()

    api_key = os.environ.get("BINANCE_TESTNET_API_KEY") or os.environ.get("BINANCE_API_KEY", "")
    api_secret = os.environ.get("BINANCE_TESTNET_API_SECRET") or os.environ.get("BINANCE_API_SECRET", "")
    client = BinanceFutures(cfg["live"]["base_url"], api_key, api_secret)
    client.sync_time()
    log.info("Terhubung ke %s (env: %s | auth: %s)",
             cfg["live"]["base_url"], env_used or "tidak ada", "OK" if api_key else "publik saja")

    if args.verify_order:
        if not api_key or not api_secret:
            raise SystemExit("API key Testnet wajib diisi di .env untuk --verify-order.")
        verify_order_flow(cfg, client, symbol=args.verify_order.upper())
        return

    bot = HybridLiveBot(cfg, client, dry_run=args.dry_run)
    if args.once:
        bot.run_cycle()
        return

    interval = int(cfg["live"].get("check_every_sec", 15))
    while True:
        try:
            bot.run_cycle()
        except BinanceError as e:
            log.error("BinanceError: %s", e)
        except Exception as e:
            log.exception("Kesalahan siklus live: %s", e)
        time.sleep(interval)


if __name__ == "__main__":
    main()
