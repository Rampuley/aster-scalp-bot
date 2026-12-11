"""Bot eksekusi live Binance USDT-M Futures Testnet khusus ASTERUSDT.

Alur otomatis tiap 15 detik:
1. Sinkronisasi posisi aktif di server Testnet dengan state_live.json.
   - Jika TP1 partial (50%) sudah terisi, geser STOP_MARKET ke breakeven.
   - Jika TP1 sudah terlewati, kawal sisa posisi dengan Chandelier Trailing Stop.
   - Jika posisi sudah tertutup di server, catat hasil ke logs/trades_live.csv & RiskGuard.
2. Saat tidak ada posisi & candle 5m baru saja tutup:
   - Evaluasi tren 1h/4h dan 3 setup scalping 5m (tanpa look-ahead).
   - Hitung ukuran posisi compounding (2.5% risiko ekuitas, maks 15x Isolated).
   - Eksekusi MARKET + pasang STOP_MARKET & TAKE_PROFIT_MARKET di server Binance.

Contoh:
    python live.py --dry-run --once
    python live.py --verify-order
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
    floor_to_step,
    round_to_tick,
    update_chandelier_stop,
)
from strategy import (
    compute_htf_bias,
    evaluate_entry_bar,
    inspect_entry_setups,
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


def load_state(initial_equity=100.0):
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, encoding="utf-8") as f:
            st = json.load(f)
            st.setdefault("position", None)
            st.setdefault("guard", {})
            st.setdefault("last_bar_ms", 0)
            st.setdefault("equity", initial_equity)
            st.setdefault("peak_equity", initial_equity)
            st.setdefault("radar", {})
            return st
    return {
        "position": None,
        "guard": {},
        "last_bar_ms": 0,
        "equity": initial_equity,
        "peak_equity": initial_equity,
        "radar": {},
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
    return round(qty, decimals)


def _drop_forming_candle(df):
    """Buang candle terakhir yang masih berjalan agar evaluasi bebas look-ahead."""
    if len(df) <= 2:
        return df
    return df.iloc[:-1]


class AsterLiveBot:
    def __init__(self, cfg, client, dry_run=False):
        self.cfg = cfg
        self.client = client
        self.dry_run = dry_run
        self.symbol = cfg["symbol"]
        self.state = load_state(cfg["backtest"]["initial_equity"])
        self.guard = RiskGuard.from_dict(self.state.get("guard"), cfg["risk"])

    def has_auth(self):
        return bool(self.client.api_key and self.client.api_secret)

    def fetch_market_frames(self):
        live_cfg = self.cfg["live"]
        raw_1h = self.client.klines(self.symbol, "1h", limit=int(live_cfg.get("kline_1h_limit", 260)))
        raw_4h = self.client.klines(self.symbol, "4h", limit=int(live_cfg.get("kline_4h_limit", 100)))

        df_1h_all = klines_from_binance_rest(raw_1h)
        df_4h = _drop_forming_candle(klines_from_binance_rest(raw_4h))
        df_1h = _drop_forming_candle(df_1h_all)
        live_price = float(df_1h_all["close"].iloc[-1]) if not df_1h_all.empty else 0.0
        return df_1h, df_4h, live_price

    def _replace_stop_order(self, close_side, stop_price):
        tick = float(self.cfg["spec"]["tick_size"])
        open_orders = self.client.open_conditional_orders(self.symbol)
        for o in open_orders:
            if o.get("orderType") == "STOP_MARKET" or o.get("type") == "STOP_MARKET":
                algo_id = o.get("algoId")
                if algo_id is not None:
                    self.client.cancel_conditional(self.symbol, algo_id)
        self.client.conditional_order(
            self.symbol,
            close_side,
            "STOP_MARKET",
            fmt_price(stop_price, tick),
            close_position=True,
        )

    def _replace_tp_order(self, close_side, tp_price):
        tick = float(self.cfg["spec"]["tick_size"])
        open_orders = self.client.open_conditional_orders(self.symbol)
        for o in open_orders:
            if o.get("orderType") == "TAKE_PROFIT_MARKET" or o.get("type") == "TAKE_PROFIT_MARKET":
                algo_id = o.get("algoId")
                if algo_id is not None:
                    self.client.cancel_conditional(self.symbol, algo_id)
        self.client.conditional_order(
            self.symbol,
            close_side,
            "TAKE_PROFIT_MARKET",
            fmt_price(tp_price, tick),
            close_position=True,
        )

    def _reconcile_position(self, df_feat, now_utc):
        if not self.has_auth() or self.dry_run:
            return

        live_pos = self.client.position_info(self.symbol)
        saved = self.state.get("position")

        # Kasus 1: Posisi sudah tertutup di server
        if saved is not None and live_pos is None:
            self.client.cancel_all_conditional(self.symbol)
            start_ms = int(saved.get("entry_ms", int(time.time() * 1000) - 86_400_000))
            trades = self.client.user_trades(self.symbol, start_ms)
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
            log.info("Posisi %s %s ditutup server | Net: $%.2f (%.2fR) | Ekuitas: $%.2f",
                     saved.get("side"), saved.get("setup"), net_pnl, r_mult, equity)
            notify.send(f"[ASTER] CLOSE {saved.get('side')} ({saved.get('setup')}) | PnL ${net_pnl:+.2f} ({r_mult:+.2f}R) | Equity ${equity:.2f}")
            self.state["position"] = None
            return

        # Kasus 2: Posisi masih terbuka di server
        if saved is not None and live_pos is not None:
            tick = float(self.cfg["spec"]["tick_size"])
            exit_cfg = self.cfg["exits"]
            side = saved["side"]
            close_side = "SELL" if side == "LONG" else "BUY"

            # Deteksi TP1 partial sudah terisi jika qty berkurang
            if not saved.get("tp1_hit") and saved.get("partial_qty", 0) > 0:
                if live_pos["qty"] < saved["init_qty"]:
                    be_buf = float(exit_cfg.get("breakeven_buffer_pct", 0.15)) / 100.0
                    be_px = saved["entry_price"] * (1.0 + be_buf if side == "LONG" else 1.0 - be_buf)
                    new_sl = max(saved["stop_price"], be_px) if side == "LONG" else min(saved["stop_price"], be_px)
                    new_sl = round_to_tick(new_sl, tick)
                    self._replace_stop_order(close_side, new_sl)
                    saved["stop_price"] = new_sl
                    saved["tp1_hit"] = True
                    saved["rem_qty"] = live_pos["qty"]
                    log.info("TP1 tercapai -> SL digeser ke breakeven %.4f", new_sl)
                    notify.send(f"[ASTER] TP1 hit! SL -> breakeven {new_sl:.4f}")

            # Update target BB Mid dinamis saat ada candle 1h baru yang sudah tutup
            if saved.get("use_bb_mid_tp") and not df_feat.empty:
                latest_bar_ms = int(df_feat.index[-1].timestamp() * 1000)
                if latest_bar_ms > int(saved.get("last_tp_bar_ms", 0)):
                    bb_mid = float(df_feat.iloc[-1]["bb_mid"])
                    mark_px = float(live_pos["mark_price"])
                    if (side == "LONG" and mark_px >= bb_mid) or (side == "SHORT" and mark_px <= bb_mid):
                        log.info("Mark %.4f melewati BB Mid %.4f -> tutup posisi profit", mark_px, bb_mid)
                        self.client.cancel_all_conditional(self.symbol)
                        self.client.market_order(self.symbol, close_side, fmt_qty(live_pos["qty"], float(self.cfg["spec"]["qty_step"])), reduce_only=True)
                        return
                    new_tp = round_to_tick(bb_mid, tick)
                    if abs(new_tp - float(saved["tp2_price"])) >= 2 * tick:
                        self._replace_tp_order(close_side, new_tp)
                        saved["tp2_price"] = new_tp
                        log.info("Target BB Mid diperbarui ke %.4f", new_tp)
                    saved["last_tp_bar_ms"] = latest_bar_ms

            # Update Chandelier Trailing Stop jika TP1 sudah hit dan ada candle baru
            if not df_feat.empty:
                last_row = df_feat.iloc[-1]
                saved["highest_high"] = max(float(saved.get("highest_high", last_row["high"])), float(last_row["high"]))
                saved["lowest_low"] = min(float(saved.get("lowest_low", last_row["low"])), float(last_row["low"]))
                if saved.get("tp1_hit") and float(last_row["atr14"]) > 0:
                    cand = update_chandelier_stop(
                        side,
                        saved["stop_price"],
                        saved["highest_high"],
                        saved["lowest_low"],
                        float(last_row["atr14"]),
                        float(exit_cfg.get("chandelier_atr_mult", 2.2)),
                    )
                    cand = round_to_tick(cand, tick)
                    improved = (cand > saved["stop_price"] + tick) if side == "LONG" else (cand < saved["stop_price"] - tick)
                    if improved:
                        self._replace_stop_order(close_side, cand)
                        saved["stop_price"] = cand
                        log.info("Chandelier Trailing SL diperbarui ke %.4f", cand)

            # Time-stop jika stagnan melebihi max_hold_bars sebelum TP1
            max_hold_min = int(exit_cfg.get("max_hold_bars", 48)) * 60
            held_min = (int(time.time() * 1000) - int(saved["entry_ms"])) / 60_000.0
            if not saved.get("tp1_hit") and held_min >= max_hold_min:
                log.info("Time-stop tercapai (%.0f menit) -> tutup posisi ASTERUSDT", held_min)
                self.client.cancel_all_conditional(self.symbol)
                self.client.market_order(self.symbol, close_side, fmt_qty(live_pos["qty"], float(self.cfg["spec"]["qty_step"])), reduce_only=True)
                return

            saved["mark_price"] = live_pos["mark_price"]
            saved["unrealized_pnl"] = live_pos["unrealized_pnl"]
            saved["roe_pct"] = round(
                calc_roe_pct(live_pos["entry_price"], live_pos["mark_price"], live_pos["qty"], side, saved["leverage"]),
                2,
            )

    def _open_position(self, sig, sizing):
        spec = self.cfg["spec"]
        tick = float(spec["tick_size"])
        step = float(spec["qty_step"])
        min_qty = float(spec["min_qty"])
        min_notional = float(spec["min_notional"])
        exit_cfg = self.cfg["exits"]

        side = sig["side"]
        open_side = "BUY" if side == "LONG" else "SELL"
        close_side = "SELL" if side == "LONG" else "BUY"
        qty = fmt_qty(sizing["qty"], step)

        self.client.set_isolated(self.symbol)
        self.client.set_leverage(self.symbol, sizing["leverage"])
        self.client.cancel_all_conditional(self.symbol)

        order_res = self.client.market_order(self.symbol, open_side, qty)
        fill_price = float(order_res.get("avgPrice") or 0.0) or sig["entry_ref"]
        stop_dist = abs(sig["entry_ref"] - sig["stop_price"])
        stop_px = round_to_tick(fill_price - stop_dist if side == "LONG" else fill_price + stop_dist, tick)
        tp1_r = float(sig.get("tp1_r", exit_cfg.get("partial_at_r", 1.2)))
        tp2_r = float(sig.get("tp2_r", exit_cfg.get("take_profit_r", 2.2)))
        tp1_px = round_to_tick(fill_price + tp1_r * stop_dist if side == "LONG" else fill_price - tp1_r * stop_dist, tick)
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
                self.symbol, close_side, "STOP_MARKET", fmt_price(stop_px, tick), close_position=True
            )
        except Exception as e:
            log.error("GAGAL pasang STOP_MARKET (%s) -> tutup darurat sekarang!", e)
            self.client.market_order(self.symbol, close_side, qty, reduce_only=True)
            raise

        half_qty = fmt_qty(floor_to_step(qty * float(exit_cfg.get("partial_fraction", 0.5)), step), step)
        if half_qty >= min_qty and (half_qty * tp1_px) >= min_notional and (qty - half_qty) >= min_qty:
            try:
                self.client.conditional_order(
                    self.symbol, close_side, "TAKE_PROFIT_MARKET", fmt_price(tp1_px, tick), qty=half_qty
                )
            except Exception as e:
                log.warning("TP1 partial gagal dipasang (%s), lanjut dengan TP2 penuh", e)
                half_qty = 0
        else:
            half_qty = 0

        self.client.conditional_order(
            self.symbol, close_side, "TAKE_PROFIT_MARKET", fmt_price(tp2_px, tick), close_position=True
        )

        now_ms = int(time.time() * 1000)
        self.state["position"] = {
            "side": side,
            "setup": sig["setup"],
            "score": sig["score"],
            "init_qty": qty,
            "rem_qty": qty,
            "partial_qty": half_qty,
            "tp1_hit": False,
            "leverage": sizing["leverage"],
            "margin_used": sizing["margin_used"],
            "risk_usdt": sizing["risk_usdt"],
            "risk_pct": sizing["risk_pct"],
            "entry_price": round(fill_price, 5),
            "mark_price": round(fill_price, 5),
            "stop_price": stop_px,
            "tp1_price": tp1_px,
            "tp2_price": tp2_px,
            "use_bb_mid_tp": use_bb_mid,
            "last_tp_bar_ms": int(self.state.get("last_bar_ms", 0)),
            "roe_pct": 0.0,
            "unrealized_pnl": 0.0,
            "highest_high": fill_price,
            "lowest_low": fill_price,
            "entry_ms": now_ms,
            "entry_time": datetime.now(timezone.utc).isoformat(),
        }
        log.info("ENTRY %s %s qty=%s lev=%dx @ %.4f | SL %.4f | TP1 %.4f | TP2 %.4f",
                 side, sig["setup"], qty, sizing["leverage"], fill_price, stop_px, tp1_px, tp2_px)
        notify.send(
            f"[ASTER] ENTRY {side} ({sig['setup']}) qty={qty} {sizing['leverage']}x @ {fill_price:.4f}\n"
            f"SL={stop_px:.4f} | TP1={tp1_px:.4f} | TP2={tp2_px:.4f}"
        )

    def run_cycle(self):
        self.cfg = load_config()
        now_utc = datetime.now(timezone.utc)
        df_1h, df_4h, live_price = self.fetch_market_frames()
        htf = compute_htf_bias(df_1h, df_4h)
        df_feat = prepare_entry_features(df_1h, self.cfg["strategy"])
        radar_entry = inspect_entry_setups(df_feat, htf, self.cfg["strategy"], self.cfg["exits"])

        if self.has_auth() and not self.dry_run:
            equity = self.client.usdt_balance()
            if not self.state.get("start_equity"):
                self.state["start_equity"] = round(equity, 4)
            self.state["equity"] = round(equity, 4)
            self.state["peak_equity"] = round(max(float(self.state.get("peak_equity", equity)), equity), 4)
        else:
            equity = float(self.state.get("equity", self.cfg["backtest"]["initial_equity"]))

        self._reconcile_position(df_feat, now_utc)

        last_bar_ms = int(df_1h.index[-1].timestamp() * 1000) if not df_1h.empty else 0
        is_new_bar = last_bar_ms > int(self.state.get("last_bar_ms", 0))
        if is_new_bar:
            self.guard.tick_bar(now_utc)
            self.state["last_bar_ms"] = last_bar_ms

        allowed, guard_reason = self.guard.can_trade(now_utc)
        sig = None
        sizing = None
        if self.state.get("position") is None and is_new_bar:
            sig = evaluate_entry_bar(
                df_feat, len(df_feat) - 1, htf,
                self.cfg["strategy"], self.cfg["exits"]
            )
            if sig is not None:
                sizing = calc_compounding_size(
                    equity, float(self.state.get("peak_equity", equity)),
                    sig["entry_ref"], sig["stop_price"], self.cfg["spec"], self.cfg["risk"]
                )
                if sizing is not None and allowed and not self.dry_run and self.has_auth():
                    self._open_position(sig, sizing)

        self.state["guard"] = self.guard.to_dict()
        self.state["guard"]["allowed"] = allowed
        self.state["guard"]["reason"] = guard_reason
        self.state["radar"] = {
            "updated_at": now_utc.isoformat(),
            "price": round(live_price, 5),
            "htf": htf,
            "indicators": radar_entry["indicators"],
            "setups": radar_entry["setups"],
            "active_signal": sig or radar_entry["active_signal"],
        }
        if not self.dry_run:
            save_state(self.state)

        log.info(
            "ASTER=%.4f | Bias=%s (1h:%s 4h:%s ADX:%.1f) | RVOL=%.2fx | Guard=%s | Signal=%s",
            live_price, htf["bias"], htf["bias_1h"], htf["bias_4h"], htf["adx_1h"],
            radar_entry["indicators"].get("rvol", 0.0), guard_reason,
            f"{sig['side']} {sig['setup']}" if sig else "NONE",
        )
        return self.state


def verify_order_flow(cfg, client):
    """Uji end-to-end di Testnet: buka posisi kecil ASTERUSDT -> cek SL/TP -> tutup bersih."""
    symbol = cfg["symbol"]
    tick = float(cfg["spec"]["tick_size"])
    price = client.mark_price(symbol)
    qty = max(int(cfg["spec"]["min_qty"]), int(math.ceil(6.0 / price)))
    sl_px = fmt_price(price * 0.96, tick)
    tp_px = fmt_price(price * 1.04, tick)

    log.info("VERIFY: mark=%.4f | qty=%d ASTER | SL=%s | TP=%s", price, qty, sl_px, tp_px)
    client.set_isolated(symbol)
    client.set_leverage(symbol, 5)
    client.cancel_all_conditional(symbol)

    client.market_order(symbol, "BUY", qty)
    client.conditional_order(symbol, "SELL", "STOP_MARKET", sl_px, close_position=True)
    client.conditional_order(symbol, "SELL", "TAKE_PROFIT_MARKET", tp_px, close_position=True)

    orders = client.open_conditional_orders(symbol)
    log.info("VERIFY: %d conditional orders aktif di server Testnet", len(orders))

    client.cancel_all_conditional(symbol)
    amt = client.position_amount(symbol)
    if abs(amt) > 0:
        client.market_order(symbol, "SELL" if amt > 0 else "BUY", int(abs(amt)), reduce_only=True)
    log.info("VERIFY SELESAI: posisi & order ASTERUSDT kembali bersih (amt=%.1f)", client.position_amount(symbol))


def main():
    setup_logging()
    env_used = load_env()
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Live Testnet bot scalping ASTERUSDT")
    parser.add_argument("--dry-run", action="store_true", help="Evaluasi sinyal tanpa mengirim order")
    parser.add_argument("--once", action="store_true", help="Jalankan satu siklus lalu berhenti")
    parser.add_argument("--verify-order", action="store_true", help="Uji order nyata kecil lalu tutup bersih di Testnet")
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
        verify_order_flow(cfg, client)
        return

    bot = AsterLiveBot(cfg, client, dry_run=args.dry_run)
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
