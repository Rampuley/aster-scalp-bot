"""Mesin backtest historis bebas look-ahead bias untuk scalping compounding ASTERUSDT.

Contoh:
    python backtest.py
    python backtest.py --start 2026-01-01 --end 2026-03-31 --equity 100
"""
import argparse
import json
import os
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import load_klines, resample_ohlcv
from risk import (
    RiskGuard,
    calc_compounding_size,
    floor_to_step,
    round_to_tick,
    update_chandelier_stop,
)
from strategy import build_signal_series

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
RESULTS_DIR = os.path.join(HERE, "results")


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def _apply_slippage(price, side, is_entry, slip_frac):
    """Geser harga eksekusi searah dampak pasar."""
    if is_entry:
        return price * (1.0 + slip_frac) if side == "LONG" else price * (1.0 - slip_frac)
    return price * (1.0 - slip_frac) if side == "LONG" else price * (1.0 + slip_frac)


def _pnl_usdt(entry, exit_px, qty, side):
    if side == "LONG":
        return (exit_px - entry) * qty
    return (entry - exit_px) * qty


def run_backtest(cfg, start, end, initial_equity):
    symbol = cfg["symbol"]
    spec = cfg["spec"]
    tick = float(spec["tick_size"])
    qty_step = float(spec["qty_step"])
    min_qty = float(spec["min_qty"])
    min_notional = float(spec["min_notional"])

    risk_cfg = cfg["risk"]
    strat_cfg = cfg["strategy"]
    exit_cfg = cfg["exits"]
    cost_cfg = cfg["costs"]

    fee_frac = float(cost_cfg.get("taker_fee_pct", 0.05)) / 100.0
    slip_frac = float(cost_cfg.get("slippage_pct", 0.02)) / 100.0
    fund_frac = float(cost_cfg.get("funding_pct_per_8h", 0.01)) / 100.0

    be_buf = float(exit_cfg.get("breakeven_buffer_pct", 0.15)) / 100.0
    partial_frac = float(exit_cfg.get("partial_fraction", 0.5))
    chand_mult = float(exit_cfg.get("chandelier_atr_mult", 2.2))
    max_hold_bars = int(exit_cfg.get("max_hold_bars", 48))

    warmup_start = (datetime.strptime(start, "%Y-%m-%d") - timedelta(days=15)).strftime("%Y-%m-%d")
    df_1h = load_klines(symbol, "1h", warmup_start, end)
    df_4h = resample_ohlcv(df_1h, "4h")

    feat, signals = build_signal_series(df_1h, df_4h, strat_cfg, exit_cfg)
    start_ts = pd.Timestamp(start, tz="UTC")

    equity = float(initial_equity)
    peak_equity = equity
    guard = RiskGuard(
        daily_loss_limit_r=risk_cfg.get("daily_loss_limit_r", 3.0),
        max_consecutive_losses=risk_cfg.get("max_consecutive_losses", 2),
        cooldown_bars_after_sl=risk_cfg.get("cooldown_bars_after_sl", 2),
    )

    trades = []
    equity_curve = []
    pos = None

    timestamps = feat.index
    opens = feat["open"].to_numpy()
    highs = feat["high"].to_numpy()
    lows = feat["low"].to_numpy()
    closes = feat["close"].to_numpy()
    atrs = feat["atr14"].to_numpy()
    bb_mids = feat["bb_mid"].to_numpy()

    for i in range(len(feat)):
        ts = timestamps[i]
        if ts < start_ts:
            continue

        guard.tick_bar(ts.to_pydatetime())
        bar_open = float(opens[i])
        bar_high = float(highs[i])
        bar_low = float(lows[i])
        bar_close = float(closes[i])
        bar_atr = float(atrs[i]) if pd.notna(atrs[i]) else 0.0

        # 1. Kelola posisi yang sedang terbuka pada bar i
        if pos is not None:
            pos["bars_held"] += 1
            pos["highest_high"] = max(pos["highest_high"], bar_high)
            pos["lowest_low"] = min(pos["lowest_low"], bar_low)

            # Biaya funding tiap batas 8 jam (00:00, 08:00, 16:00 UTC)
            if ts.minute == 0 and ts.hour in (0, 8, 16):
                funding_cost = pos["rem_qty"] * bar_open * fund_frac
                pos["funding_paid"] += funding_cost
                equity -= funding_cost

            side = pos["side"]
            closed_reason = None
            exit_px = None

            # Perbarui target dinamis BB Mid dari candle 1h terakhir yang sudah tutup (tanpa look-ahead)
            if pos.get("use_bb_mid_tp") and i > 0 and pd.notna(bb_mids[i - 1]):
                dyn_tp = round_to_tick(float(bb_mids[i - 1]), tick)
                if side == "LONG" and dyn_tp <= bar_open:
                    dyn_tp = bar_open
                elif side == "SHORT" and dyn_tp >= bar_open:
                    dyn_tp = bar_open
                pos["tp2"] = dyn_tp

            # Cek Stop Loss terlebih dahulu (konservatif)
            sl_hit = (bar_low <= pos["stop"]) if side == "LONG" else (bar_high >= pos["stop"])
            if sl_hit:
                exit_px = _apply_slippage(pos["stop"], side, False, slip_frac)
                closed_reason = "TRAILING_SL" if pos["tp1_hit"] else "STOP_LOSS"
            else:
                # Cek TP1 partial jika belum tercapai dan partial_qty valid
                if not pos["tp1_hit"] and pos["partial_qty"] > 0:
                    tp1_hit = (bar_high >= pos["tp1"]) if side == "LONG" else (bar_low <= pos["tp1"])
                    if tp1_hit:
                        px1 = _apply_slippage(pos["tp1"], side, False, slip_frac)
                        gross1 = _pnl_usdt(pos["entry"], px1, pos["partial_qty"], side)
                        fee1 = pos["partial_qty"] * px1 * fee_frac
                        net1 = gross1 - fee1
                        equity += net1
                        pos["realized_pnl"] += net1
                        pos["fees_paid"] += fee1
                        pos["rem_qty"] -= pos["partial_qty"]
                        pos["tp1_hit"] = True
                        # Geser SL ke breakeven + buffer biaya
                        if side == "LONG":
                            be_px = round_to_tick(pos["entry"] * (1.0 + be_buf), tick)
                            pos["stop"] = max(pos["stop"], be_px)
                        else:
                            be_px = round_to_tick(pos["entry"] * (1.0 - be_buf), tick)
                            pos["stop"] = min(pos["stop"], be_px)

                # Cek TP2 full target
                tp2_hit = (bar_high >= pos["tp2"]) if side == "LONG" else (bar_low <= pos["tp2"])
                if tp2_hit and pos["rem_qty"] > 0:
                    exit_px = _apply_slippage(pos["tp2"], side, False, slip_frac)
                    closed_reason = "TAKE_PROFIT"
                elif pos["bars_held"] >= max_hold_bars and not pos["tp1_hit"]:
                    exit_px = _apply_slippage(bar_close, side, False, slip_frac)
                    closed_reason = "TIME_STOP"

            if closed_reason is not None and pos["rem_qty"] > 0:
                gross_rem = _pnl_usdt(pos["entry"], exit_px, pos["rem_qty"], side)
                fee_rem = pos["rem_qty"] * exit_px * fee_frac
                net_rem = gross_rem - fee_rem
                equity += net_rem
                total_net = pos["realized_pnl"] + net_rem - pos["entry_fee"] - pos["funding_paid"]
                #Catatan: entry_fee sudah dipotong saat entry, funding sudah dipotong saat 8h,
                #jadi net_pnl trade keseluruhan = (net_rem + realized_pnl - entry_fee - funding_paid).
                risk_usdt = max(pos["risk_usdt"], 1e-9)
                r_mult = total_net / risk_usdt
                peak_equity = max(peak_equity, equity)
                guard.record_trade(r_mult, ts.to_pydatetime(), was_stop_loss=(closed_reason == "STOP_LOSS"))

                trades.append({
                    "entry_time": pos["entry_time"].isoformat(),
                    "exit_time": ts.isoformat(),
                    "side": side,
                    "setup": pos["setup"],
                    "score": pos["score"],
                    "qty": pos["init_qty"],
                    "leverage": pos["leverage"],
                    "margin_used": pos["margin_used"],
                    "risk_pct": pos["risk_pct"],
                    "entry_price": round(pos["entry"], 5),
                    "exit_price": round(exit_px, 5),
                    "exit_reason": closed_reason,
                    "bars_held": pos["bars_held"],
                    "net_pnl": round(total_net, 4),
                    "r_multiple": round(r_mult, 3),
                    "equity_after": round(equity, 4),
                })
                pos = None
            elif pos is not None and pos["tp1_hit"] and bar_atr > 0:
                # Perbarui Chandelier trailing stop di penutupan bar
                new_stop = update_chandelier_stop(
                    side, pos["stop"], pos["highest_high"], pos["lowest_low"], bar_atr, chand_mult
                )
                pos["stop"] = round_to_tick(new_stop, tick)

        # 2. Catat kurva ekuitas setiap 1 jam agar ringkas dan akurat
        if ts.minute == 0 or pos is None:
            dd_pct = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
            equity_curve.append({"time": ts, "equity": equity, "dd_pct": dd_pct})

        # 3. Cek sinyal baru dari bar sebelumnya (i - 1) untuk masuk di open bar i
        if pos is None and i > 0:
            sig = signals[i - 1]
            if sig is not None:
                allowed, _ = guard.can_trade(ts.to_pydatetime())
                if allowed and equity > min_notional:
                    side = sig["side"]
                    tp1_r = float(sig.get("tp1_r", exit_cfg.get("partial_at_r", 1.2)))
                    tp2_r = float(sig.get("tp2_r", exit_cfg.get("take_profit_r", 2.2)))
                    entry_px = _apply_slippage(bar_open, side, True, slip_frac)
                    min_mid_frac = float(strat_cfg.get("min_mid_distance_pct", 0.4)) / 100.0
                    use_bb_mid = bool(sig.get("use_bb_mid_tp"))
                    if use_bb_mid:
                        bb_mid_val = float(sig["bb_mid"])
                        if (side == "LONG" and bb_mid_val <= entry_px * (1.0 + min_mid_frac)) or (
                            side == "SHORT" and bb_mid_val >= entry_px * (1.0 - min_mid_frac)
                        ):
                            continue

                    stop_dist = abs(sig["entry_ref"] - sig["stop_price"])
                    stop_px = round_to_tick(entry_px - stop_dist if side == "LONG" else entry_px + stop_dist, tick)
                    tp1_px = round_to_tick(entry_px + tp1_r * stop_dist if side == "LONG" else entry_px - tp1_r * stop_dist, tick)
                    if use_bb_mid:
                        tp2_px = round_to_tick(float(sig["bb_mid"]), tick)
                    else:
                        tp2_px = round_to_tick(entry_px + tp2_r * stop_dist if side == "LONG" else entry_px - tp2_r * stop_dist, tick)

                    sizing = calc_compounding_size(equity, peak_equity, entry_px, stop_px, spec, risk_cfg)
                    if sizing is not None:
                        qty = sizing["qty"]
                        entry_fee = qty * entry_px * fee_frac
                        equity -= entry_fee

                        half_qty = floor_to_step(qty * partial_frac, qty_step)
                        if qty_step >= 1:
                            half_qty = int(round(half_qty))
                        if half_qty < min_qty or (half_qty * tp1_px) < min_notional or (qty - half_qty) < min_qty:
                            half_qty = 0

                        pos = {
                            "entry_time": ts,
                            "side": side,
                            "setup": sig["setup"],
                            "score": sig["score"],
                            "entry": entry_px,
                            "stop": stop_px,
                            "tp1": tp1_px,
                            "tp2": tp2_px,
                            "use_bb_mid_tp": use_bb_mid,
                            "init_qty": qty,
                            "rem_qty": qty,
                            "partial_qty": half_qty,
                            "tp1_hit": False,
                            "leverage": sizing["leverage"],
                            "margin_used": sizing["margin_used"],
                            "risk_pct": sizing["risk_pct"],
                            "risk_usdt": sizing["risk_usdt"],
                            "entry_fee": entry_fee,
                            "fees_paid": entry_fee,
                            "funding_paid": 0.0,
                            "realized_pnl": 0.0,
                            "bars_held": 0,
                            "highest_high": bar_high,
                            "lowest_low": bar_low,
                        }

    peak_equity = max(peak_equity, equity)
    return _summarize_and_save(trades, equity_curve, initial_equity, equity, start, end)


def _summarize_and_save(trades, equity_curve, initial_equity, final_equity, start, end):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    trades_df = pd.DataFrame(trades)
    eq_df = pd.DataFrame(equity_curve)

    total_trades = len(trades_df)
    if total_trades > 0:
        wins = trades_df[trades_df["net_pnl"] > 0]
        losses = trades_df[trades_df["net_pnl"] <= 0]
        win_rate = len(wins) / total_trades * 100.0
        gross_win = float(wins["net_pnl"].sum())
        gross_loss = abs(float(losses["net_pnl"].sum()))
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else 99.9
        expectancy_r = float(trades_df["r_multiple"].mean())
        trades_df.to_csv(os.path.join(RESULTS_DIR, "aster_trades.csv"), index=False)
    else:
        win_rate = 0.0
        profit_factor = 0.0
        expectancy_r = 0.0

    max_dd_pct = float(eq_df["dd_pct"].max()) if not eq_df.empty else 0.0
    total_return_pct = ((final_equity - initial_equity) / initial_equity) * 100.0 if initial_equity > 0 else 0.0
    multiplier = final_equity / initial_equity if initial_equity > 0 else 1.0

    setup_stats = {}
    if total_trades > 0:
        for setup_name, grp in trades_df.groupby("setup"):
            setup_stats[setup_name] = {
                "trades": int(len(grp)),
                "win_rate_pct": round(float((grp["net_pnl"] > 0).mean() * 100.0), 1),
                "net_pnl": round(float(grp["net_pnl"].sum()), 2),
                "avg_r": round(float(grp["r_multiple"].mean()), 3),
            }

    summary = {
        "symbol": "ASTERUSDT",
        "start": start,
        "end": end,
        "initial_equity": round(initial_equity, 2),
        "final_equity": round(final_equity, 2),
        "multiplier": round(multiplier, 2),
        "total_return_pct": round(total_return_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "total_trades": int(total_trades),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "expectancy_r": round(expectancy_r, 3),
        "setups": setup_stats,
    }

    with open(os.path.join(RESULTS_DIR, "aster_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not eq_df.empty:
        _plot_equity(eq_df, summary, os.path.join(RESULTS_DIR, "aster_equity.png"))

    return summary


def _plot_equity(eq_df, summary, out_path):
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor("#0b0f17")
    ax1.set_facecolor("#111827")
    ax2.set_facecolor("#111827")

    ax1.plot(eq_df["time"], eq_df["equity"], color="#22d3ee", linewidth=1.8, label="Ekuitas (USDT)")
    ax1.axhline(summary["initial_equity"], color="#64748b", linestyle="--", linewidth=1.0, label="Modal Awal")
    ax1.axhline(summary["initial_equity"] * 2.0, color="#10b981", linestyle=":", linewidth=1.2, label="Target 2x")
    ax1.axhline(summary["initial_equity"] * 4.0, color="#f59e0b", linestyle=":", linewidth=1.2, label="Target 4x")
    ax1.set_title(
        f"ASTERUSDT Scalping Compounding ({summary['start']} s/d {summary['end']}) | "
        f"Return: {summary['total_return_pct']:+.1f}% ({summary['multiplier']:.2f}x) | "
        f"WR: {summary['win_rate_pct']:.1f}% | PF: {summary['profit_factor']:.2f}",
        fontsize=11,
        color="#f8fafc",
    )
    ax1.set_ylabel("Ekuitas (USDT)")
    ax1.grid(alpha=0.15)
    ax1.legend(loc="upper left", frameon=False)

    ax2.fill_between(eq_df["time"], -eq_df["dd_pct"], 0, color="#f43f5e", alpha=0.4)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.15)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    bt = cfg["backtest"]
    parser = argparse.ArgumentParser(description="Backtest scalping compounding ASTERUSDT")
    parser.add_argument("--start", default=bt["start"], help="Tanggal mulai YYYY-MM-DD")
    parser.add_argument("--end", default=bt["end"], help="Tanggal selesai YYYY-MM-DD")
    parser.add_argument("--equity", type=float, default=bt["initial_equity"], help="Modal awal USDT")
    args = parser.parse_args()

    summary = run_backtest(cfg, args.start, args.end, args.equity)
    print("\n=== HASIL BACKTEST ASTERUSDT SCALPING ===")
    print(f"Periode         : {summary['start']} s/d {summary['end']}")
    print(f"Modal Awal      : ${summary['initial_equity']:.2f}")
    print(f"Ekuitas Akhir   : ${summary['final_equity']:.2f} ({summary['multiplier']:.2f}x / {summary['total_return_pct']:+.2f}%)")
    print(f"Total Trade     : {summary['total_trades']}")
    print(f"Win Rate        : {summary['win_rate_pct']:.2f}%")
    print(f"Profit Factor   : {summary['profit_factor']:.2f}")
    print(f"Expectancy (R)  : {summary['expectancy_r']:+.3f}R")
    print(f"Max Drawdown    : {summary['max_drawdown_pct']:.2f}%")
    if summary["setups"]:
        print("\nRincian per Setup:")
        for name, st in summary["setups"].items():
            print(f"  - {name:18s}: {st['trades']:3d} trade | WR {st['win_rate_pct']:5.1f}% | PnL ${st['net_pnl']:+7.2f} | Avg {st['avg_r']:+.3f}R")
    print("\nOutput tersimpan di folder results/ (aster_trades.csv, aster_summary.json, aster_equity.png)")


if __name__ == "__main__":
    main()
