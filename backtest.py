"""Mesin backtest historis Hybrid 15m Fast Scalp + 1h Sniper untuk ASTERUSDT & XAUUSDT.

Contoh:
    python backtest.py
    python backtest.py --start 2026-06-01 --end 2026-11-30 --equity 10
    python backtest.py --symbol XAUUSDT --equity 10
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
from risk import RiskGuard, calc_compounding_size, round_to_tick
from strategy import build_hybrid_signals

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
RESULTS_DIR = os.path.join(HERE, "results")


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def _apply_slippage(price, side, is_entry, slip_frac):
    if is_entry:
        return price * (1.0 + slip_frac) if side == "LONG" else price * (1.0 - slip_frac)
    return price * (1.0 - slip_frac) if side == "LONG" else price * (1.0 + slip_frac)


def _pnl_usdt(entry, exit_px, qty, side):
    return (exit_px - entry) * qty if side == "LONG" else (entry - exit_px) * qty


def run_backtest(cfg, start, end, initial_equity, symbol_filter="ALL"):
    symbols_cfg = cfg.get("symbols") or {cfg["symbol"]: cfg["spec"]}
    if symbol_filter != "ALL":
        if symbol_filter not in symbols_cfg:
            raise ValueError(f"Simbol {symbol_filter} tidak ditemukan di config.json")
        symbols_cfg = {symbol_filter: symbols_cfg[symbol_filter]}

    risk_cfg = cfg["risk"]
    strat_cfg = cfg["strategy"]
    exit_cfg = cfg["exits"]
    cost_cfg = cfg["costs"]

    fee_frac = float(cost_cfg.get("taker_fee_pct", 0.05)) / 100.0
    slip_frac = float(cost_cfg.get("slippage_pct", 0.02)) / 100.0
    fund_frac = float(cost_cfg.get("funding_pct_per_8h", 0.01)) / 100.0
    max_open = int(risk_cfg.get("max_open_positions", 2))
    max_hold_15m = int(exit_cfg.get("max_hold_bars_15m", 32))
    max_hold_1h_in_15m = int(exit_cfg.get("max_hold_bars", 48)) * 4

    warmup_start = (datetime.strptime(start, "%Y-%m-%d") - timedelta(days=15)).strftime("%Y-%m-%d")
    start_ts = pd.Timestamp(start, tz="UTC")

    # Muat seluruh simbol & bangun sinyal Hybrid 15m + 1h tanpa look-ahead
    market = {}
    all_times = set()
    for sym, spec in symbols_cfg.items():
        df_15m = load_klines(sym, "15m", warmup_start, end)
        df_1h = resample_ohlcv(df_15m, "1h")
        df_4h = resample_ohlcv(df_15m, "4h")
        feat, sigs = build_hybrid_signals(df_15m, df_1h, df_4h, strat_cfg, exit_cfg, sym_spec=spec)
        time_to_idx = {ts: idx for idx, ts in enumerate(feat.index)}
        market[sym] = {
            "spec": spec,
            "feat": feat,
            "sigs": sigs,
            "time_to_idx": time_to_idx,
            "open": feat["open"].to_numpy(),
            "high": feat["high"].to_numpy(),
            "low": feat["low"].to_numpy(),
            "close": feat["close"].to_numpy(),
            "bb_mid_1h": feat["bb_mid_1h"].to_numpy(),
        }
        all_times.update(ts for ts in feat.index if ts >= start_ts)

    timeline = sorted(all_times)
    equity = float(initial_equity)
    peak_equity = equity
    guard = RiskGuard(
        daily_loss_limit_r=risk_cfg.get("daily_loss_limit_r", 3.0),
        max_consecutive_losses=risk_cfg.get("max_consecutive_losses", 2),
        cooldown_bars_after_sl=risk_cfg.get("cooldown_bars_after_sl", 2),
    )

    positions = {}
    trades = []
    equity_curve = []

    for ts in timeline:
        guard.tick_bar(ts.to_pydatetime())

        # 1. Kelola posisi terbuka di tiap simbol
        for sym in list(positions.keys()):
            m = market[sym]
            i = m["time_to_idx"].get(ts)
            if i is None:
                continue
            pos = positions[sym]
            spec = m["spec"]
            tick = float(spec["tick_size"])

            bar_open = float(m["open"][i])
            bar_high = float(m["high"][i])
            bar_low = float(m["low"][i])
            bar_close = float(m["close"][i])
            pos["bars_held"] += 1

            if ts.minute == 0 and ts.hour in (0, 8, 16):
                fc = pos["qty"] * bar_open * fund_frac
                pos["funding_paid"] += fc
                equity -= fc

            side = pos["side"]
            if pos["use_bb_mid_tp"] and i > 0 and pd.notna(m["bb_mid_1h"][i - 1]):
                dyn_tp = round_to_tick(float(m["bb_mid_1h"][i - 1]), tick)
                if side == "LONG" and dyn_tp <= bar_open:
                    dyn_tp = bar_open
                elif side == "SHORT" and dyn_tp >= bar_open:
                    dyn_tp = bar_open
                pos["tp2"] = dyn_tp

            closed_reason = None
            exit_px = None
            sl_hit = (bar_low <= pos["stop"]) if side == "LONG" else (bar_high >= pos["stop"])
            tp_hit = (bar_high >= pos["tp2"]) if side == "LONG" else (bar_low <= pos["tp2"])
            if sl_hit:
                exit_px = _apply_slippage(pos["stop"], side, False, slip_frac)
                closed_reason = "STOP_LOSS"
            elif tp_hit:
                exit_px = _apply_slippage(pos["tp2"], side, False, slip_frac)
                closed_reason = "TAKE_PROFIT"
            elif pos["bars_held"] >= pos["max_hold"]:
                exit_px = _apply_slippage(bar_close, side, False, slip_frac)
                closed_reason = "TIME_STOP"

            if closed_reason is not None:
                gross = _pnl_usdt(pos["entry"], exit_px, pos["qty"], side)
                exit_fee = pos["qty"] * exit_px * fee_frac
                net_leg = gross - exit_fee
                equity += net_leg
                total_net = net_leg - pos["entry_fee"] - pos["funding_paid"]
                r_mult = total_net / max(pos["risk_usdt"], 1e-9)
                peak_equity = max(peak_equity, equity)
                guard.record_trade(r_mult, ts.to_pydatetime(), was_stop_loss=(closed_reason == "STOP_LOSS"))

                trades.append({
                    "symbol": sym,
                    "tf": pos["tf"],
                    "entry_time": pos["entry_time"].isoformat(),
                    "exit_time": ts.isoformat(),
                    "side": side,
                    "setup": pos["setup"],
                    "score": pos["score"],
                    "qty": pos["qty"],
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
                del positions[sym]

        if ts.minute == 0 or not positions:
            dd_pct = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
            equity_curve.append({"time": ts, "equity": equity, "dd_pct": dd_pct})

        # 2. Evaluasi sinyal entry baru dari bar sebelumnya (i - 1)
        if len(positions) >= max_open:
            continue
        allowed, _ = guard.can_trade(ts.to_pydatetime())
        if not allowed or equity <= 2.0:
            continue

        used_margin = sum(p["margin_used"] for p in positions.values())
        for sym, m in market.items():
            if sym in positions or len(positions) >= max_open:
                continue
            i = m["time_to_idx"].get(ts)
            if i is None or i < 1:
                continue
            sig = m["sigs"][i - 1]
            if sig is None:
                continue

            spec = m["spec"]
            tick = float(spec["tick_size"])
            bar_open = float(m["open"][i])
            side = sig["side"]
            entry_px = _apply_slippage(bar_open, side, True, slip_frac)
            use_bb_mid = bool(sig.get("use_bb_mid_tp"))
            min_mid_frac = float(strat_cfg.get("min_mid_distance_pct", 0.4)) / 100.0
            if use_bb_mid:
                bb_mid_val = float(sig["bb_mid"])
                if (side == "LONG" and bb_mid_val <= entry_px * (1.0 + min_mid_frac)) or (
                    side == "SHORT" and bb_mid_val >= entry_px * (1.0 - min_mid_frac)
                ):
                    continue

            stop_dist = abs(sig["entry_ref"] - sig["stop_price"])
            stop_px = round_to_tick(entry_px - stop_dist if side == "LONG" else entry_px + stop_dist, tick)
            tp2_r = float(sig.get("tp2_r", exit_cfg.get("take_profit_r", 2.2)))
            if use_bb_mid:
                tp2_px = round_to_tick(float(sig["bb_mid"]), tick)
            else:
                tp2_px = round_to_tick(entry_px + tp2_r * stop_dist if side == "LONG" else entry_px - tp2_r * stop_dist, tick)

            avail_eq = max(0.0, equity - used_margin * 0.5)
            sizing = calc_compounding_size(avail_eq, peak_equity, entry_px, stop_px, spec, risk_cfg)
            if sizing is None or (used_margin + sizing["margin_used"]) > equity * 0.90:
                continue

            qty = sizing["qty"]
            entry_fee = qty * entry_px * fee_frac
            equity -= entry_fee
            used_margin += sizing["margin_used"]

            positions[sym] = {
                "entry_time": ts,
                "tf": sig.get("tf", "1h"),
                "side": side,
                "setup": sig["setup"],
                "score": sig["score"],
                "entry": entry_px,
                "stop": stop_px,
                "tp2": tp2_px,
                "use_bb_mid_tp": use_bb_mid,
                "qty": qty,
                "leverage": sizing["leverage"],
                "margin_used": sizing["margin_used"],
                "risk_pct": sizing["risk_pct"],
                "risk_usdt": sizing["risk_usdt"],
                "entry_fee": entry_fee,
                "funding_paid": 0.0,
                "bars_held": 0,
                "max_hold": max_hold_15m if sig.get("tf") == "15m" else max_hold_1h_in_15m,
            }

    peak_equity = max(peak_equity, equity)
    return _summarize_and_save(trades, equity_curve, initial_equity, equity, start, end, list(symbols_cfg.keys()))


def _summarize_and_save(trades, equity_curve, initial_equity, final_equity, start, end, symbols):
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
        win_rate, profit_factor, expectancy_r = 0.0, 0.0, 0.0

    max_dd_pct = float(eq_df["dd_pct"].max()) if not eq_df.empty else 0.0
    total_return_pct = ((final_equity - initial_equity) / initial_equity) * 100.0 if initial_equity > 0 else 0.0
    multiplier = final_equity / initial_equity if initial_equity > 0 else 1.0

    setup_stats = {}
    symbol_stats = {}
    if total_trades > 0:
        for setup_name, grp in trades_df.groupby("setup"):
            setup_stats[setup_name] = {
                "trades": int(len(grp)),
                "win_rate_pct": round(float((grp["net_pnl"] > 0).mean() * 100.0), 1),
                "net_pnl": round(float(grp["net_pnl"].sum()), 2),
                "avg_r": round(float(grp["r_multiple"].mean()), 3),
            }
        for sym_name, grp in trades_df.groupby("symbol"):
            symbol_stats[sym_name] = {
                "trades": int(len(grp)),
                "win_rate_pct": round(float((grp["net_pnl"] > 0).mean() * 100.0), 1),
                "net_pnl": round(float(grp["net_pnl"].sum()), 2),
                "min_lev": int(grp["leverage"].min()),
                "max_lev": int(grp["leverage"].max()),
            }

    summary = {
        "symbols": symbols,
        "symbol": "+".join(symbols),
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
        "by_symbol": symbol_stats,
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
        f"{summary['symbol']} Hybrid 15m+1h ({summary['start']} s/d {summary['end']}) | "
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
    parser = argparse.ArgumentParser(description="Backtest Hybrid 15m+1h ASTERUSDT & XAUUSDT")
    parser.add_argument("--start", default=bt["start"], help="Tanggal mulai YYYY-MM-DD")
    parser.add_argument("--end", default=bt["end"], help="Tanggal selesai YYYY-MM-DD")
    parser.add_argument("--equity", type=float, default=bt["initial_equity"], help="Modal awal USDT")
    parser.add_argument("--symbol", default="ALL", help="ALL, ASTERUSDT, atau XAUUSDT")
    args = parser.parse_args()

    summary = run_backtest(cfg, args.start, args.end, args.equity, symbol_filter=args.symbol)
    print(f"\n=== HASIL BACKTEST HYBRID ({summary['symbol']}) ===")
    print(f"Periode         : {summary['start']} s/d {summary['end']}")
    print(f"Modal Awal      : ${summary['initial_equity']:.2f}")
    print(f"Ekuitas Akhir   : ${summary['final_equity']:.2f} ({summary['multiplier']:.2f}x / {summary['total_return_pct']:+.2f}%)")
    print(f"Total Trade     : {summary['total_trades']}")
    print(f"Win Rate        : {summary['win_rate_pct']:.2f}%")
    print(f"Profit Factor   : {summary['profit_factor']:.2f}")
    print(f"Expectancy (R)  : {summary['expectancy_r']:+.3f}R")
    print(f"Max Drawdown    : {summary['max_drawdown_pct']:.2f}%")
    if summary["by_symbol"]:
        print("\nRincian per Aset:")
        for s_name, st in summary["by_symbol"].items():
            print(f"  - {s_name:10s}: {st['trades']:3d} trade | WR {st['win_rate_pct']:5.1f}% | PnL ${st['net_pnl']:+7.2f} | Lev {st['min_lev']}x-{st['max_lev']}x")
    if summary["setups"]:
        print("\nRincian per Setup:")
        for name, st in summary["setups"].items():
            print(f"  - {name:18s}: {st['trades']:3d} trade | WR {st['win_rate_pct']:5.1f}% | PnL ${st['net_pnl']:+7.2f} | Avg {st['avg_r']:+.3f}R")
    print("\nOutput tersimpan di folder results/ (aster_trades.csv, aster_summary.json, aster_equity.png)")


if __name__ == "__main__":
    main()
