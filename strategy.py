"""Strategi scalping khusus ASTERUSDT (15m Exhaustion & Snapback + konteks 1h/4h).

Dipakai secara identik oleh backtest.py, live.py, dan dashboard.py agar logika
simulasi historis dan eksekusi Binance Futures Testnet seragam 100%.
"""
import math

import pandas as pd

import indicators as ind


def _combine_bias(bias_1h, bias_4h, adx_1h):
    """Gabungkan arah 1h dan 4h menjadi bias konteks ('LONG', 'SHORT', atau 'NEUTRAL')."""
    if bias_1h == "LONG" and bias_4h != "SHORT":
        if bias_4h == "NEUTRAL" and (pd.isna(adx_1h) or adx_1h < 20.0):
            return "NEUTRAL"
        return "LONG"
    if bias_1h == "SHORT" and bias_4h != "LONG":
        if bias_4h == "NEUTRAL" and (pd.isna(adx_1h) or adx_1h < 20.0):
            return "NEUTRAL"
        return "SHORT"
    return "NEUTRAL"


def prepare_htf_features(df_1h, df_4h):
    """Hitung fitur tren pada candle 1h dan 4h yang sudah tutup."""
    h1 = df_1h.copy()
    h1["ema20"] = ind.ema(h1["close"], 20)
    h1["ema50"] = ind.ema(h1["close"], 50)
    h1["adx14"] = ind.adx(h1, 14)

    bias_1h = pd.Series("NEUTRAL", index=h1.index, dtype="object")
    long_1h = (h1["close"] > h1["ema20"]) & (h1["ema20"] > h1["ema50"])
    short_1h = (h1["close"] < h1["ema20"]) & (h1["ema20"] < h1["ema50"])
    bias_1h = bias_1h.where(~long_1h, "LONG").where(~short_1h, "SHORT")
    h1["bias_1h"] = bias_1h

    h4 = df_4h.copy()
    h4["ema50"] = ind.ema(h4["close"], 50)
    bias_4h = pd.Series("NEUTRAL", index=h4.index, dtype="object")
    long_4h = h4["close"] > h4["ema50"]
    short_4h = h4["close"] < h4["ema50"]
    bias_4h = bias_4h.where(~long_4h, "LONG").where(~short_4h, "SHORT")
    h4["bias_4h"] = bias_4h
    return h1, h4


def compute_htf_bias(df_1h, df_4h):
    """Evaluasi bias HTF terkini dari bar 1h dan 4h terakhir yang sudah ditutup."""
    if df_1h is None or df_4h is None or len(df_1h) < 55 or len(df_4h) < 55:
        return {
            "bias": "NEUTRAL",
            "bias_1h": "NEUTRAL",
            "bias_4h": "NEUTRAL",
            "adx_1h": 0.0,
            "ema20_1h": 0.0,
            "ema50_1h": 0.0,
            "ema50_4h": 0.0,
        }

    h1, h4 = prepare_htf_features(df_1h, df_4h)
    last_1h = h1.iloc[-1]
    last_4h = h4.iloc[-1]
    b1 = str(last_1h["bias_1h"])
    b4 = str(last_4h["bias_4h"])
    adx_1h = float(last_1h["adx14"]) if pd.notna(last_1h["adx14"]) else 0.0
    combined = _combine_bias(b1, b4, adx_1h)

    return {
        "bias": combined,
        "bias_1h": b1,
        "bias_4h": b4,
        "adx_1h": round(adx_1h, 2),
        "ema20_1h": round(float(last_1h["ema20"]), 6) if pd.notna(last_1h["ema20"]) else 0.0,
        "ema50_1h": round(float(last_1h["ema50"]), 6) if pd.notna(last_1h["ema50"]) else 0.0,
        "ema50_4h": round(float(last_4h["ema50"]), 6) if pd.notna(last_4h["ema50"]) else 0.0,
    }


def prepare_entry_features(df_15m, strat_cfg=None):
    """Tambahkan indikator Bollinger, RSI, ATR, ADX, EMA, dan RVOL pada candle 15m."""
    cfg = strat_cfg or {}
    bb_period = int(cfg.get("bb_period", 20))
    climax_mult = float(cfg.get("climax_bb_mult", 2.5))
    snap_mult = float(cfg.get("snapback_bb_mult", 2.2))

    feat = df_15m.copy()
    feat["ema9"] = ind.ema(feat["close"], 9)
    feat["ema21"] = ind.ema(feat["close"], 21)
    feat["rsi14"] = ind.rsi(feat["close"], 14)
    feat["atr14"] = ind.atr(feat, 14)
    feat["adx14"] = ind.adx(feat, 14)
    feat["rvol"] = ind.rvol(feat["volume"], 20)
    mid, ub_c, lb_c = ind.bollinger(feat["close"], period=bb_period, mult=climax_mult)
    _, ub_s, lb_s = ind.bollinger(feat["close"], period=bb_period, mult=snap_mult)
    feat["bb_mid"] = mid
    feat["bb_upper_climax"] = ub_c
    feat["bb_lower_climax"] = lb_c
    feat["bb_upper_snap"] = ub_s
    feat["bb_lower_snap"] = lb_s
    return feat


def _build_levels(side, entry_ref, atr_val, strat_cfg, tp1_r, tp2_r):
    """Hitung Stop Loss berbasis ATR14 serta target TP1 dan TP2 berbasis R."""
    min_stop_pct = float(strat_cfg.get("min_stop_pct", 0.8)) / 100.0
    max_stop_pct = float(strat_cfg.get("max_stop_pct", 5.5)) / 100.0
    atr_mult = float(strat_cfg.get("atr_stop_mult", 2.2))

    stop_dist = max(entry_ref * min_stop_pct, atr_val * atr_mult)
    if stop_dist > entry_ref * max_stop_pct:
        return None

    if side == "LONG":
        stop_price = entry_ref - stop_dist
        tp1_price = entry_ref + tp1_r * stop_dist
        tp2_price = entry_ref + tp2_r * stop_dist
    else:
        stop_price = entry_ref + stop_dist
        tp1_price = entry_ref - tp1_r * stop_dist
        tp2_price = entry_ref - tp2_r * stop_dist

    if stop_price <= 0:
        return None
    return stop_price, tp1_price, tp2_price


def _score_confluence(base, rvol_val, rsi_val, side, htf_bias):
    score = base
    if rvol_val >= 2.0:
        score += 10.0
    elif rvol_val >= 1.5:
        score += 5.0
    if (side == "LONG" and rsi_val <= 22.0) or (side == "SHORT" and rsi_val >= 78.0):
        score += 6.0
    if htf_bias == side:
        score += 7.0
    return round(min(100.0, score), 1)


def _check_climax_reversal(row, strat_cfg):
    rvol_min = float(strat_cfg.get("climax_rvol_min", 1.5))
    rsi_long = float(strat_cfg.get("climax_rsi_long", 26.0))
    rsi_short = float(strat_cfg.get("climax_rsi_short", 74.0))

    if row["rvol"] < rvol_min:
        return None, ""
    if row["close"] < row["bb_lower_climax"] and row["rsi14"] < rsi_long:
        return "LONG", f"Climax oversold BB2.5 (RSI {row['rsi14']:.1f}, RVOL {row['rvol']:.2f}x)"
    if row["close"] > row["bb_upper_climax"] and row["rsi14"] > rsi_short:
        return "SHORT", f"Climax overbought BB2.5 (RSI {row['rsi14']:.1f}, RVOL {row['rvol']:.2f}x)"
    return None, ""


def _check_range_snapback(row, strat_cfg):
    adx_max = float(strat_cfg.get("snapback_adx_max", 35.0))
    rsi_long = float(strat_cfg.get("snapback_rsi_long", 28.0))
    rsi_short = float(strat_cfg.get("snapback_rsi_short", 72.0))

    if row["adx14"] >= adx_max:
        return None, ""
    if row["close"] < row["bb_lower_snap"] and row["rsi14"] < rsi_long:
        return "LONG", f"Snapback BB2.2 bawah (RSI {row['rsi14']:.1f}, ADX {row['adx14']:.1f})"
    if row["close"] > row["bb_upper_snap"] and row["rsi14"] > rsi_short:
        return "SHORT", f"Snapback BB2.2 atas (RSI {row['rsi14']:.1f}, ADX {row['adx14']:.1f})"
    return None, ""


def evaluate_entry_bar(df_feat, idx, htf_bias, strat_cfg, exit_cfg):
    """Evaluasi satu candle 15m yang sudah tutup pada indeks `idx`."""
    if idx < 55 or idx >= len(df_feat):
        return None

    row = df_feat.iloc[idx]
    req_cols = (
        "ema9", "ema21", "rsi14", "atr14", "adx14", "rvol",
        "bb_upper_climax", "bb_lower_climax", "bb_upper_snap", "bb_lower_snap",
    )
    if any(pd.isna(row[c]) for c in req_cols):
        return None
    if row["atr14"] <= 0 or row["close"] <= 0:
        return None

    enabled = set(strat_cfg.get("enabled_setups", ["climax_reversal", "range_snapback"]))
    tp1_r = float(exit_cfg.get("partial_at_r", 1.2))
    tp2_climax = float(exit_cfg.get("take_profit_r", 2.5))
    tp2_snap = float(exit_cfg.get("snapback_tp_r", 2.0))

    candidates = [
        ("climax_reversal", 76.0, tp2_climax, _check_climax_reversal),
        ("range_snapback", 72.0, tp2_snap, _check_range_snapback),
    ]
    for setup_name, base_score, tp2_r, fn in candidates:
        if setup_name not in enabled:
            continue
        side, reason = fn(row, strat_cfg)
        if side is None:
            continue
        entry_ref = float(row["close"])
        levels = _build_levels(side, entry_ref, float(row["atr14"]), strat_cfg, tp1_r, tp2_r)
        if levels is None:
            continue
        stop_price, tp1_price, tp2_price = levels
        score = _score_confluence(base_score, float(row["rvol"]), float(row["rsi14"]), side, htf_bias)
        return {
            "side": side,
            "setup": setup_name,
            "score": score,
            "entry_ref": entry_ref,
            "stop_price": stop_price,
            "tp1_price": tp1_price,
            "tp2_price": tp2_price,
            "tp1_r": tp1_r,
            "tp2_r": tp2_r,
            "atr": float(row["atr14"]),
            "rvol": round(float(row["rvol"]), 2),
            "rsi": round(float(row["rsi14"]), 1),
            "adx": round(float(row["adx14"]), 1),
            "reason": reason,
        }
    return None


def inspect_entry_setups(df_feat, htf_diag, strat_cfg, exit_cfg):
    """Ringkas status semua setup 15m terkini untuk panel radar dashboard."""
    if df_feat is None or len(df_feat) < 56:
        return {"indicators": {}, "setups": [], "active_signal": None}

    idx = len(df_feat) - 1
    row = df_feat.iloc[idx]
    htf_bias = htf_diag.get("bias", "NEUTRAL")

    def _safe(val, digits=4):
        return round(float(val), digits) if pd.notna(val) else 0.0

    indicators = {
        "close": _safe(row["close"], 4),
        "ema9": _safe(row["ema9"], 4),
        "ema21": _safe(row["ema21"], 4),
        "rsi14": _safe(row["rsi14"], 1),
        "adx14": _safe(row["adx14"], 1),
        "rvol": _safe(row["rvol"], 2),
        "atr14": _safe(row["atr14"], 5),
    }

    enabled = set(strat_cfg.get("enabled_setups", ["climax_reversal", "range_snapback"]))
    setups = []
    for name, fn, idle_msg in [
        ("climax_reversal", _check_climax_reversal, "Menunggu klimaks BB2.5 + RVOL >= 1.5x"),
        ("range_snapback", _check_range_snapback, "Menunggu ekstrem BB2.2 + ADX < 35"),
    ]:
        if name not in enabled:
            setups.append({"name": name, "ready": False, "status": "Nonaktif"})
            continue
        side, reason = fn(row, strat_cfg)
        setups.append({
            "name": name,
            "ready": side is not None,
            "status": f"{side}: {reason}" if side else idle_msg,
        })

    active_sig = evaluate_entry_bar(df_feat, idx, htf_bias, strat_cfg, exit_cfg)
    return {
        "indicators": indicators,
        "setups": setups,
        "active_signal": active_sig,
    }


def build_signal_series(df_15m, df_1h, df_4h, strat_cfg, exit_cfg):
    """Bangun fitur 15m dan daftar sinyal per bar tanpa look-ahead bias untuk backtest."""
    feat = prepare_entry_features(df_15m, strat_cfg)
    h1, h4 = prepare_htf_features(df_1h, df_4h)

    m15_closed = pd.DataFrame({
        "bar_close": feat.index + pd.Timedelta(minutes=15),
        "orig_idx": feat.index,
    }).sort_values("bar_close")

    h1_closed = h1[["bias_1h", "adx14"]].copy()
    h1_closed["htf_close"] = h1_closed.index + pd.Timedelta(hours=1)
    h1_closed = h1_closed.rename(columns={"adx14": "adx_1h"}).sort_values("htf_close")

    h4_closed = h4[["bias_4h"]].copy()
    h4_closed["htf_close"] = h4_closed.index + pd.Timedelta(hours=4)
    h4_closed = h4_closed.sort_values("htf_close")

    merged = pd.merge_asof(m15_closed, h1_closed, left_on="bar_close", right_on="htf_close", direction="backward")
    merged = pd.merge_asof(merged, h4_closed, left_on="bar_close", right_on="htf_close", direction="backward")
    merged = merged.set_index("orig_idx").reindex(feat.index)

    signals = [None] * len(feat)
    bias_1h_arr = merged["bias_1h"].fillna("NEUTRAL").tolist()
    bias_4h_arr = merged["bias_4h"].fillna("NEUTRAL").tolist()
    adx_1h_arr = merged["adx_1h"].tolist()

    for i in range(55, len(feat) - 1):
        b1 = bias_1h_arr[i]
        b4 = bias_4h_arr[i]
        adx_1h = adx_1h_arr[i]
        if isinstance(adx_1h, float) and math.isnan(adx_1h):
            adx_1h = 0.0
        htf_bias = _combine_bias(b1, b4, adx_1h)
        signals[i] = evaluate_entry_bar(feat, i, htf_bias, strat_cfg, exit_cfg)

    return feat, signals
