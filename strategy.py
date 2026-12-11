"""Strategi scalping/intraday ASTERUSDT (1h Exhaustion, Dip-Fade & Sweep + filter 4h).

Dipakai secara identik oleh backtest.py, live.py, dan dashboard.py agar logika
simulasi historis dan eksekusi Binance Futures Testnet seragam 100%.
"""
import math

import pandas as pd

import indicators as ind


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
    h4["ema20"] = ind.ema(h4["close"], 20)
    h4["ema50"] = ind.ema(h4["close"], 50)
    h4["adx14"] = ind.adx(h4, 14)

    raw_4h = pd.Series("NEUTRAL", index=h4.index, dtype="object")
    raw_4h = raw_4h.where(~(h4["close"] > h4["ema50"]), "LONG").where(~(h4["close"] < h4["ema50"]), "SHORT")
    h4["raw_4h"] = raw_4h

    strict_4h = pd.Series("NEUTRAL", index=h4.index, dtype="object")
    long_4h = (h4["close"] > h4["ema50"]) & (h4["ema20"] >= h4["ema50"])
    short_4h = (h4["close"] < h4["ema50"]) & (h4["ema20"] <= h4["ema50"])
    strict_4h = strict_4h.where(~long_4h, "LONG").where(~short_4h, "SHORT")
    h4["strict_4h"] = strict_4h
    return h1, h4


def compute_htf_bias(df_1h, df_4h):
    """Evaluasi struktur tren HTF terkini dari bar 1h dan 4h terakhir yang sudah tutup."""
    if df_1h is None or df_4h is None or len(df_1h) < 55 or len(df_4h) < 55:
        return {
            "bias": "NEUTRAL",
            "strict_4h": "NEUTRAL",
            "raw_4h": "NEUTRAL",
            "bias_1h": "NEUTRAL",
            "bias_4h": "NEUTRAL",
            "adx_1h": 0.0,
            "adx_4h": 0.0,
            "ema20_1h": 0.0,
            "ema50_1h": 0.0,
            "ema50_4h": 0.0,
        }

    h1, h4 = prepare_htf_features(df_1h, df_4h)
    last_1h = h1.iloc[-1]
    last_4h = h4.iloc[-1]
    b1 = str(last_1h["bias_1h"])
    raw_4h = str(last_4h["raw_4h"])
    strict_4h = str(last_4h["strict_4h"])
    adx_1h = float(last_1h["adx14"]) if pd.notna(last_1h["adx14"]) else 0.0
    adx_4h = float(last_4h["adx14"]) if pd.notna(last_4h["adx14"]) else 0.0

    return {
        "bias": strict_4h,
        "strict_4h": strict_4h,
        "raw_4h": raw_4h,
        "bias_1h": b1,
        "bias_4h": strict_4h,
        "adx_1h": round(adx_1h, 2),
        "adx_4h": round(adx_4h, 2),
        "ema20_1h": round(float(last_1h["ema20"]), 6) if pd.notna(last_1h["ema20"]) else 0.0,
        "ema50_1h": round(float(last_1h["ema50"]), 6) if pd.notna(last_1h["ema50"]) else 0.0,
        "ema50_4h": round(float(last_4h["ema50"]), 6) if pd.notna(last_4h["ema50"]) else 0.0,
    }


def prepare_entry_features(df_1h, strat_cfg=None):
    """Tambahkan indikator Bollinger, RSI, ATR, ADX, RVOL, dan swing 12-bar pada candle 1h."""
    cfg = strat_cfg or {}
    bb_period = int(cfg.get("bb_period", 20))
    climax_mult = float(cfg.get("climax_bb_mult", 2.5))
    fade_mult = float(cfg.get("fade_bb_mult", 2.2))
    sweep_lb = int(cfg.get("sweep_lookback", 12))

    feat = df_1h.copy()
    feat["ema9"] = ind.ema(feat["close"], 9)
    feat["ema21"] = ind.ema(feat["close"], 21)
    feat["rsi14"] = ind.rsi(feat["close"], 14)
    feat["atr14"] = ind.atr(feat, 14)
    feat["adx14"] = ind.adx(feat, 14)
    feat["rvol"] = ind.rvol(feat["volume"], 20)
    feat["swing_low_12"] = feat["low"].rolling(sweep_lb, min_periods=sweep_lb).min()
    feat["swing_high_12"] = feat["high"].rolling(sweep_lb, min_periods=sweep_lb).max()

    mid, ub_c, lb_c = ind.bollinger(feat["close"], period=bb_period, mult=climax_mult)
    _, ub_f, lb_f = ind.bollinger(feat["close"], period=bb_period, mult=fade_mult)
    feat["bb_mid"] = mid
    feat["bb_upper_climax"] = ub_c
    feat["bb_lower_climax"] = lb_c
    feat["bb_upper_fade"] = ub_f
    feat["bb_lower_fade"] = lb_f
    return feat


def _parse_htf_info(htf_info):
    if isinstance(htf_info, dict):
        strict_4h = str(htf_info.get("strict_4h", htf_info.get("bias", "NEUTRAL")))
        raw_4h = str(htf_info.get("raw_4h", strict_4h))
        adx_4h = float(htf_info.get("adx_4h", 0.0) or 0.0)
        return strict_4h, raw_4h, adx_4h
    s = str(htf_info or "NEUTRAL")
    return s, s, 0.0


def _build_levels(side, entry_ref, atr_val, bb_mid, use_bb_mid_tp, strat_cfg, exit_cfg):
    min_stop_pct = float(strat_cfg.get("min_stop_pct", 1.8)) / 100.0
    max_stop_pct = float(strat_cfg.get("max_stop_pct", 8.5)) / 100.0
    atr_mult = float(strat_cfg.get("atr_stop_mult", 2.2))

    stop_dist = max(entry_ref * min_stop_pct, atr_val * atr_mult)
    if stop_dist > entry_ref * max_stop_pct:
        return None

    tp1_r = float(exit_cfg.get("partial_at_r", 1.2))
    tp2_r = float(exit_cfg.get("take_profit_r", 2.2))
    if side == "LONG":
        stop_price = entry_ref - stop_dist
        tp1_price = entry_ref + tp1_r * stop_dist
        tp2_price = float(bb_mid) if use_bb_mid_tp else (entry_ref + tp2_r * stop_dist)
    else:
        stop_price = entry_ref + stop_dist
        tp1_price = entry_ref - tp1_r * stop_dist
        tp2_price = float(bb_mid) if use_bb_mid_tp else (entry_ref - tp2_r * stop_dist)

    if stop_price <= 0 or tp2_price <= 0:
        return None
    return stop_price, tp1_price, tp2_price, tp1_r, tp2_r


def _score_confluence(base, rvol_val, rsi_val, side, strict_4h):
    score = base
    if rvol_val >= 2.0:
        score += 9.0
    elif rvol_val >= 1.5:
        score += 5.0
    if (side == "LONG" and rsi_val <= 26.0) or (side == "SHORT" and rsi_val >= 74.0):
        score += 6.0
    if strict_4h == side:
        score += 7.0
    return round(min(100.0, score), 1)


def _check_climax_reversal(row, raw_4h, adx_4h, strat_cfg):
    rvol_min = float(strat_cfg.get("climax_rvol_min", 1.5))
    rsi_long = float(strat_cfg.get("climax_rsi_long", 30.0))
    rsi_short = float(strat_cfg.get("climax_rsi_short", 70.0))
    max_against_adx = float(strat_cfg.get("climax_max_against_4h_adx", 32.0))

    if row["rvol"] < rvol_min:
        return None, ""
    if row["low"] < row["bb_lower_climax"] and row["close"] > row["open"] and row["rsi14"] < rsi_long:
        if raw_4h == "SHORT" and adx_4h > max_against_adx:
            return None, ""
        return "LONG", f"Climax BB2.5 bawah & reclaim (RSI {row['rsi14']:.1f}, RVOL {row['rvol']:.2f}x)"
    if row["high"] > row["bb_upper_climax"] and row["close"] < row["open"] and row["rsi14"] > rsi_short:
        if raw_4h == "LONG" and adx_4h > max_against_adx:
            return None, ""
        return "SHORT", f"Climax BB2.5 atas & reclaim (RSI {row['rsi14']:.1f}, RVOL {row['rvol']:.2f}x)"
    return None, ""


def _check_trend_dip_fade(row, strict_4h, strat_cfg):
    rsi_long = float(strat_cfg.get("fade_rsi_long", 35.0))
    rsi_short = float(strat_cfg.get("fade_rsi_short", 65.0))
    min_mid_frac = float(strat_cfg.get("min_mid_distance_pct", 0.4)) / 100.0

    if strict_4h == "LONG" and row["close"] < row["bb_lower_fade"] and row["rsi14"] < rsi_long:
        if row["bb_mid"] >= row["close"] * (1.0 + min_mid_frac):
            return "LONG", f"Dip fade searah 4H (RSI {row['rsi14']:.1f} -> BB Mid {row['bb_mid']:.4f})"
    if strict_4h == "SHORT" and row["close"] > row["bb_upper_fade"] and row["rsi14"] > rsi_short:
        if row["bb_mid"] <= row["close"] * (1.0 - min_mid_frac):
            return "SHORT", f"Rally fade searah 4H (RSI {row['rsi14']:.1f} -> BB Mid {row['bb_mid']:.4f})"
    return None, ""


def _check_liquidity_sweep(row, prev_row, strict_4h, strat_cfg):
    rsi_long = float(strat_cfg.get("sweep_rsi_long", 42.0))
    rsi_short = float(strat_cfg.get("sweep_rsi_short", 58.0))
    min_mid_frac = float(strat_cfg.get("min_mid_distance_pct", 0.4)) / 100.0

    if strict_4h == "LONG":
        prior_lo = prev_row["swing_low_12"]
        swept = row["low"] < prior_lo and row["close"] > prior_lo and row["close"] > row["open"]
        if swept and row["rsi14"] < rsi_long and row["bb_mid"] >= row["close"] * (1.0 + min_mid_frac):
            return "LONG", f"Sweep low {prior_lo:.4f} searah 4H (RSI {row['rsi14']:.1f})"
    if strict_4h == "SHORT":
        prior_hi = prev_row["swing_high_12"]
        swept = row["high"] > prior_hi and row["close"] < prior_hi and row["close"] < row["open"]
        if swept and row["rsi14"] > rsi_short and row["bb_mid"] <= row["close"] * (1.0 - min_mid_frac):
            return "SHORT", f"Sweep high {prior_hi:.4f} searah 4H (RSI {row['rsi14']:.1f})"
    return None, ""


def evaluate_entry_bar(df_feat, idx, htf_info, strat_cfg, exit_cfg):
    """Evaluasi satu candle 1h yang sudah tutup pada indeks `idx`."""
    if idx < 55 or idx >= len(df_feat):
        return None

    row = df_feat.iloc[idx]
    prev_row = df_feat.iloc[idx - 1]
    req_cols = (
        "ema9", "ema21", "rsi14", "atr14", "adx14", "rvol",
        "swing_low_12", "swing_high_12", "bb_mid",
        "bb_upper_climax", "bb_lower_climax", "bb_upper_fade", "bb_lower_fade",
    )
    if any(pd.isna(row[c]) or pd.isna(prev_row[c]) for c in req_cols):
        return None
    if row["atr14"] <= 0 or row["close"] <= 0:
        return None

    strict_4h, raw_4h, adx_4h = _parse_htf_info(htf_info)
    enabled = set(strat_cfg.get("enabled_setups", ["climax_reversal", "trend_dip_fade", "liquidity_sweep"]))

    checks = [
        ("climax_reversal", 76.0, False, lambda: _check_climax_reversal(row, raw_4h, adx_4h, strat_cfg)),
        ("trend_dip_fade", 74.0, True, lambda: _check_trend_dip_fade(row, strict_4h, strat_cfg)),
        ("liquidity_sweep", 72.0, True, lambda: _check_liquidity_sweep(row, prev_row, strict_4h, strat_cfg)),
    ]

    for setup_name, base_score, use_bb_mid_tp, check_fn in checks:
        if setup_name not in enabled:
            continue
        side, reason = check_fn()
        if side is None:
            continue
        entry_ref = float(row["close"])
        bb_mid = float(row["bb_mid"])
        levels = _build_levels(side, entry_ref, float(row["atr14"]), bb_mid, use_bb_mid_tp, strat_cfg, exit_cfg)
        if levels is None:
            continue
        stop_price, tp1_price, tp2_price, tp1_r, tp2_r = levels
        score = _score_confluence(base_score, float(row["rvol"]), float(row["rsi14"]), side, strict_4h)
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
            "use_bb_mid_tp": use_bb_mid_tp,
            "bb_mid": bb_mid,
            "atr": float(row["atr14"]),
            "rvol": round(float(row["rvol"]), 2),
            "rsi": round(float(row["rsi14"]), 1),
            "adx": round(float(row["adx14"]), 1),
            "reason": reason,
        }
    return None


def inspect_entry_setups(df_feat, htf_diag, strat_cfg, exit_cfg):
    """Ringkas status semua setup 1h terkini untuk panel radar dashboard."""
    if df_feat is None or len(df_feat) < 56:
        return {"indicators": {}, "setups": [], "active_signal": None}

    idx = len(df_feat) - 1
    row = df_feat.iloc[idx]
    prev_row = df_feat.iloc[idx - 1]
    strict_4h, raw_4h, adx_4h = _parse_htf_info(htf_diag)

    def _safe(val, digits=4):
        return round(float(val), digits) if pd.notna(val) else 0.0

    indicators = {
        "close": _safe(row["close"], 4),
        "ema9": _safe(row["ema9"], 4),
        "ema21": _safe(row["ema21"], 4),
        "bb_mid": _safe(row["bb_mid"], 4),
        "rsi14": _safe(row["rsi14"], 1),
        "adx14": _safe(row["adx14"], 1),
        "rvol": _safe(row["rvol"], 2),
        "atr14": _safe(row["atr14"], 5),
    }

    enabled = set(strat_cfg.get("enabled_setups", ["climax_reversal", "trend_dip_fade", "liquidity_sweep"]))
    checks = [
        ("climax_reversal", lambda: _check_climax_reversal(row, raw_4h, adx_4h, strat_cfg),
         "Menunggu klimaks BB2.5 + RVOL >= 1.5x"),
        ("trend_dip_fade", lambda: _check_trend_dip_fade(row, strict_4h, strat_cfg),
         f"Siaga {strict_4h} (BB2.2 + RSI)" if strict_4h in ("LONG", "SHORT") else "Menunggu tren 4H EMA20/50"),
        ("liquidity_sweep", lambda: _check_liquidity_sweep(row, prev_row, strict_4h, strat_cfg),
         f"Siaga sweep 12-bar ({strict_4h})" if strict_4h in ("LONG", "SHORT") else "Menunggu tren 4H EMA20/50"),
    ]
    setups = []
    for name, fn, idle_msg in checks:
        if name not in enabled:
            setups.append({"name": name, "ready": False, "status": "Nonaktif"})
            continue
        side, reason = fn()
        setups.append({
            "name": name,
            "ready": side is not None,
            "status": f"{side}: {reason}" if side else idle_msg,
        })

    active_sig = evaluate_entry_bar(df_feat, idx, htf_diag, strat_cfg, exit_cfg)
    return {
        "indicators": indicators,
        "setups": setups,
        "active_signal": active_sig,
    }


def build_signal_series(df_1h, df_4h, strat_cfg, exit_cfg):
    """Bangun fitur 1h dan daftar sinyal per bar tanpa look-ahead bias untuk backtest."""
    feat = prepare_entry_features(df_1h, strat_cfg)
    _, h4 = prepare_htf_features(df_1h, df_4h)

    h1_closed = pd.DataFrame({
        "bar_close": feat.index + pd.Timedelta(hours=1),
        "orig_idx": feat.index,
    }).sort_values("bar_close")

    h4_closed = h4[["strict_4h", "raw_4h", "adx14"]].copy()
    h4_closed["htf_close"] = h4_closed.index + pd.Timedelta(hours=4)
    h4_closed = h4_closed.rename(columns={"adx14": "adx_4h"}).sort_values("htf_close")

    merged = pd.merge_asof(h1_closed, h4_closed, left_on="bar_close", right_on="htf_close", direction="backward")
    merged = merged.set_index("orig_idx").reindex(feat.index)

    signals = [None] * len(feat)
    strict_arr = merged["strict_4h"].fillna("NEUTRAL").tolist()
    raw_arr = merged["raw_4h"].fillna("NEUTRAL").tolist()
    adx4_arr = merged["adx_4h"].tolist()

    for i in range(55, len(feat) - 1):
        a4 = adx4_arr[i]
        if isinstance(a4, float) and math.isnan(a4):
            a4 = 0.0
        htf_info = {
            "strict_4h": strict_arr[i],
            "raw_4h": raw_arr[i],
            "adx_4h": a4,
        }
        signals[i] = evaluate_entry_bar(feat, i, htf_info, strat_cfg, exit_cfg)

    return feat, signals
