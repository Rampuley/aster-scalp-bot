"""Unit test inti untuk koridor margin $3-$5, risiko, RiskGuard, dan strategi 1h."""
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from data import resample_ohlcv
from risk import RiskGuard, calc_compounding_size, effective_risk_pct, update_chandelier_stop
from strategy import (
    build_signal_series,
    evaluate_15m_bar,
    evaluate_entry_bar,
    prepare_15m_features,
    prepare_entry_features,
)


SPEC_ASTER = {"qty_step": 1, "min_qty": 1, "min_notional": 5.0, "tick_size": 0.0001, "min_leverage": 1, "max_leverage": 15}
SPEC_XAU = {
    "qty_step": 0.001, "min_qty": 0.001, "min_notional": 5.0, "tick_size": 0.01,
    "min_leverage": 15, "max_leverage": 25, "min_stop_pct_15m": 0.25, "min_stop_pct_1h": 0.45, "max_stop_pct": 3.0,
}
RISK_CFG = {
    "risk_per_trade_pct": 10.5,
    "dd_throttle_pct": 15.0,
    "throttled_risk_pct": 5.8,
    "min_margin_pct": 30.0,
    "target_margin_pct": 40.0,
    "max_margin_pct": 50.0,
    "max_leverage": 15,
    "max_stop_roe_pct": 55.0,
    "daily_loss_limit_r": 3.0,
    "max_consecutive_losses": 2,
    "cooldown_bars_after_sl": 2,
}
STRAT_CFG = {
    "min_stop_pct": 1.8,
    "max_stop_pct": 8.5,
    "atr_stop_mult": 2.2,
    "bb_period": 20,
    "climax_bb_mult": 2.5,
    "climax_rsi_long": 30.0,
    "climax_rsi_short": 70.0,
    "climax_rvol_min": 1.5,
    "climax_max_against_4h_adx": 32.0,
    "fade_bb_mult": 2.2,
    "fade_rsi_long": 35.0,
    "fade_rsi_short": 65.0,
    "sweep_lookback": 12,
    "sweep_rsi_long": 42.0,
    "sweep_rsi_short": 58.0,
    "min_mid_distance_pct": 0.4,
    "enabled_setups": ["climax_reversal", "trend_dip_fade", "liquidity_sweep"],
}
EXIT_CFG = {"partial_at_r": 1.2, "take_profit_r": 2.2}


class TestRiskAndStrategy(unittest.TestCase):
    def test_ten_dollar_margin_corridor_and_scaling(self):
        # Modal $10 -> margin harus di koridor $3.00 - $5.05
        s10 = calc_compounding_size(10.0, 10.0, entry=0.4000, stop=0.3910, spec=SPEC_ASTER, risk_cfg=RISK_CFG)
        self.assertIsNotNone(s10)
        self.assertIsInstance(s10["qty"], int)
        self.assertGreaterEqual(s10["qty"], 1)
        self.assertGreaterEqual(s10["notional"], 5.0)
        self.assertLessEqual(s10["leverage"], 15)
        self.assertLessEqual(s10["stop_roe_pct"], 55.5)
        self.assertGreaterEqual(s10["margin_used"], 3.00)
        self.assertLessEqual(s10["margin_used"], 5.05)

        # Modal tumbuh 2x ($20) -> margin ikut compounding ke koridor $6.00 - $10.10
        s20 = calc_compounding_size(20.0, 20.0, entry=0.4000, stop=0.3910, spec=SPEC_ASTER, risk_cfg=RISK_CFG)
        self.assertIsNotNone(s20)
        self.assertGreaterEqual(s20["margin_used"], 6.00)
        self.assertLessEqual(s20["margin_used"], 10.10)

    def test_drawdown_throttle_reduces_risk(self):
        self.assertEqual(effective_risk_pct(10.0, 10.0, RISK_CFG), 10.5)
        self.assertEqual(effective_risk_pct(8.4, 10.0, RISK_CFG), 5.8)
        sizing = calc_compounding_size(8.4, 10.0, entry=0.4000, stop=0.3910, spec=SPEC_ASTER, risk_cfg=RISK_CFG)
        self.assertIsNotNone(sizing)
        self.assertEqual(sizing["risk_pct"], 5.8)

    def test_tiny_equity_below_min_notional_returns_none(self):
        sizing = calc_compounding_size(1.0, 1.0, entry=0.4000, stop=0.3910, spec=SPEC_ASTER, risk_cfg=RISK_CFG)
        self.assertIsNone(sizing)

    def test_chandelier_ratchets_only_in_profit_direction(self):
        sl_long = update_chandelier_stop("LONG", 0.3900, highest_high=0.4100, lowest_low=0.3950, atr_val=0.0020, mult=2.2)
        self.assertAlmostEqual(sl_long, 0.4100 - 0.0044, places=5)
        sl_long_worse = update_chandelier_stop("LONG", sl_long, highest_high=0.4000, lowest_low=0.3950, atr_val=0.0020, mult=2.2)
        self.assertEqual(sl_long_worse, sl_long)

        sl_short = update_chandelier_stop("SHORT", 0.4100, highest_high=0.4050, lowest_low=0.3900, atr_val=0.0020, mult=2.2)
        self.assertAlmostEqual(sl_short, 0.3900 + 0.0044, places=5)
        sl_short_worse = update_chandelier_stop("SHORT", sl_short, highest_high=0.4050, lowest_low=0.4000, atr_val=0.0020, mult=2.2)
        self.assertEqual(sl_short_worse, sl_short)

    def test_risk_guard_two_loss_circuit_breaker_and_utc_reset(self):
        guard = RiskGuard(daily_loss_limit_r=3.0, max_consecutive_losses=2, cooldown_bars_after_sl=2)
        t0 = datetime(2026, 8, 1, 10, 0, tzinfo=timezone.utc)
        guard.record_trade(-1.0, t0, was_stop_loss=True)
        allowed, _ = guard.can_trade(t0)
        self.assertFalse(allowed)

        guard.tick_bar(t0 + timedelta(hours=1))
        guard.tick_bar(t0 + timedelta(hours=2))
        allowed, _ = guard.can_trade(t0 + timedelta(hours=2))
        self.assertTrue(allowed)

        guard.record_trade(-1.0, t0 + timedelta(hours=3), was_stop_loss=False)
        allowed, _ = guard.can_trade(t0 + timedelta(hours=3))
        self.assertFalse(allowed)

        next_day = datetime(2026, 8, 2, 0, 5, tzinfo=timezone.utc)
        allowed, _ = guard.can_trade(next_day)
        self.assertTrue(allowed)

    def test_no_lookahead_in_1h_4h_alignment(self):
        idx = pd.date_range("2026-01-01", periods=400, freq="1h", tz="UTC")
        trend = np.linspace(0.40, 0.70, len(idx))
        df_1h = pd.DataFrame({
            "open": trend,
            "high": trend + 0.005,
            "low": trend - 0.005,
            "close": trend,
            "volume": np.full(len(idx), 10000.0),
        }, index=idx)

        df_1h_mut = df_1h.copy()
        df_1h_mut.iloc[-1, df_1h_mut.columns.get_loc("close")] = 0.10
        df_1h_mut.iloc[-1, df_1h_mut.columns.get_loc("low")] = 0.10

        _, sig_orig = build_signal_series(df_1h, resample_ohlcv(df_1h, "4h"), STRAT_CFG, EXIT_CFG)
        _, sig_mut = build_signal_series(df_1h_mut, resample_ohlcv(df_1h_mut, "4h"), STRAT_CFG, EXIT_CFG)
        self.assertEqual(sig_orig[:-5], sig_mut[:-5])

    def test_climax_reversal_and_trend_dip_fade_signals(self):
        idx = pd.date_range("2026-01-01", periods=80, freq="1h", tz="UTC")
        base = np.full(80, 0.5000) + np.sin(np.arange(80) * 0.3) * 0.003
        df = pd.DataFrame({
            "open": base,
            "high": base + 0.005,
            "low": base - 0.005,
            "close": base,
            "volume": np.full(80, 1000.0),
        }, index=idx)

        # Climax reversal LONG: sweep BB2.5 bawah + close > open + RSI < 30 + RVOL >= 1.5
        df_clim = df.copy()
        for k in range(70, 79):
            df_clim.iloc[k, df_clim.columns.get_loc("close")] = 0.494 - (k - 70) * 0.002
            df_clim.iloc[k, df_clim.columns.get_loc("open")] = 0.495 - (k - 70) * 0.002
        df_clim.iloc[79, df_clim.columns.get_loc("open")] = 0.4560
        df_clim.iloc[79, df_clim.columns.get_loc("low")] = 0.4510
        df_clim.iloc[79, df_clim.columns.get_loc("close")] = 0.4590
        df_clim.iloc[79, df_clim.columns.get_loc("volume")] = 4500.0

        feat_c = prepare_entry_features(df_clim, STRAT_CFG)
        sig_c = evaluate_entry_bar(feat_c, 79, {"strict_4h": "NEUTRAL", "raw_4h": "NEUTRAL", "adx_4h": 15.0}, STRAT_CFG, EXIT_CFG)
        self.assertIsNotNone(sig_c)
        self.assertEqual(sig_c["setup"], "climax_reversal")
        self.assertEqual(sig_c["side"], "LONG")
        self.assertFalse(sig_c["use_bb_mid_tp"])

        # Trend dip fade LONG searah 4H -> target BB Mid
        strat_fade = dict(STRAT_CFG, enabled_setups=["trend_dip_fade"])
        df_fade = df.copy()
        for k in range(72, 79):
            df_fade.iloc[k, df_fade.columns.get_loc("close")] = 0.495 - (k - 72) * 0.002
        df_fade.iloc[79, df_fade.columns.get_loc("close")] = 0.4600
        df_fade.iloc[79, df_fade.columns.get_loc("low")] = 0.4590
        feat_f = prepare_entry_features(df_fade, strat_fade)
        sig_f = evaluate_entry_bar(feat_f, 79, {"strict_4h": "LONG", "raw_4h": "LONG", "adx_4h": 25.0}, strat_fade, EXIT_CFG)
        self.assertIsNotNone(sig_f)
        self.assertEqual(sig_f["setup"], "trend_dip_fade")
        self.assertEqual(sig_f["side"], "LONG")
        self.assertTrue(sig_f["use_bb_mid_tp"])

    def test_xau_enforces_min_leverage_15x(self):
        # XAU @ 3660 dengan jarak SL 0.5% ($18.30) dan ekuitas $10 -> leverage wajib >= 15x
        sz = calc_compounding_size(10.0, 10.0, entry=3660.0, stop=3641.7, spec=SPEC_XAU, risk_cfg=RISK_CFG)
        self.assertIsNotNone(sz)
        self.assertGreaterEqual(sz["leverage"], 15)
        self.assertLessEqual(sz["leverage"], 25)
        self.assertGreaterEqual(sz["notional"], 5.0)
        self.assertLessEqual(sz["stop_roe_pct"], 55.5)

    def test_15m_trend_rsi7_signal(self):
        idx = pd.date_range("2026-06-01", periods=60, freq="15min", tz="UTC")
        base = np.full(60, 3660.0)
        df = pd.DataFrame({
            "open": base, "high": base + 3.0, "low": base - 3.0, "close": base,
            "volume": np.full(60, 500.0),
        }, index=idx)
        for k in range(52, 59):
            df.iloc[k, df.columns.get_loc("close")] = 3658.0 - (k - 52) * 3.0
            df.iloc[k, df.columns.get_loc("open")] = 3659.0 - (k - 52) * 3.0
        df.iloc[59, df.columns.get_loc("open")] = 3634.0
        df.iloc[59, df.columns.get_loc("close")] = 3636.0
        df.iloc[59, df.columns.get_loc("low")] = 3632.0

        strat_15 = dict(STRAT_CFG, enabled_15m_setups=["trend_rsi7_15m"], rsi7_15m_long=25.0)
        feat = prepare_15m_features(df, strat_15)
        sig = evaluate_15m_bar(feat, 59, {"strict_4h": "LONG", "raw_4h": "LONG", "bias_1h": "LONG", "adx_4h": 20.0}, strat_15, EXIT_CFG, sym_spec=SPEC_XAU)
        self.assertIsNotNone(sig)
        self.assertEqual(sig["tf"], "15m")
        self.assertEqual(sig["setup"], "trend_rsi7_15m")
        self.assertEqual(sig["side"], "LONG")


if __name__ == "__main__":
    unittest.main()
