"""Unit test inti untuk mesin risiko, trailing stop, RiskGuard, dan anti look-ahead."""
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from data import resample_ohlcv
from risk import RiskGuard, calc_compounding_size, effective_risk_pct, update_chandelier_stop
from strategy import build_signal_series, evaluate_entry_bar, prepare_entry_features


SPEC_ASTER = {"qty_step": 1, "min_qty": 1, "min_notional": 5.0, "tick_size": 0.0001}
RISK_CFG = {
    "risk_per_trade_pct": 2.5,
    "dd_throttle_pct": 10.0,
    "throttled_risk_pct": 1.5,
    "max_leverage": 15,
    "max_stop_roe_pct": 55.0,
    "daily_loss_limit_r": 4.0,
    "max_consecutive_losses": 3,
    "cooldown_bars_after_sl": 3,
}


class TestRiskAndStrategy(unittest.TestCase):
    def test_compounding_size_integer_qty_and_leverage_cap(self):
        sizing = calc_compounding_size(100.0, 100.0, entry=0.4000, stop=0.3960, spec=SPEC_ASTER, risk_cfg=RISK_CFG)
        self.assertIsNotNone(sizing)
        self.assertIsInstance(sizing["qty"], int)
        self.assertGreaterEqual(sizing["qty"], 1)
        self.assertGreaterEqual(sizing["qty"] * 0.4000, 5.0)
        self.assertLessEqual(sizing["leverage"], 15)
        self.assertLessEqual(sizing["stop_roe_pct"], 55.5)
        self.assertEqual(sizing["risk_pct"], 2.5)

    def test_drawdown_throttle_reduces_risk(self):
        self.assertEqual(effective_risk_pct(100.0, 100.0, RISK_CFG), 2.5)
        self.assertEqual(effective_risk_pct(89.0, 100.0, RISK_CFG), 1.5)
        sizing = calc_compounding_size(89.0, 100.0, entry=0.4000, stop=0.3960, spec=SPEC_ASTER, risk_cfg=RISK_CFG)
        self.assertIsNotNone(sizing)
        self.assertEqual(sizing["risk_pct"], 1.5)

    def test_tiny_equity_below_min_notional_returns_none(self):
        sizing = calc_compounding_size(2.0, 2.0, entry=0.4000, stop=0.3960, spec=SPEC_ASTER, risk_cfg=RISK_CFG)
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

    def test_risk_guard_cooldown_losses_and_utc_reset(self):
        guard = RiskGuard(daily_loss_limit_r=4.0, max_consecutive_losses=3, cooldown_bars_after_sl=3)
        t0 = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)
        guard.record_trade(-1.0, t0, was_stop_loss=True)
        allowed, _ = guard.can_trade(t0)
        self.assertFalse(allowed)

        for m in (5, 10, 15):
            guard.tick_bar(t0 + timedelta(minutes=m))
        allowed, _ = guard.can_trade(t0 + timedelta(minutes=15))
        self.assertTrue(allowed)

        guard.record_trade(-1.5, t0 + timedelta(minutes=20), was_stop_loss=False)
        guard.record_trade(-1.6, t0 + timedelta(minutes=25), was_stop_loss=False)
        allowed, _ = guard.can_trade(t0 + timedelta(minutes=25))
        self.assertFalse(allowed)

        next_day = datetime(2026, 3, 2, 0, 5, tzinfo=timezone.utc)
        allowed, _ = guard.can_trade(next_day)
        self.assertTrue(allowed)

    def test_no_lookahead_in_htf_alignment(self):
        idx = pd.date_range("2026-01-01", periods=1200, freq="5min", tz="UTC")
        trend = np.linspace(0.35, 0.50, len(idx))
        df_5m = pd.DataFrame({
            "open": trend,
            "high": trend + 0.002,
            "low": trend - 0.002,
            "close": trend,
            "volume": np.full(len(idx), 10000.0),
        }, index=idx)

        df_5m_mut = df_5m.copy()
        # Ubah drastis candle paling akhir (belum selesai di masa lalu)
        df_5m_mut.iloc[-1, df_5m_mut.columns.get_loc("close")] = 0.05
        df_5m_mut.iloc[-1, df_5m_mut.columns.get_loc("low")] = 0.05

        strat_cfg = {
            "min_stop_pct": 0.8, "max_stop_pct": 5.5, "atr_stop_mult": 2.2,
            "bb_period": 20, "climax_bb_mult": 2.5, "climax_rsi_long": 26.0, "climax_rsi_short": 74.0,
            "climax_rvol_min": 1.5, "snapback_bb_mult": 2.2, "snapback_rsi_long": 28.0,
            "snapback_rsi_short": 72.0, "snapback_adx_max": 35.0,
            "enabled_setups": ["climax_reversal", "range_snapback"],
        }
        exit_cfg = {"partial_at_r": 1.2, "take_profit_r": 2.5, "snapback_tp_r": 2.0}

        df_15m = resample_ohlcv(df_5m, "15min")
        df_15m_mut = resample_ohlcv(df_5m_mut, "15min")
        _, sig_orig = build_signal_series(df_15m, resample_ohlcv(df_5m, "1h"), resample_ohlcv(df_5m, "4h"), strat_cfg, exit_cfg)
        _, sig_mut = build_signal_series(df_15m_mut, resample_ohlcv(df_5m_mut, "1h"), resample_ohlcv(df_5m_mut, "4h"), strat_cfg, exit_cfg)
        self.assertEqual(sig_orig[:-16], sig_mut[:-16])

    def test_climax_reversal_and_range_snapback_signals(self):
        idx = pd.date_range("2026-01-01", periods=80, freq="15min", tz="UTC")
        base = np.full(80, 0.5000) + np.sin(np.arange(80) * 0.3) * 0.002
        df = pd.DataFrame({
            "open": base,
            "high": base + 0.003,
            "low": base - 0.003,
            "close": base,
            "volume": np.full(80, 1000.0),
        }, index=idx)

        # Bar terakhir turun tajam dengan lonjakan volume -> climax_reversal LONG
        df_climax = df.copy()
        for k in range(70, 79):
            df_climax.iloc[k, df_climax.columns.get_loc("close")] = 0.495 - (k - 70) * 0.001
        df_climax.iloc[79, df_climax.columns.get_loc("close")] = 0.4600
        df_climax.iloc[79, df_climax.columns.get_loc("low")] = 0.4580
        df_climax.iloc[79, df_climax.columns.get_loc("volume")] = 4000.0

        strat_cfg = {
            "min_stop_pct": 0.8, "max_stop_pct": 8.0, "atr_stop_mult": 2.2,
            "bb_period": 20, "climax_bb_mult": 2.5, "climax_rsi_long": 26.0, "climax_rsi_short": 74.0,
            "climax_rvol_min": 1.5, "snapback_bb_mult": 2.2, "snapback_rsi_long": 28.0,
            "snapback_rsi_short": 72.0, "snapback_adx_max": 35.0,
            "enabled_setups": ["climax_reversal", "range_snapback"],
        }
        exit_cfg = {"partial_at_r": 1.2, "take_profit_r": 2.5, "snapback_tp_r": 2.0}

        feat_c = prepare_entry_features(df_climax, strat_cfg)
        sig_c = evaluate_entry_bar(feat_c, 79, "NEUTRAL", strat_cfg, exit_cfg)
        self.assertIsNotNone(sig_c)
        self.assertEqual(sig_c["setup"], "climax_reversal")
        self.assertEqual(sig_c["side"], "LONG")

        # Hanya aktifkan range_snapback dan pastikan sinyal SHORT terbentuk saat lonjakan atas tanpa RVOL tinggi
        df_snap = df.copy()
        for k in range(70, 79):
            df_snap.iloc[k, df_snap.columns.get_loc("close")] = 0.502 + (k - 70) * 0.0005
        df_snap.iloc[79, df_snap.columns.get_loc("close")] = 0.5280
        df_snap.iloc[79, df_snap.columns.get_loc("high")] = 0.5300
        strat_snap = dict(strat_cfg, enabled_setups=["range_snapback"], snapback_adx_max=60.0)
        feat_s = prepare_entry_features(df_snap, strat_snap)
        sig_s = evaluate_entry_bar(feat_s, 79, "NEUTRAL", strat_snap, exit_cfg)
        self.assertIsNotNone(sig_s)
        self.assertEqual(sig_s["setup"], "range_snapback")
        self.assertEqual(sig_s["side"], "SHORT")


if __name__ == "__main__":
    unittest.main()
