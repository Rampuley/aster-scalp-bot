"""Mesin manajemen risiko & compounding dinamis untuk ASTERUSDT."""
import math
from datetime import datetime, timezone


def floor_to_step(value, step):
    """Bulatkan nilai ke bawah sesuai kelipatan step bursa."""
    if step <= 0:
        return value
    return math.floor(value / step + 1e-9) * step


def round_to_tick(price, tick):
    """Bulatkan harga ke kelipatan tickSize agar diterima Binance API."""
    if tick <= 0:
        return price
    decimals = max(0, -int(math.floor(math.log10(tick))))
    return round(round(price / tick) * tick, decimals)


def effective_risk_pct(equity, peak_equity, risk_cfg):
    """Hitung persentase risiko efektif dengan drawdown throttle otomatis."""
    base_risk = float(risk_cfg.get("risk_per_trade_pct", 10.5))
    throttled_risk = float(risk_cfg.get("throttled_risk_pct", 5.8))
    dd_limit = float(risk_cfg.get("dd_throttle_pct", 15.0))

    if peak_equity > 0 and equity < peak_equity:
        dd_pct = ((peak_equity - equity) / peak_equity) * 100.0
        if dd_pct >= dd_limit:
            return throttled_risk
    return base_risk


def calc_compounding_size(equity, peak_equity, entry, stop, spec, risk_cfg):
    """Hitung ukuran posisi berbasis risiko compounding dengan batas min/max leverage per simbol."""
    stop_dist = abs(entry - stop)
    if equity <= 0 or entry <= 0 or stop_dist <= 0:
        return None

    qty_step = float(spec.get("qty_step", 1))
    min_qty = float(spec.get("min_qty", 1))
    min_notional = float(spec.get("min_notional", 5.0))
    min_leverage = int(spec.get("min_leverage", risk_cfg.get("min_leverage", 1)))
    max_leverage = int(spec.get("max_leverage", risk_cfg.get("max_leverage", 15)))
    max_stop_roe_pct = float(risk_cfg.get("max_stop_roe_pct", 55.0))

    min_margin_pct = float(risk_cfg.get("min_margin_pct", 25.0))
    target_margin_pct = float(risk_cfg.get("target_margin_pct", 38.0))
    max_margin_pct = float(risk_cfg.get("max_margin_pct", 50.0))

    min_m = equity * (min_margin_pct / 100.0)
    target_m = equity * (target_margin_pct / 100.0)
    max_m = equity * (max_margin_pct / 100.0)

    risk_pct = effective_risk_pct(equity, peak_equity, risk_cfg)
    risk_usdt = equity * (risk_pct / 100.0)

    stop_pct = stop_dist / entry
    safe_max_lev = int(math.floor(max_stop_roe_pct / max(stop_pct * 100.0, 0.05)))
    safe_max_lev = min(max_leverage, safe_max_lev)
    if safe_max_lev < min_leverage:
        return None

    capped_qty = min(risk_usdt / stop_dist, (max_m * safe_max_lev) / entry)
    qty = floor_to_step(capped_qty, qty_step)
    if qty_step >= 1:
        qty = int(round(qty))
    else:
        qty = round(qty, 8)

    notional = qty * entry
    if qty < min_qty or notional < min_notional:
        return None

    lo_lev = max(min_leverage, int(math.ceil(notional / max_m)))
    hi_lev = min(safe_max_lev, max(lo_lev, int(math.floor(notional / max(min_m, 0.01)))))
    if lo_lev > safe_max_lev:
        return None

    leverage = min(range(lo_lev, hi_lev + 1), key=lambda lv: abs((notional / lv) - target_m))
    margin_used = notional / leverage
    actual_risk_usdt = qty * stop_dist
    stop_roe_pct = (actual_risk_usdt / margin_used) * 100.0 if margin_used > 0 else 0.0

    if margin_used > max_m * 1.02 or stop_roe_pct > max_stop_roe_pct + 0.5:
        return None

    return {
        "qty": qty,
        "leverage": leverage,
        "margin_used": round(margin_used, 4),
        "notional": round(notional, 4),
        "risk_usdt": round(actual_risk_usdt, 4),
        "risk_pct": round(risk_pct, 2),
        "stop_roe_pct": round(stop_roe_pct, 1),
    }


def calc_roe_pct(entry, current_price, qty, side, leverage):
    """Hitung persentase ROE terhadap margin awal."""
    if entry <= 0 or qty <= 0 or leverage <= 0:
        return 0.0
    margin = (entry * qty) / leverage
    if margin <= 0:
        return 0.0
    diff = (current_price - entry) if side == "LONG" else (entry - current_price)
    return (diff * qty / margin) * 100.0


def update_chandelier_stop(side, current_stop, highest_high, lowest_low, atr_val, mult):
    """Geser Stop Loss searah profit (ratchet) menggunakan Chandelier Trailing Stop."""
    if atr_val <= 0 or mult <= 0:
        return current_stop
    if side == "LONG":
        candidate = highest_high - (mult * atr_val)
        return max(current_stop, candidate)
    candidate = lowest_low + (mult * atr_val)
    return min(current_stop, candidate)


class RiskGuard:
    """Rem darurat harian: batas rugi R harian, kalah beruntun, dan cooldown pasca SL."""

    def __init__(self, daily_loss_limit_r=4.0, max_consecutive_losses=3, cooldown_bars_after_sl=3):
        self.daily_loss_limit_r = float(daily_loss_limit_r)
        self.max_consecutive_losses = int(max_consecutive_losses)
        self.cooldown_bars_after_sl = int(cooldown_bars_after_sl)
        self.day = None
        self.daily_r = 0.0
        self.consecutive_losses = 0
        self.cooldown_remaining = 0

    def _roll_day(self, ts_utc):
        day_str = ts_utc.astimezone(timezone.utc).strftime("%Y-%m-%d")
        if self.day != day_str:
            self.day = day_str
            self.daily_r = 0.0
            self.consecutive_losses = 0

    def tick_bar(self, ts_utc):
        """Dipanggil setiap pergantian bar 5m untuk memperbarui hari UTC dan cooldown."""
        self._roll_day(ts_utc)
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

    def can_trade(self, ts_utc):
        """Return (boleh_trading: bool, alasan_jika_diblokir: str)."""
        self._roll_day(ts_utc)
        if self.daily_r <= -self.daily_loss_limit_r:
            return False, f"Batas rugi harian tercapai ({self.daily_r:.2f}R <= -{self.daily_loss_limit_r:.1f}R)"
        if self.consecutive_losses >= self.max_consecutive_losses:
            return False, f"Kalah beruntun {self.consecutive_losses}x (istirahat hingga pergantian hari UTC)"
        if self.cooldown_remaining > 0:
            return False, f"Cooldown pasca SL ({self.cooldown_remaining} bar lagi)"
        return True, "OK"

    def record_trade(self, r_multiple, ts_utc, was_stop_loss=False):
        """Catat hasil trade (dalam satuan R) ke statistik harian."""
        self._roll_day(ts_utc)
        self.daily_r += float(r_multiple)
        if r_multiple < 0:
            self.consecutive_losses += 1
            if was_stop_loss and self.cooldown_bars_after_sl > 0:
                self.cooldown_remaining = self.cooldown_bars_after_sl
        elif r_multiple > 0:
            self.consecutive_losses = 0

    def to_dict(self):
        return {
            "day": self.day,
            "daily_r": round(self.daily_r, 4),
            "consecutive_losses": self.consecutive_losses,
            "cooldown_remaining": self.cooldown_remaining,
        }

    @classmethod
    def from_dict(cls, data, risk_cfg):
        guard = cls(
            daily_loss_limit_r=risk_cfg.get("daily_loss_limit_r", 4.0),
            max_consecutive_losses=risk_cfg.get("max_consecutive_losses", 3),
            cooldown_bars_after_sl=risk_cfg.get("cooldown_bars_after_sl", 3),
        )
        if isinstance(data, dict):
            guard.day = data.get("day")
            guard.daily_r = float(data.get("daily_r", 0.0))
            guard.consecutive_losses = int(data.get("consecutive_losses", 0))
            guard.cooldown_remaining = int(data.get("cooldown_remaining", 0))
        return guard
