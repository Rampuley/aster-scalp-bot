"""Indikator teknikal untuk scalping ASTERUSDT berbasis pandas."""
import pandas as pd


def ema(series, period):
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def wilder(series, period):
    """Rata-rata eksponensial ala Wilder (RSI, ATR, ADX)."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(close, period=14):
    """Relative Strength Index (Wilder)."""
    change = close.diff()
    gain = wilder(change.clip(lower=0.0), period)
    loss = wilder(-change.clip(upper=0.0), period)
    rs = gain / loss.replace(0.0, float("nan"))
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(100.0).where(loss > 0, 100.0).where(gain + loss > 0, 50.0)


def true_range(df):
    """True Range per candle."""
    prev_close = df["close"].shift(1)
    return pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)


def atr(df, period=14):
    """Average True Range (Wilder)."""
    return wilder(true_range(df), period)


def adx(df, period=14):
    """Average Directional Index (Wilder)."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = wilder(true_range(df), period)
    plus_di = 100.0 * wilder(plus_dm, period) / tr.replace(0.0, float("nan"))
    minus_di = 100.0 * wilder(minus_dm, period) / tr.replace(0.0, float("nan"))
    di_sum = (plus_di + minus_di).replace(0.0, float("nan"))
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    return wilder(dx, period)


def bollinger(close, period=20, mult=2.0):
    """Bollinger Bands (mid, upper, lower) dengan ddof=0."""
    mid = close.rolling(period, min_periods=period).mean()
    sd = close.rolling(period, min_periods=period).std(ddof=0)
    return mid, mid + mult * sd, mid - mult * sd


def rvol(volume, period=20):
    """Relative Volume: volume candle saat ini dibagi rata-rata N candle sebelumnya."""
    avg_vol = volume.rolling(period, min_periods=period).mean()
    return volume / avg_vol.replace(0.0, float("nan"))


def donchian(df, period=20):
    """Kanal Donchian (upper high, lower low) berbasis N candle."""
    upper = df["high"].rolling(period, min_periods=period).max()
    lower = df["low"].rolling(period, min_periods=period).min()
    return upper, lower
