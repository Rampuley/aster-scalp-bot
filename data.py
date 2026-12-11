"""Pengunduh dan cache CSV data candle ASTERUSDT dari data.binance.vision."""
import io
import os
import zipfile
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

BASE_URL = "https://data.binance.vision/data/futures/um"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
COLUMNS = ["open_time", "open", "high", "low", "close", "volume"]


def _download_zip(url):
    """Unduh satu arsip zip CSV dari Binance Vision. Return DataFrame atau None jika 404."""
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(r.content))
    text = archive.read(archive.namelist()[0]).decode("utf-8")
    df = pd.read_csv(io.StringIO(text), header=None, usecols=range(6))
    df = df[df[0] != "open_time"]
    df.columns = COLUMNS
    return df.astype(float)


def _cached(path, url):
    """Ambil dari cache lokal jika ada, jika belum unduh lalu simpan secara atomik."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return pd.read_csv(path)
    df = _download_zip(url)
    if df is not None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    return df


def _month_data(symbol, interval, year, month):
    """Ambil data bulanan, atau gabungkan data harian jika arsip bulanan belum terbit."""
    folder = os.path.join(DATA_DIR, symbol, interval)
    ym = f"{year}-{month:02d}"
    monthly_url = f"{BASE_URL}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip"
    df = _cached(os.path.join(folder, f"{ym}.csv"), monthly_url)
    if df is not None:
        return df

    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    day = date(year, month, 1)
    frames = []
    while day.month == month and day <= yesterday:
        d = day.isoformat()
        daily_url = f"{BASE_URL}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{d}.zip"
        part = _cached(os.path.join(folder, "daily", f"{d}.csv"), daily_url)
        if part is not None:
            frames.append(part)
        day += timedelta(days=1)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def load_klines(symbol, interval, start, end):
    """Muat data OHLCV UTC untuk rentang tanggal [start, end] inklusif."""
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)

    frames = []
    year, month = start_ts.year, start_ts.month
    while (year, month) <= (end_ts.year, end_ts.month):
        df = _month_data(symbol, interval, year, month)
        if df is not None:
            frames.append(df)
        month += 1
        if month == 13:
            year, month = year + 1, 1

    if not frames:
        raise RuntimeError(f"Tidak ada data untuk {symbol} {interval} {start}..{end}")

    df = pd.concat(frames, ignore_index=True)
    df.loc[df["open_time"] > 1e14, "open_time"] = df["open_time"] / 1000.0
    df["time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    df = df.drop_duplicates("time").set_index("time").sort_index()
    df = df[["open", "high", "low", "close", "volume"]]
    return df[(df.index >= start_ts) & (df.index < end_ts)]


def resample_ohlcv(df_5m, rule):
    """Agregasi candle 5m ke timeframe lebih besar ('1h', '4h') dengan timestamp awal bar."""
    if df_5m is None or df_5m.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    res = df_5m.resample(rule, label="left", closed="left").agg(agg)
    return res.dropna(subset=["open", "high", "low", "close"])


def klines_from_binance_rest(raw_rows):
    """Konversi array klines REST API Binance menjadi DataFrame OHLCV ber-index waktu UTC."""
    if not raw_rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore",
    ]
    df = pd.DataFrame(raw_rows, columns=cols)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df["time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return df.drop_duplicates("time").set_index("time").sort_index()[["open", "high", "low", "close", "volume"]]
