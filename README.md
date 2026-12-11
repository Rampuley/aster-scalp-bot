# ASTERUSDT Compounding Bot (Binance USDT-M Futures)

Bot trading kuantitatif khusus **1 koin (`ASTERUSDT`)** yang dirancang untuk modal kecil **\$10** dengan koridor margin **\$3–\$5 per entry** (`30%–50%` ekuitas, target `40%`) serta target pertumbuhan *compounding* **2x (\$20) hingga 4x (\$40)**. Strategi menggunakan timeframe **`1h`** yang disaring oleh struktur tren **`4h`** (`EMA20/EMA50` dan filter `ADX 4H`) tanpa *look-ahead bias*.

> **Catatan:** Seluruh kode, parameter strategi, dan hasil simulasi pada proyek ini dibuat untuk keperluan riset dan edukasi — **bukan saran keuangan**.

## Arsitektur Inti

- **`strategy.py`**: Sumber logika tunggal yang dipakai identik oleh backtest, live bot, dan dashboard. Mengevaluasi 3 setup pada candle `1h` yang sudah tutup:
  - **`climax_reversal`**: Pembalikan saat harga menyapu `Bollinger(20, 2.5)`, candle berbalik arah, `RSI(14)` ekstrem (`< 30` / `> 70`), dan `RVOL >= 1.5x` (dengan pelindung agar tidak melawan tren `4h` kuat `ADX > 32`), target `+2.2R`.
  - **`trend_dip_fade`**: Beli pantulan di `BB(20, 2.2)` bawah (`RSI < 35`) saat tren `4h` naik (`strict_4h == LONG`) atau jual di `BB(20, 2.2)` atas (`RSI > 65`) saat tren `4h` turun, dengan target dinamis menuju **`BB Mid` (`SMA20`)**.
  - **`liquidity_sweep`**: Sapuan likuiditas ekstrem `12-bar` yang segera direbut kembali searah tren `4h` (`EMA20/EMA50`), dengan target menuju **`BB Mid` (`SMA20`)**.
- **`risk.py`**: Koridor margin **`30%–50%`** ekuitas (`\$3–\$5` pada modal awal `\$10`, lalu ikut membesar proporsional saat saldo tumbuh ke `2x–4x`), risiko dasar `10.5%` per trade (turun otomatis ke `5.8%` saat *drawdown* >= `15%`), batas leverage maksimal **`15x` Isolated Margin**, proteksi `stop_roe_pct <= 55%`, dan `RiskGuard` harian (`-3.0R`, maks `2x` kalah beruntun, *cooldown* `2` bar pasca SL).
- **`backtest.py`**: Simulasi historis bebas *look-ahead bias* menggunakan arsip resmi `data.binance.vision`, lengkap dengan biaya taker `0.05%`, slippage `0.02%`, dan funding `0.01%` tiap 8 jam.
- **`live.py`**: Eksekutor Binance Futures Testnet yang memasang `STOP_MARKET` dan `TAKE_PROFIT_MARKET` melalui `/fapi/v1/algoOrder`, memperbarui target `BB Mid` tiap penutupan candle `1h`, dan memicu *time-stop* di `48` bar (`48` jam).
- **`dashboard.py` & `web/`**: Panel pemantauan real-time berbasis *Server-Sent Events* (SSE) pada `http://127.0.0.1:8081` dengan pelacak target `2x -> 4x` dan kisaran margin per entry.

## Hasil Backtest Terverifikasi (`ASTERUSDT`, Modal Awal \$10, Margin Awal \$3–\$5)

| Periode | Trade | Win Rate | Profit Factor | Expectancy | Return Total | Ekuitas Akhir | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| In-Sample (`2025-10-15` s/d `2026-05-31`) | 56 | 62.50% | 0.99 | +0.030R | -1.01% | \$9.90 (`0.99x`) | 34.11% |
| Out-of-Sample (`2026-06-01` s/d `2026-11-30`) | 38 | 81.58% | 5.34 | +0.394R | +279.16% | \$37.92 (`3.79x`) | 19.34% |
| Penuh 14 Bulan (`2025-10-15` s/d `2026-11-30`) | 94 | 70.21% | 1.87 | +0.177R | +193.21% | \$29.32 (`2.93x`) | 37.02% |

## Instalasi & Penggunaan

```powershell
cd c:\Antigravity-Workspace\aster-scalp-bot
pip install -r requirements.txt
Copy-Item .env.example .env
```

Isi `BINANCE_TESTNET_API_KEY` dan `BINANCE_TESTNET_API_SECRET` di `.env` (jika belum diisi, `live.py` juga dapat membaca `.env` milik `trading-bot-v2` secara otomatis).

### Perintah Utama

```powershell
# 1. Jalankan unit test
python -m unittest -v test_core

# 2. Jalankan backtest historis ASTERUSDT (modal awal $10)
python backtest.py --start 2025-10-15 --end 2026-11-30 --equity 10

# 3. Cek sinyal & risiko Testnet tanpa kirim order
python live.py --dry-run --once

# 4. Uji order nyata kecil di Testnet lalu tutup bersih
python live.py --verify-order

# 5. Jalankan bot live Testnet & dashboard (port 8081)
python live.py
python dashboard.py
```
