# ASTERUSDT Scalping Compounding Bot (Binance USDT-M Futures)

Bot trading kuantitatif khusus **1 koin (`ASTERUSDT`)** menggunakan strategi **`15m` Exhaustion & Snapback** dengan konteks tren **`1h` / `4h`** dan manajemen ukuran posisi *compounding* dinamis (`2.5%` risiko ekuitas per trade, *drawdown throttle* `1.5%` saat DD >= `10%`, batas leverage maksimal `15x` **Isolated Margin**).

> **Catatan:** Seluruh kode, parameter strategi, dan hasil simulasi pada proyek ini dibuat untuk keperluan riset dan edukasi — **bukan saran keuangan**.

## Arsitektur Inti

- **`strategy.py`**: Sumber logika tunggal yang dipakai identik oleh backtest, live bot, dan dashboard. Mengevaluasi 2 setup pada candle `15m` yang sudah tutup dengan konteks `1h`/`4h`:
  - **`climax_reversal`**: Pembalikan ekstrem saat harga menembus `Bollinger(20, 2.5)`, `RSI(14)` jenuh (`< 26` / `> 74`), dan lonjakan volume `RVOL >= 1.5x` dengan target `+2.5R`.
  - **`range_snapback`**: Pantulan rata-rata saat harga menembus `Bollinger(20, 2.2)`, `RSI(14)` ekstrem (`< 28` / `> 72`), dan kondisi terukur `ADX(14) < 35` dengan target `+1.8R`.
- **`risk.py`**: Kalkulasi *compounding* berbasis jarak Stop Loss (`2.2 × ATR(14)`), pembulatan integer `qty_step = 1` dan `tick_size = 0.0001` sesuai spesifikasi `ASTERUSDT`, proteksi `stop_roe_pct <= 55%`, serta `RiskGuard` harian (`-4.0R`, maks 3x kalah beruntun, cooldown 3 bar pasca SL).
- **`backtest.py`**: Simulasi historis bebas *look-ahead bias* menggunakan arsip resmi `data.binance.vision`, lengkap dengan biaya taker `0.05%`, slippage `0.02%`, dan funding `0.01%` tiap 8 jam.
- **`live.py`**: Eksekutor Binance Futures Testnet yang memasang `STOP_MARKET` dan `TAKE_PROFIT_MARKET` (*bracket* target penuh tanpa pemotongan breakeven dini) melalui `/fapi/v1/algoOrder`, serta *time-stop* `48` bar (`12` jam) jika posisi stagnan.
- **`dashboard.py` & `web/`**: Panel pemantauan real-time berbasis *Server-Sent Events* (SSE) pada `http://127.0.0.1:8081`.

## Hasil Backtest Terverifikasi (`ASTERUSDT`, Modal Awal \$100)

| Periode | Trade | Win Rate | Profit Factor | Expectancy | Return Total | Ekuitas Akhir | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 2026 (`2026-01-01` s/d `2026-03-31`) | 65 | 41.54% | 1.24 | +0.139R | +17.78% | \$117.78 (`1.18x`) | 21.21% |
| OOS (`2026-02-01` s/d `2026-03-31`) | 36 | 52.78% | 1.83 | +0.452R | +40.52% | \$140.52 (`1.41x`) | 10.18% |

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

# 2. Jalankan backtest historis ASTERUSDT
python backtest.py --start 2026-01-01 --end 2026-03-31 --equity 100

# 3. Cek sinyal & risiko Testnet tanpa kirim order
python live.py --dry-run --once

# 4. Uji order nyata kecil di Testnet lalu tutup bersih
python live.py --verify-order

# 5. Jalankan bot live Testnet & dashboard (port 8081)
python live.py
python dashboard.py
```
