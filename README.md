# ASTERUSDT + XAUUSDT Hybrid Compounding Bot (Binance USDT-M Futures)

Bot trading kuantitatif multi-aset (**`ASTERUSDT` & `XAUUSDT`**) untuk modal kecil **\$10** dengan koridor margin **`25%–50%` ekuitas** (`\$2.5–\$5` pada modal `\$10`) dan target *compounding* **`2x–4x`**. Setiap aset memakai profil strategi yang disesuaikan dengan karakter pasarnya:

- **`ASTERUSDT` (`profile: hybrid_aster`, Leverage `1x–15x` Isolated):** Menggabungkan **Fast Scalp `15m`** (`climax_15m` dan `trend_rsi7_15m`, target `+1.8R`) dengan **Sniper `1h`** (`climax_reversal`, `trend_dip_fade`, `liquidity_sweep`) berfilter struktur `4h`.
- **`XAUUSDT` (`profile: gold_breakout`, Leverage minimal `15x–25x` Isolated):** Strategi tren khusus emas **`donchian_gold`** (`1h` breakout Donchian 30 searah `EMA50` + `ADX` menanjak + `RVOL >= 1.2x`, SL `max(0.6%, 2.0 × ATR)`, target `+3.0R`).

> **Catatan:** Seluruh kode, parameter strategi, dan hasil simulasi pada proyek ini dibuat untuk keperluan riset dan edukasi — **bukan saran keuangan**.

## Hasil Backtest Terverifikasi (`2026-06-01` s/d `2026-11-30`, Modal Awal \$10)

| Metrik | Gabungan (`ASTERUSDT + XAUUSDT`) | `ASTERUSDT` (Hybrid `15m+1h`) | `XAUUSDT` (`donchian_gold`, `15x–25x`) |
|---|---:|---:|---:|
| Total Trade (6 bulan) | **165** (`~27.5`/bln) | 67 (`~11.2`/bln) | 98 (`~16.3`/bln) |
| Win Rate | **50.30%** | 67.2% | 38.8% |
| Net PnL / Ekuitas | **\$28.32 (`2.83x` / `+183.23%`)** | +\$11.67 | +\$6.65 |
| Profit Factor / Exp | **1.40 / `+0.154R`** | — | — |
| Max Drawdown | **63.49%** | — | — |

## Instalasi & Penggunaan

```powershell
cd c:\Antigravity-Workspace\aster-scalp-bot
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Perintah Utama

```powershell
# 1. Jalankan unit test (9 test)
python -m unittest -v test_core

# 2. Jalankan backtest gabungan ASTERUSDT + XAUUSDT (modal awal $10)
python backtest.py --start 2026-06-01 --end 2026-11-30 --equity 10

# 3. Cek sinyal & risiko Testnet kedua aset tanpa kirim order
python live.py --dry-run --once

# 4. Uji order nyata kecil di Testnet (ASTERUSDT atau XAUUSDT)
python live.py --verify-order XAUUSDT

# 5. Jalankan bot live Testnet & dashboard (port 8081)
python live.py
python dashboard.py
```
