# UMBL-RS: Market Top (1–4W Ahead) & Early Bottom (`< +3%`) Timing Engine

A strictly causal, zero-lookahead quantitative research and live-signal framework combining the **UMB-L-DC v2.0** regime architecture (**Model U**, **Model M**, **Model B**, **Model L**, and **Dead-Cat Bounce Gate**) with the **Red Swan (`RED WARN`) 1–4 Week Leading Fragility Model** across **`QQQ`**, **`SPY`**, **`^GSPC` (SPX)**, **`NQ=F` (MNQ Futures)**, and single-stock **`GOOG`**.

> **Full Mathematical & Operational Specification:** See [`docs/MODEL_ARCHITECTURE_AND_GUIDE.md`](docs/MODEL_ARCHITECTURE_AND_GUIDE.md) for every formula, feature weight, state-machine transition rule, and multi-instrument audit finding.

---

## Repository Structure

```text
UMBL-RS/
├── README.md                              # Project overview, performance tables & quickstart
├── requirements.txt                       # Python dependencies
├── docs/
│   ├── MODEL_ARCHITECTURE_AND_GUIDE.md    # Detailed mathematical & trading guide for all models
│   └── charts/
│       ├── unified_top_bottom_qqq_spy_goog.png
│       └── unified_equity_curves_oos.png
├── umbl_rs/                               # Standalone importable Python package
│   ├── __init__.py
│   ├── shared_data.py                     # Aligned 2006–2026 OHLCV + macro cache & causal Next-Open backtester
│   ├── tops_engine.py                     # Red Swan (1–4W Leading Fragility EMA-5/10) + Two-Stage Top Engine
│   ├── bottoms_engine.py                  # Model B + Early Bottom (< +3% from trough) + Dead-Cat Bounce (DC) Gate
│   ├── instruments_engine.py              # Multi-instrument comparator (QQQ, SPY, ^GSPC, NQ=F, GOOG Hybrid)
│   ├── unified_backtester.py              # Unified Zero-MA state machine (Long-Only, Binary, +20% Hedge)
│   └── plot_unified_signals.py            # Generates Buy/Sell arrow & OOS equity curve charts
├── scripts/
│   ├── run_live_signals.py                # Daily live CLI runner (QQQ, SPY, GOOG UMB-L-DC v2.0 + Red Swan)
│   └── run_full_backtest.py               # Hybrid Winner (SMA200 + EarlyTop + 50% FastBot + Optional 20% TQQQ)
└── tests/
    └── test_audit_suite.py                # 53-test zero-lookahead perturbation, Next-Open & 20 bps stress suite
```

---

## Visual Overview (`2020–2026` Untouched Out-of-Sample)

### Historical `SELL` (Top) & `BUY` (Early Bottom) Signals (`QQQ`, `SPY`, `GOOG`)
![Unified Top/Bottom Signals on QQQ, SPY, and GOOG](docs/charts/unified_top_bottom_qqq_spy_goog.png)

### Out-of-Sample Equity Curves & Drawdowns
![Unified Engine vs Buy & Hold vs SMA200 OOS Equity Curves](docs/charts/unified_equity_curves_oos.png)

---

## Head-to-Head `QQQ` Performance Leaderboard

*All backtests enforce strict causality (`Close(t-1)` signal executed at **`Next-Open(t)`**), **`10 bps` round-trip friction** per unit turnover, and **real daily `^IRX` T-Bill cash yield**. Split: In-Sample `2008–2019`, Untouched Out-of-Sample `2020–2026`.*

| Model | IS `2008–2019` *(CAGR / MaxDD / Sharpe)* | **Untouched OOS `2020–2026`** *(CAGR / MaxDD / Sharpe / Calmar)* | Full `19Y` `2008–2026` *(CAGR / MaxDD / Sharpe)* | OOS Turns/Yr |
| :--- | :---: | :---: | :---: | :---: |
| **`QQQ` Buy & Hold** | `13.81%` / `-49.4%` / `0.70` | `17.76%` / `-35.1%` / `0.66` / `0.51` | `15.26%` / `-49.4%` / `0.68` | `0.0` |
| **Plain `Close > SMA200`** | `7.77%` / `-27.0%` / `0.55` | `16.33%` / **`-23.4%`** / `0.76` / `0.70` | `11.13%` / **`-24.4%`** / `0.66` | `4.1` |
| **Red Swan Armed + `< EMA-20` *(Unlevered)*** | `10.24%` / `-49.6%` / `0.60` | `19.03%` / `-32.1%` / `0.78` / `0.59` | `13.39%` / `-49.6%` / `0.67` | **`3.0`** |
| **Zero-MA Unified (`U_ZeroMA_v2` + Two-Stage)** | `11.90%` / **`-15.9%`** / **`0.88`** | `10.99%` / `-35.7%` / `0.55` / `0.31` | `11.60%` / `-35.7%` / `0.74` | `8.9` |
| **Hybrid Winner *(Unlevered: `SMA200` + `Red Swan` + `50%` FastBot)*** | `11.58%` / `-19.7%` / `0.81` | **`19.45%` / `-28.7%` / `0.91` / `0.68`** | `14.41%` / `-28.7%` / **`0.85`** | `4.8` |
| **Hybrid Winner + `20%` `TQQQ` *(Clean Green Bull Only)*** | `12.04%` / `-24.0%` / `0.75` | **`20.71%` / `-31.9%` / `0.84` / `0.65`** | **`15.15%`** / `-31.9%` / `0.78` | `14.8` |

### Key Verified Highlights
- **Early Top Lead Time:** In Fall 2026, Red Swan fired Stage-1 (`50%` trim) on **`2026-09-24`** (`8` trading days *before* the Oct 6 peak) and Stage-2 **`CASH` exit on `2026-10-14`** (`QQQ $728.95`, `GOOG $343.65`), avoiding the `-20%` waterfall to `$608` / `$264`.
- **Early Bottoms (`< +3%` From Trough) & Dead-Cat Filter:** Caught **`38.5%`** of untouched OOS troughs within **`<= +3.0%`** (median `+2.44%` above trough) while **rejecting `83.7%` of OOS Dead-Cat Bounces** (`92.7%` IS, `94.7%` in `2008`, **`100%` rejected `Nov 23, 2026`**).
- **Best Instruments:** **`NQ=F` (MNQ Futures)** #1 and **`QQQ`** #2 (MNQ removes `~30–77 bps/yr` of overnight ETF gap drag). For single-stock **`GOOG`**, the **Hybrid** model (*QQQ Macro Regime + `GOOG/QQQ` Relative Strength & Idiosyncratic Guard*) cut OOS MaxDD from `-44.6%` → **`-27.15%`** (`0.68–0.70` Sharpe, `0.61–0.64` Calmar).

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Run daily live UMB-L-DC v2.0 + Red Swan telemetry (QQQ, SPY, GOOG)
python -W ignore scripts/run_live_signals.py --symbols QQQ SPY GOOG

# 2. Run the Hybrid Winner vs. QQQ Buy & Hold full IS/OOS benchmark
python -W ignore scripts/run_full_backtest.py

# 3. Run individual research engines
python -W ignore -m umbl_rs.tops_engine
python -W ignore -m umbl_rs.bottoms_engine
python -W ignore -m umbl_rs.instruments_engine
python -W ignore -m umbl_rs.unified_backtester

# 4. Run the full 53-test zero-lookahead & stress audit suite
python -W ignore -m pytest tests/test_audit_suite.py -v
```
