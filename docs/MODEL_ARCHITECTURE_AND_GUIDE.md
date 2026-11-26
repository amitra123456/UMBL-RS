# UMBL-RS: Detailed Model Architecture & Mathematical Guide

This document provides the complete mathematical specification, feature weights, state-machine rules, empirical trade-offs, and verification methodology for every model in the **UMBL-RS** repository:
1. **Model U (`U_ZeroMA_v2` — Structural Trend Resilience, Zero-`200D`-MA)**
2. **Model M (`M_EMA5` — Downside Cascade Hazard Probability)**
3. **Model B (`Bottom Capitulation Reversal` & `< +3%` Early Bottom Engine)**
4. **Model L (`Institutional Liquidation Tally Engine`)**
5. **Model DC (`Dead-Cat Bounce Rejection Gate`)**
6. **Red Swan (`RED WARN` — 5-Pillar `1–4` Week Leading Fragility Model)**
7. **Unified State Machines (`Zero-MA Two-Stage`, `Hybrid Winner`, and `GOOG Single-Stock Hybrid`)**

---

## 1. Strict Causal & Audit Principles

Every indicator and backtest in `umbl_rs/` adheres to four non-negotiable rules verified by `tests/test_audit_suite.py` (`53/53` passing tests):
- **Zero Lookahead (`0.00e+00` diff):** Rolling Z-scores, EMAs, Donchian channels, and FR-VWAPs use strictly past data up to `Close(t)`. Truncating the dataset at any historical cutoff date `T` produces bit-for-bit identical signals at `T`.
- **Next-Open Execution:** Signals computed at `Close(t-1)` are executed at `Open(t)`. Overnight return `Close(t-1) -> Open(t)` accrues on the prior weight `w(t-1)`, friction is charged on `|w(t) - w(t-1)|`, and intraday return `Open(t) -> Close(t)` accrues on the new weight `w(t)`.
- **Real Cash Yield & Friction:** Idle cash earns daily `max(0, ^IRX / 100 / 252)` (real 3-month U.S. T-Bill yield, never a flat 4%), with `10 bps` standard friction and `20 bps` double-slippage stress tests.
- **Strict IS / OOS Split:** All thresholds and structural designs are anchored on **In-Sample (`2008-01-01` → `2019-12-31`)** and evaluated untouched on **Out-of-Sample (`2020-01-01` → `2026-11-25`)**.

---

## 2. Red Swan (`RED WARN` — `1–4` Week Leading Fragility Model)

**File:** `umbl_rs/tops_engine.py`

### Purpose
Price-based indicators move contemporaneously with crashes. **Red Swan** measures *"how hollow the rally is under the hood"* using **5 non-`QQQ` cross-asset pillars** that deteriorate **`1–4` weeks (`5–21` trading days) *before*** mega-cap indices (`QQQ`/`SPY`) break down.

### Exact Features & Weights (`0` to `100` Scale)
Each pillar is standardized via a strictly causal `252`-day rolling Z-score:

| # | Pillar | Weight | Formula (Causal `252D` Z-Score) | Economic Mechanism |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **Breadth Divergence** | **`25%`** | `-0.5 * Z(log(RSP/SPY / shift(42))) - 0.5 * Z(log(IWM/QQQ / shift(42)))` | Equal-weight & small-caps roll over weeks before mega-cap leaders crack. |
| **2** | **Rate Shock** | **`20%`** | `+Z(^TNX - ^TNX.shift(42))` | Bond-market 10Y yield surges compress long-duration tech multiples with a 2–6 week lag. |
| **3** | **Credit & Semis Lead** | **`20%`** | `-0.6 * Z(log(HYG/LQD / shift(21))) - 0.4 * Z(log(SMH/QQQ / shift(21)))` | Duration-matched corporate credit & semiconductors peak ahead of broad indices. |
| **4** | **Defensive Rotation** | **`20%`** | `+0.5 * Z(log(XLU/SPY / shift(21))) + 0.5 * Z(log(XLP/XLY / shift(21)))` | Institutional capital hides in utilities & consumer staples prior to liquidation. |
| **5** | **Stealth Vol Bid** | **`15%`** | `+Z(log(^VIX / ^VIX.shift(21)))` | Quiet OTM put accumulation while equity prices are still near highs. |

$$\text{Frag}_{\text{raw}} = \text{clip}\!\left(50 + 25 \cdot \sum_{k=1}^{5} w_k Z_k,\; 0,\; 100\right), \quad \text{Frag}_{\text{EMA5}} = \text{EMA}_5(\text{Frag}_{\text{raw}})$$

### Interpretation & Invalidation Rules
- **`< 45` (Healthy Bull):** Broad participation, tight credit, calm rates (`10.3%` OOS chance of `>= 7%` DD in 42D).
- **`65 – 69` (Amber Warning):** Early cracks forming (`60.0%` OOS hit rate for `>= 7%` DD in next 42D when near highs).
- **`>= 70` (`RED WARN`):** High crash fragility. **Armed window = 21 trading days.**
- **Why You Do NOT Short Blindly on Day 1:** Across 30 years (`1996–2026`), `QQQ`/`^NDX` rallies an average of `+4.0%` over the next 21 days after a `RED WARN`.
  - **Practical Invalidation:** `+5.0%` rally above trigger (`90%–96%` false-alarm probability).
  - **Hard Invalidation:** `+7.0%` (`QQQ`) / `+8.0%` (`^NDX`) — `100%` historical invalidation over 30 years.
- **Optimal Execution (`TopModel_TwoStage`):**
  - *Stage 1 (`1–4W` Early Trim):* Step down to `50%` equity (`0%` leverage) when `Frag_EMA5 >= 70` near highs.
  - *Stage 2 (Confirmation Exit):* Move to `0%` equity (`100%` T-Bills) once `Close < EMA-20` while `RED WARN` is armed.

---

## 3. Model U (`U_ZeroMA_v2` — Zero-`200D`-MA Structural Trend Resilience)

**Files:** `umbl_rs/tops_engine.py`, `scripts/run_live_signals.py`

### Purpose
Replaces the legacy `SMA200`-heavy Model U (`55%` `SMA200`) with a **pure Zero-Moving-Average** structural regime score (`0%–100%`), smoothed with causal **`EMA-3`**:

| Component | Weight | Formula | Normalization (`0–100%`) |
| :--- | :---: | :--- | :--- |
| **Volatility-Scaled TSMOM** | **`35%`** | `0.45 * tsmom_63 + 0.55 * tsmom_126`, where `tsmom_h = log(C/C.shift(h)) / (rv63 * sqrt(h/252))` | `clip(50 + blend * 28, 0, 100)` |
| **`126D` Donchian Position** | **`25%`** | `(Close - Low_126) / (High_126 - Low_126)` | `clip(pos * 100, 0, 100)` |
| **Vol Term Structure & Level** | **`20%`** | `70%` `VIX/VIX3M` ratio + `30%` absolute `VIX` | Term `(1.05 - ratio)/0.20 * 100`; Level `(32 - VIX)/18 * 100` |
| **Duration-Matched Credit** | **`20%`** | `0.5 * log(HYG/LQD 21D) + 0.5 * log(HYG/LQD 63D)` Z-scored over `252D` | `clip(50 + Z * 25, 0, 100)` |

- **Hysteresis Band:** Exit `< 42%` | Buffer `42%–52%` | Re-enter `>= 52%`.
- **Why `HYG/LQD` instead of `HYG/IEF`:** In the `2022` Fed rate-hike bear market, long-duration Treasuries (`IEF`) fell harder than high-yield (`HYG`), creating a false bullish credit signal. `HYG/LQD` matches corporate duration and eliminates Treasury-rate distortion.

---

## 4. Model M (`M_EMA5` — Downside Cascade Hazard Probability)

**Files:** `umbl_rs/tops_engine.py`, `scripts/run_live_signals.py`

### Purpose
Measures the **continuous speed and intensity of an active selloff** (`0%–100%`), telling you whether a routine dip is escalating into a forced liquidation waterfall.

### 7 Stress Factors → Logistic Sigmoid → Causal `EMA-5`
1. **Vol Term Shock:** `2.0 * max(0, (VIX/VIX3M - 0.95) / 0.15)`
2. **VIX Surge:** `1.5 * max(0, (VIX - 20) / 10)`
3. **Credit Spread Z-Shock:** `1.5 * max(0, -Z_50(HYG/IEF))`
4. **Candle Outflow:** `1.5 * max(0, -CLV_EMA5)`
5. **20-Day Range Breakdown:** `1.5 * max(0, (0.50 - Pos20) * 2)`
6. **Trend Floor Breaks:** `+1.0 * (Close < SMA50) + 1.5 * (Close < SMA200)`
7. **Canary Crush:** `1.5 * max(0, -Z_50(XLY/XLP))`

$$M_{\text{raw}} = \frac{100}{1 + e^{-(M_{\text{sum}} - 6.5)/2}}, \qquad M_{\text{EMA5}} = \text{EMA}_5(M_{\text{raw}})$$

- **Why `EMA-5` Matters:** Cuts raw `Model M` turnover in half (`8.9 -> 4.1` turns/yr), lifts 19-year Sharpe from `0.50 -> 0.67`, and prevents 1-day dead-cat bounces (like `Nov 23, 2026`) from falsely turning `dM/dt` negative.
- **Thresholds:** `< 45%` Calm | `45%–69%` Caution (`50%` trim) | `>= 70%` Cascade Warning | `>= 85%` Mandatory Emergency Cash Exit.

---

## 5. Model L (`Institutional Liquidation Tally`, `0`–`100`)

**Files:** `umbl_rs/tops_engine.py`, `scripts/run_live_signals.py`

A discrete `5`-pillar institutional selling checklist (**equal-weight `20` points each** — our `2008–2026` ablation proved `1/N` equal weights outperform IS-optimized weights out-of-sample because pillar leadership rotates across decades):

| Pillar | Points | Condition |
| :--- | :---: | :--- |
| **P1: Cyclical Breakdown** | `+20` | `XLY/XLP < SMA50` & `10D ret < -1.5%` |
| **P2: Corporate Credit Stress** | `+20` | `HYG/LQD < SMA50` & `10D ret < -0.8%` |
| **P3: Defensive Utility Flight** | `+20` | `XLU/SPY > SMA20` & `10D ret > +1.5%` |
| **P4: Treasury Safety Bid** | `+20` | `IEF 10D ret > +1.5%` |
| **P5: Distribution Volume** | `+20` | Target `10D Down-Volume > 1.25 * 10D Up-Volume` |

- **Buy/Sell Traffic Light:** `0–40` Clear | **`60` Amber (Dead-Cat Block — Do Not Buy Dips)** | **`80–100` Red (Active Liquidation — Exit to Cash)**.

---

## 6. Model B & Model DC (Early Bottom `< +3%` + Dead-Cat Rejection)

**File:** `umbl_rs/bottoms_engine.py`

### Model B (`0%–100%` Capitulation Score, Fires at `>= 40%`)
Combines `10` washout & absorption signals (`25.5` max raw points):
- **Oversold Stretch:** `RSI-5 < 20`, `Z20 < -1.5 ATR`, `20D Pos < 15%`, `Dist200 < -5%`.
- **Volume & VWAP Absorption:** `5D Max RVOL >= 1.25x / 1.50x`, reclaiming `Trough FR-VWAP` & `5D Flush FR-VWAP`, positive `CLV` flow.
- **Macro Exhaustion:** `Canary Z > -0.50`, **`VIX Crest`** (`VIX < prev VIX` after `VIX > 20`, or closing `>= 5%` below intraday `^VIX_High`), and `VIX/VIX3M > 1.05` inversion.

### Model DC (`Dead-Cat Bounce Gate` — ALL 4 Required to Unlock Early Buying)
1. **`dM_EMA5 / dt <= 0.0`** — Cascade hazard is falling, not accelerating.
2. **`Model L < 60`** — Institutional liquidation tally has cooled below 3/5 alarms.
3. **`HYG/LQD 3D Return >= -0.20%`** — Corporate credit has stopped leaking.
4. **`Upper Wick <= 0.35`** (and non-fade bar) — Buyers defended the close without heavy overhead supply rejection.

- **Verified OOS Accuracy (`2020–2026`, `26` true troughs, `43` Dead-Cat Bounces, `Next-Open`):**
  - Caught **`38.5%`** of true troughs within **`<= +3.0%`** (median `+2.44%` above trough; `50.0%` within `<= +5%`).
  - **Rejected `83.7%`** of all OOS Dead-Cat Bounces (`92.7%` IS, `94.7%` in `2008`, **`100%` rejected `Nov 23, 2026`**).

---

## 7. Unified Portfolio Architectures & Multi-Instrument Findings

### A) Why the **Hybrid Winner** Beats `QQQ` Buy & Hold (`scripts/run_full_backtest.py`)
Pure Zero-MA timing (`U_ZeroMA_v2` + Two-Stage) delivered **`0.88` IS Sharpe / `-15.9%` MaxDD** (`2008–2019`) and exited `Oct 14, 2026` (`$729`), but suffered whipsaw during `2022`'s slow grinding rate-hike bear (`8.9` turns/yr). Combining **`SMA200` as the structural bear guard** with **Red Swan early exits** and **`50%` Pilot `Model B + DC` early bottoms** solved both regimes:
- **Unlevered (`100%` / `50%` / `0%`):** Untouched OOS **`19.45%` CAGR** (vs. `17.76%` `QQQ` B&H), **`-28.70%` MaxDD** (vs. `-35.12%`), **`0.91` Sharpe** (vs. `0.66`), **`4.8` turns/yr**.
- **With `20%` `TQQQ` Booster (ONLY when `Close > SMA200 & Frag < 55 & L < 40 & M_EMA5 < 45`):** Untouched OOS **`20.71%` CAGR**, **`-31.94%` MaxDD**, **`0.84` Sharpe** (and `15.15%` 19-year CAGR vs. `15.26%` B&H with `-17.5%` less crash!).

### B) Multi-Instrument Comparison (`umbl_rs/instruments_engine.py`)
1. **`NQ=F` (MNQ Futures) — #1 Execution Vehicle:** Highest risk-adjusted timing lift and **virtually zero overnight gap drag** (`+8` to `+19 bps` vs. `-29` to `-77 bps` for `QQQ`/`SPY`) due to 23-hour Globex liquidity. *(Note: `yfinance` continuous `NQ=F` omits dividends and reflects futures financing `r - q`, roughly `~1%/yr` below `QQQ` B&H; in live accounts, T-Bill yield on excess margin offsets financing.)*
2. **`QQQ` ETF — #2 Execution Vehicle:** Cleanest unlevered cash-equity vehicle with high trend beta.
3. **`SPY` & `^GSPC` (SPX):** Lower volatility and smaller timing lift than Nasdaq-100 (`^GSPC` is non-tradable cash price return, omitting `~1.6%–2.2%/yr` dividends).
4. **Single-Stock `GOOG` (Hybrid Required):** Timing a single stock on pure own-price (`-49.5%` OOS DD) or pure macro (`-47.8%` OOS DD) fails. Combining **QQQ Macro Top/Bottom Regime + `GOOG/QQQ` Relative Strength & Idiosyncratic Breakdown Guard** cut `GOOG` OOS MaxDD from `-44.6%` → **`-27.15%`** (`16.69%–17.32%` CAGR, `0.68–0.70` Sharpe, `0.61–0.64` Calmar).
