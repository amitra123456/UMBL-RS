# UMBL-RS: Beginner-Friendly Market Top & Bottom Guide

**UMBL-RS** is a set of simple, rule-based market gauges designed to help answer two everyday investing questions:
1. **"Is the market getting fragile and close to a top?"** *(Time to reduce risk or move to cash)*
2. **"Is a selloff truly over, or is this bounce a trap?"** *(Time to get back into stocks)*

Think of it like a **car dashboard** with **7 gauges** — each one watches a different part of the market (breadth, bonds, fear, volume, price trend, and breakout structure) and gives you simple, rule-based arrows.

> **Read the Full Beginner's Guide:** See [`docs/MODEL_ARCHITECTURE_AND_GUIDE.md`](docs/MODEL_ARCHITECTURE_AND_GUIDE.md) for a plain-English walkthrough of every model, what each ingredient means, its exact weight, and the step-by-step `QQQ` entry/exit playbook.

---

## The 7 Models at a Glance

| Model | Nickname | What It Is For |
| :--- | :--- | :--- |
| **Red Swan (`RS 4/5`)** | *The Weather Radar* | Warns **1 to 4 weeks early** when the market looks fine on the surface but is cracking underneath (Red Thin Down Arrow). |
| **Stage 2 Cascade (`CASCADE`)** | *The Waterfall Brake* | Catches fast growth-scare / flight-to-safety drops (`Model L >= 80`, `Model M >= 30` rising, `Close < EMA-20`) where rising-rate Red Swan stays quiet (Orange Thin Down Arrow). |
| **Model U** | *The Trend Compass* | Tells you whether the overall market trend is healthy (`Green`) or broken (`Red`) — **without** relying on the slow 200-day average. |
| **Model M** | *The Crash Speedometer* | Measures how fast a selloff is accelerating right now (calm dip vs. full waterfall). |
| **Model L** | *The Big-Money Exit Alarm* | Counts how many signs of heavy institutional selling are flashing at the same time (`0` to `100`). |
| **Model B** | *The Panic / Bottom Detector* | Spots when selling has reached extreme fear and buyers are starting to step in near a low. |
| **Model DC** | *The Trap (Dead-Cat) Filter* | Protects you from buying fake 1-day bounces during a crash by checking 4 simple safety rules first. |
| **Model S** | *The Re-Entry Guide* | After a stop-out or exit, guides you back in safely via a **Descending Trendline Break (`50%` Pilot)** and **Bullish `BOS / CHoCH` (`100%`)** when macro stress is calm (`Model L < 60`, `Model M < 55`). |

---

## Recommended Profiles & Verified Results (`2008–2026`, Strict Next-Open, `10 bps` Friction)

| Asset | Best TradingView / Model Profile | OOS (`2020–2026`) CAGR / MaxDD / Sharpe | Full 19Y (`2008–2026`) CAGR / MaxDD / Sharpe | vs. Buy & Hold 19Y |
| :--- | :--- | :---: | :---: | :---: |
| **`QQQ`** | **Full Playbook** *(Red Swan + Cascade + Yel/Grn + TL `50%` + BOS `100%`)* | **`19.41%` / `-22.01%` / `0.96`** | **`15.20%` / `-22.01%` / `0.92`** | `15.26%` / `-49.40%` / `0.68` |
| **`SPY`** | **Core Playbook** *(Red Swan + Yellow/Green Only — Cascade & Model S OFF)* | **`11.20%` / `-25.00%` / `0.70`** | **`10.36%` / `-25.00%` / `0.79`** | `10.81%` / `-51.92%` / `0.55` |

> **Anti-Overfitting Stress Tests & Live Best Practices:**
> - **Unseen ETFs (`2008–2026`, zero tuning):** The **Core Playbook (`Red + Yellow/Green`)** cut 19-year MaxDD roughly in half and beat Buy & Hold Sharpe on unseen **`SMH`** (`0.87` vs `0.69`; OOS **`35.7%` CAGR / `1.10` Sharpe**), **`XLK`** (`0.86` vs `0.66`), and **`DIA`** (`0.63` vs `0.51`).
> - **`QQQ` Parameter Jitter (`40` random `±15%–20%` draws):** **`95%–97.5%`** beat Buy & Hold Sharpe (`0.83–0.84` median) and **`100%`** beat Buy & Hold MaxDD (`-25.8%` median vs `-49.4%`).
> - **Golden Rules:** Act only on **Daily Close / Next Open**, keep **Cold `BOS 50%` OFF**, treat **Orange `CASCADE`** as a defensive Cash exit (not a naked short), and respect the **3 Hard Green Stops** (`STOP LOW`, `D+10 STOP`, `REBREAK`). See **Section 10** of [`docs/MODEL_ARCHITECTURE_AND_GUIDE.md`](docs/MODEL_ARCHITECTURE_AND_GUIDE.md).

---

## Visual Overview (`QQQ`, `SPY`, and `GOOG`)

![Buy and Sell Signals on QQQ, SPY, and GOOG](docs/charts/unified_top_bottom_qqq_spy_goog.png)

---

## Repository Structure

```text
UMBL-RS/
├── README.md                              # Plain-English overview & quickstart
├── requirements.txt                       # Python packages needed to run
├── docs/
│   ├── MODEL_ARCHITECTURE_AND_GUIDE.md    # Beginner's guide to every model, feature & weight
│   └── charts/                            # Visual signal & comparison charts
├── umbl_rs/                               # Core Python code for all models
│   ├── shared_data.py                     # Downloads & caches daily market data
│   ├── tops_engine.py                     # Red Swan, Model U, Model M, and Model L
│   ├── bottoms_engine.py                  # Model B and Model DC (Dead-Cat Filter)
│   ├── structural_reentry.py              # Model S: Causal Trendline Break & Bullish BOS/CHoCH
│   ├── instruments_engine.py              # Compares QQQ, SPY, SPX, MNQ, and GOOG
│   ├── unified_backtester.py              # Combines all models into Buy / Trim / Cash rules
│   └── plot_unified_signals.py            # Draws the Buy / Sell arrow charts
├── tradingview/                           # Verified TradingView Pine Script v6 indicators
│   ├── UMBL_RS_Signals_Overlay.pine       # Main chart overlay (thin arrows, candle price markers, trendline, HUD)
│   └── UMBL_RS_Lower_Pane.pine            # Optional lower-pane curves (Model U, Red Swan, M, L)
├── scripts/
│   ├── run_live_signals.py                # Prints today's live scores for QQQ, SPY, GOOG
│   └── run_full_backtest.py               # Runs the combined strategy comparison
└── tests/
    └── test_audit_suite.py                # Automated safety checks (ensures no peeking into the future)
```

---

## How to Run It

```bash
pip install -r requirements.txt

# Check today's live dashboard scores for QQQ, SPY, and GOOG
python -W ignore scripts/run_live_signals.py --symbols QQQ SPY GOOG

# Run the automated safety checks
python -W ignore -m pytest tests/test_audit_suite.py -v
```
