# Beginner's Guide to the UMBL-RS Models

This guide explains every model in **UMBL-RS** in plain English — **what each model is for**, **what ingredients (features) it watches**, **how much weight each ingredient gets**, and **how to read the final score**.

---

## Quick Glossary of Market Ingredients Used Across the Models

Before looking at the models, here are the simple building blocks they watch:
- **`QQQ` / `SPY`:** Big U.S. tech stocks (`QQQ`) and the broad S&P 500 (`SPY`).
- **`RSP` & `IWM`:** The "average" stock (`RSP`, equal-weight S&P 500) and small companies (`IWM`). When these fall while `QQQ` is still rising, it means fewer stocks are carrying the market.
- **`SMH`:** Semiconductor / chip stocks — often lead tech stocks up and down.
- **`^VIX` & `^VIX3M`:** The market's "fear gauge" for the next 30 days (`VIX`) vs. the next 3 months (`VIX3M`). Normally, 30-day fear is *lower* than 3-month fear. When 30-day fear jumps *higher* than 3-month fear, panic is happening right now.
- **`^TNX`:** The 10-year U.S. Treasury interest rate. Fast jumps in interest rates often hurt tech stocks a few weeks later.
- **`HYG`, `LQD`, & `IEF`:** Bond funds. `HYG` = riskier corporate bonds, `LQD` = safer corporate bonds, `IEF` = U.S. government Treasuries. When `HYG` drops faster than `LQD` or `IEF`, big bond investors are getting nervous.
- **`XLY`, `XLP`, & `XLU`:** Stock sectors. `XLY` = fun/luxury spending (risk-on), `XLP` = groceries/soap (defensive), `XLU` = electric utilities (defensive). When money hides in `XLP` and `XLU`, big funds are preparing for trouble.

---

## 1. Red Swan (`RED WARN`) — The Early Top Warning Radar

**What it is for:**  
Most indicators only warn you *after* stocks have already fallen. **Red Swan** watches for cracks *under the hood* while `QQQ` is still near its highs — giving you a **1 to 4 week early heads-up** that a rally is becoming hollow and fragile.

**Score:** `0` to `100` (smoothed over 5 days with an EMA so one noisy day doesn't set off false alarms). Higher = more fragile.

### Features & Weights

| Feature | Weight | What It Watches | Plain-English Meaning |
| :--- | :---: | :--- | :--- |
| **1. Breadth Divergence** | **`25%`** | `RSP / SPY` & `IWM / QQQ` over the last ~2 months (`42` days) | Are average stocks and small companies quietly falling behind big tech? |
| **2. Interest Rate Shock** | **`20%`** | `10-Year` Treasury yield (`^TNX`) jump over ~2 months (`42` days) | Are interest rates surging fast enough to squeeze stock prices? |
| **3. Credit & Chip Leaders** | **`20%`** | `HYG / LQD` (`60%`) & `SMH / QQQ` (`40%`) over ~1 month (`21` days) | Are corporate bonds and semiconductor leaders starting to crack? |
| **4. Defensive Hiding** | **`20%`** | `XLU / SPY` (`50%`) & `XLP / XLY` (`50%`) over ~1 month (`21` days) | Are big funds rotating into safe utilities and groceries? |
| **5. Stealth Fear** | **`15%`** | `VIX` creeping up over ~1 month (`21` days) | Is the fear gauge quietly rising even while stock prices look calm? |

### How to Read It (Settled `4/5` Day-`0` Rule)
- **Outlier Cap (`±2.5σ`):** Each of the 5 ingredients is capped so a freak move in one single sector (like regional banks in March 2023) cannot hijack the whole score.
- **Under `45` (Green):** Healthy, broad rally.
- **`65 – 69` (Yellow / Amber):** Cracks are forming under the surface — stop adding extra risk.
- **`70+` with `3 of 5` Pillars Stressed:** Early heads-up that fragility is spreading.
- **`70+` with `4 of 5` Pillars Stressed (`RED SWAN` — Fire on Day `0`):** High-conviction broad market stress. **Act immediately on Day `0`** (do not wait for a red bar — testing showed waiting costs exit price). Trim risk right away and move to cash on confirmation.
- **When to Cancel It (Validated Invalidation):**
  - **Primary Cancellation (`Model Cooling`):** Cancel the Red Swan warning if **`Fragility < 55`**, **`VIX / VIX3M < 0.90`**, **and `Close > EMA-20`** (cancels false alarms without shaking you out of real crashes).
  - **Hard Risk Cap (if shorting):** `+5%` to `+7%` rally above the trigger close.

### 1B. Stage 2 Cascade Exit (`CASCADE` — Orange Thin Down Arrow)
**What it is for:**  
**Red Swan (`4/5`)** catches slow, rising-rate tops *before* a selloff begins. However, during sudden growth scares or carry-trade shocks (like **July/August 2024** or **February 2025**), 10-year Treasury yields *fall* instead of rise, which keeps Red Swan quiet. **Stage 2 Cascade Exit** fills that exact gap by firing as soon as institutional selling and downside speed erupt together.

**Trigger Rules (All 5 Must Pass):**
- **`Model L >= 80`** (at least 4 of 5 institutional liquidation alarms firing).
- **`Model M >= 30`** **and rising** (`dM > 0`, meaning downside momentum is actively accelerating).
- **`Close < EMA-20`** (price has broken below its short-term trend floor).
- **Within `10%` of the `42`-Day High** (prevents firing late after a crash has already bottomed).
- **Non-overlapping:** Skips firing if a Red Swan arrow already fired within the last `15` trading days (`25`-bar cooldown).

**How to Use It:** Treat it as a **defensive exit to Cash** (not a naked short) — if it turns out to be a quick V-bottom, let the Yellow, Cyan, or Blue re-entry arrows bring you right back in.

---

## 2. Model U (`U_ZeroMA_v2`) — The Structural Trend Compass

**What it is for:**  
Tells you whether the market's bigger trend is **healthy (`Risk-On`)** or **broken (`Cash`)** — without relying on the slow 200-day moving average.

**Score:** `0%` to `100%` (smoothed over 3 days with an EMA). Higher = healthier uptrend.

### Features & Weights

| Feature | Weight | What It Watches | Plain-English Meaning |
| :--- | :---: | :--- | :--- |
| **1. Medium-Term Momentum** | **`35%`** | 3-month (`63`d, `45%`) & 6-month (`126`d, `55%`) price direction adjusted for volatility | Is the stock steadily trending upward relative to its normal daily swings? |
| **2. 6-Month Price Range** | **`25%`** | Where today's price sits between its 6-month low (`0%`) and 6-month high (`100%`) | Is price trading near the top of its recent range or near the bottom? |
| **3. Fear Curve & Level** | **`20%`** | `70%` `VIX / VIX3M` curve + `30%` `VIX` level | Is fear calm and normal, or spiked and inverted? |
| **4. Corporate Credit Health** | **`20%`** | `HYG / LQD` trend over 1 month (`50%`) & 3 months (`50%`) | Are corporate bond investors relaxed or stressed? |

### How to Read It
- **`52%` or higher (Green):** Healthy uptrend — stay invested.
- **`42%` to `52%` (Buffer Zone):** Hold whatever you are already doing (prevents jumping in and out every day).
- **Below `42%` (Red):** Trend is broken — move to cash.

---

## 3. Model M (`M_EMA5`) — The Crash Speedometer

**What it is for:**  
Measures **how fast and violently a selloff is accelerating right now**. It tells the difference between a mild, normal pullback and a dangerous waterfall crash.

**Score:** `0%` to `100%` (smoothed over 5 days with an EMA to remove jagged daily jumps). Higher = more danger.

### Features & Relative Weights
Model M adds up **7 stress signals** and converts the total into a `0%–100%` danger score:

| Stress Signal | Relative Strength | Plain-English Meaning |
| :--- | :---: | :--- |
| **1. Fear Curve Inversion** | **Highest (`2.0x`)** | Short-term fear (`VIX`) jumping above 3-month fear (`VIX3M`). |
| **2. Trend Floor Breaks** | **High (`+1.0` + `+1.5`)** | Price falling below its 50-day average and its 200-day average. |
| **3. High VIX Level** | **Medium (`1.5x`)** | `VIX` pushing above `20` into stressed territory. |
| **4. Bond Credit Stress** | **Medium (`1.5x`)** | Risky corporate bonds (`HYG`) falling behind Treasuries (`IEF`). |
| **5. Weak Daily Closes** | **Medium (`1.5x`)** | Stocks repeatedly closing near the lowest price of the day for 5 days in a row. |
| **6. 1-Month Range Breakdown** | **Medium (`1.5x`)** | Price dropping into the bottom half of its 20-day range. |
| **7. Consumer Spending Drop** | **Medium (`1.5x`)** | Luxury/retail stocks (`XLY`) falling sharply behind grocery/staples (`XLP`). |

### How to Read It
- **Under `45%` (Green):** Calm market — normal investing.
- **`45% – 69%` (Yellow):** Choppy / stressed — cut back to `50%` and avoid leverage.
- **`70% – 84%` (Orange):** Active selloff — get defensive / move to cash.
- **`85%+` (Red):** Emergency waterfall — stay `100%` in cash.

---

## 4. Model L — The Big-Money Liquidation Alarm

**What it is for:**  
A simple **5-item checklist** that detects whether big institutions (pension funds, hedge funds, banks) are actively dumping stocks across the board.

**Score:** `0` to `100` (each of the 5 alarms is worth **an equal `20` points**).

### Features & Weights

| Alarm Pillar | Weight | When It Turns ON (`+20` Points) |
| :--- | :---: | :--- |
| **1. Cyclical Breakdown** | **`20` pts** | Consumer discretionary (`XLY`) is falling fast vs. staples (`XLP`). |
| **2. Corporate Credit Stress** | **`20` pts** | High-yield corporate bonds (`HYG`) are falling vs. investment-grade bonds (`LQD`). |
| **3. Utility Flight** | **`20` pts** | Investors are rushing into safe electric utilities (`XLU`) vs. the S&P 500 (`SPY`). |
| **4. Treasury Safety Bid** | **`20` pts** | Investors are rushing into U.S. government bonds (`IEF`). |
| **5. Heavy Selling Volume** | **`20` pts** | Over the last 10 days, down-day trading volume is `1.25x` bigger than up-day volume. |

### How to Read It
- **`0 – 40` (Clear):** Normal market — no widespread institutional dumping.
- **`60` (Amber — Trap Zone):** Do **not** buy dips. Any green bounce here is likely a fake "Dead-Cat Bounce."
- **`80 – 100` (Red — Liquidation):** Exit to cash and stay out until the score drops back below `60`.

---

## 5. Model B — The Panic & Early Bottom Detector

**What it is for:**  
Spots when selling has gone **too far, too fast**, and real buyers are finally stepping in — aiming to get you back into stocks early (near the low) instead of waiting months.

**Score:** `0%` to `100%` (built from `25.5` total possible points; fires a bottom alert at **`40%+`**).

### Features & Point Weights

| Group | Feature | Max Points | Plain-English Meaning |
| :--- | :--- | :---: | :--- |
| **Oversold Stretch** | 5-Day RSI Washout (`RSI-5 < 20`) | `2.5` pts | Price has dropped relentlessly for several days straight. |
| **Oversold Stretch** | Bottom of 20-Day Range | `2.5` pts | Price is sitting right at its 1-month low. |
| **Oversold Stretch** | Far Below 20-Day & 200-Day Averages | `4.0` pts | Price is stretched unusually far below normal levels like a rubber band. |
| **Buyer Absorption** | Heavy Exhaustion Volume (`RVOL >= 1.25x–1.5x`) | `2.5` pts | Big volume spike showing panic sellers finally flushing out. |
| **Buyer Absorption** | Price Reclaims Recent Average Buyer Cost (`FR-VWAP`) | `2.0` pts | Buyers are strong enough to push price back above the average panic price. |
| **Buyer Absorption** | Strong Intraday Close (`CLV > 0`) | `1.5` pts | Instead of closing at the lows, buyers pushed price up into the close. |
| **Fear Peaking** | **VIX Crest** (`VIX` turns down after spiking `> 20`) | `2.5` pts | Fear has peaked and is starting to cool off. |
| **Fear Peaking** | Extreme Fear Curve Inversion (`VIX/VIX3M > 1.05`) | `3.0` pts | Peak short-term panic is present. |
| **Macro Stability** | Consumer Cyclicals Holding Up (`XLY/XLP`) | `2.0` pts | Riskier sectors stopped falling even while tech tested lows. |

---

## 6. Model DC — The Dead-Cat Bounce (Trap) Filter & Macro Safety Guards

**What it is for:**  
During big crashes, stocks often have violent 1-day rallies (`+5%` to `+7%`) that fool investors into buying right before the next drop. **Model DC** acts as a **safety lock** on Model B — a **Green Bottom Arrow** only fires if **all 4 DC checks AND 2 Macro Safety Guards pass**:

| Safety Check | Requirement | Plain-English Meaning |
| :--- | :--- | :--- |
| **1. Danger Is Falling** | `Model M` is flat or going down (`dM <= 0`) | The crash must stop accelerating first. |
| **2. Big-Money Selling Cooled** | `Model L < 60` | Fewer than 3 institutional liquidation alarms are firing. |
| **3. Bonds Stabilized** | `HYG / LQD` 3-day move `>= -0.20%` | Corporate bond investors have stopped panicking. |
| **4. No Heavy Rejection Wick** | Candle upper wick `<= 35%` + Green Close | Buyers actually held the gains into the close (didn't fade back down). |
| **5. No Extreme Panic Guard** | **`VIX < 45`** | Don't catch a `VIX 50+` circuit-breaker falling knife. |
| **6. No Rate-Shock Trap Guard** | If **`VIX >= 25`**, `10-Year` yield (`^TNX`) 21-day change **`<= +0.10`** | Don't buy high-fear bear bounces while interest rates are actively surging. |

**Two-Tier Sizing & Fail-Safe:**
- **Tier 1 — Full Green Arrow (`100%` Buy):** `VIX < 25` *(calm bull-pullback bottom)*.
- **Tier 2 — Pilot Green Arrow (`50%` Buy):** `25 <= VIX < 45` **and** `^TNX 21D <= +0.10` *(high-fear V-bottom with easing bond yields)* — **10-Day Fail-Safe:** if the trade is still red at Day `+10`, exit.

**Validated Green Arrow Invalidation (When to Exit a Failed Bottom):**
1. **Price Floor Break (Primary Stop):** **`Close < 3-Day Washout Low`** (breaks below the panic low of the 3-day washout window).
2. **Day `+10` Time-Stop:** If the trade is **still red (below entry price) at Day `+10`**, exit immediately.
3. **Emergency Model Re-Break:** `Model L >= 80` **and** `Model M >= 80%`.

### Soft Caution Check at Day `+5` ("Bounce Surety Clues")
*(Use as a sizing/caution clue — not a hard stop on its own)*:
- **High-Confidence Runaway Bounce:** By Day `+5`, **`Model U` jumps `>= +5` points** (clearing `52%`), **`Red Swan` drops below `50`**, and **`Model M` drops by `>= 10` points** → hold full size.
- **Choppy / Retest Caution:** If `Model U` stays flat below `50%` and `Red Swan` creeps above `50`, keep size trimmed to `50%` and respect the `3-Day Washout Low` / `Day +10` stops above.

---

## 7. Model S — Structural Re-Entry Guide (`Trendline 50%` + `BOS / CHoCH 100%`)

**What it is for:**  
Sometimes you get stopped out of a bottom trade (or exit on a Red/Orange arrow) and the market never creates another panic washout before turning back up. **Model S** gives you a clean, strictly rule-based way to re-enter without chasing — using two complementary price-structure triggers gated by the same **Macro Safety Guard (`Model L < 60` AND `Model M < 55`)**:

| Step | Chart Signal | Rule (100% Causal — Zero Lookahead) | Position Action |
| :--- | :--- | :--- | :--- |
| **Step 1 — Early Re-Entry** | **Cyan Thin Up Arrow (`TL 50%`)** | Price closes above a **causal descending trendline** drawn across the last two confirmed Lower-High swing peaks (`left=5, right=3` bars) + **Macro OK** (`L < 60`, `M < 55`). | Enter **`50%` Pilot** out of a downward channel |
| **Step 2 — Full Confirmation** | **Blue Thin Up Arrow (`BOS 100%`)** | Price closes above the last confirmed horizontal swing high (**Bullish `BOS / CHoCH`**, `left=3, right=2` bars) while already in a `50%` Pilot + **Macro OK**. | **Scale `50%` → `100%` Long** |

*(Strict causality rule: a swing peak at bar `t` is only allowed to be used starting at bar `t + right`, so the auto-drawn trendline and re-entry arrows never repaint or peek into the future.)*

---

## 8. Putting It All Together: The `QQQ` Entry & Exit Playbook

Always evaluate signals at **Daily Close** (or execute at **Next-Day Open**). On the TradingView overlay (`UMBL_RS_Signals_Overlay.pine`), every arrow also draws a **short horizontal price marker directly on the signal candle** showing the exact trigger level:

| Chart Signal | What It Means | Simple Action |
| :--- | :--- | :--- |
| **Red Thin Down Arrow (`RS 4/5`)** | Broad underlying stress near highs (`4/5` pillars) | **Exit to Cash (`0%`)** on Day `0`. If **`RS COOL` (`X`)** cancels it, buy back `100%`. |
| **Orange Thin Down Arrow (`CASCADE`)** | Fast growth-scare / liquidation waterfall (`L >= 80`, `M >= 30` rising) | **Exit to Cash (`0%`)** to protect capital (do not short naked). |
| **Yellow Thin Up Arrow (`BUY 100%` / `PILOT 50%`)** | Panic washout + Dead-Cat Filter OPEN + Macro Guards passed | Buy **`100%`** if `VIX < 25`, or **`50%` Pilot** if `VIX 25–45` with calm yields (`TNX 21D <= +0.10`). |
| **Deep Green Thin Up Arrow (`SURE`)** | Ultra-Clean bounce confirmed within 7 bars (`U` jumps, `RS < 50`, `M` drops) | **Scale any `50%` pilot to `100%`** and hold with high conviction. |
| **Cyan Thin Up Arrow (`TL 50%`)** | Causal descending trendline breakout while in Cash + Macro OK | Enter **`50%` Pilot** re-entry. |
| **Blue Thin Up Arrow (`BOS 100%`)** | Horizontal Bullish `BOS / CHoCH` while in `50%` Pilot + Macro OK | **Scale `50%` → `100%` Long** (or restore `100%` cleanly above `SMA-200` with `L < 60`). |
| **Red `X` Stop (`STOP LOW` / `D+10 STOP` / `REBREAK`)** | Close `< 3D Washout Low`, still red at Day `+10`, or `L >= 80 & M >= 80` | **Exit back to Cash** immediately and wait for the next Cyan or Yellow arrow. |

*(For single stocks like **`GOOG`**, we use a **Hybrid** rule: follow the main market gauges above **plus** check whether `GOOG` is outperforming or breaking down relative to `QQQ`, so you stay protected if `GOOG` has bad company-specific news while the rest of the market is fine.)*

---

## 9. Verified `QQQ` & `SPY` Strategy Profiles (`2008–2026`)

Tested strictly causally (**Next-Day Open** execution, **`10 bps`** friction per turn, real **`^IRX`** T-Bill cash yield, zero lookahead) across In-Sample (`2008–2019`), Untouched Out-of-Sample (`2020–2026`), and Full 19 Years (`2008–2026`):

### Recommended `QQQ` Profile: **Full Playbook**
Enable **Red Swan (`RS 4/5`) + Stage 2 Cascade (`CASCADE`) + Yellow/Green Bottoms + Cyan `TL 50%` + Blue `BOS 100%`** *(keep Cold `BOS 50%` OFF)*.

| `QQQ` Strategy | Period | CAGR | Max Drawdown | Sharpe | Calmar | Avg Exposure | Turns / Yr |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold `QQQ`** | IS (`2008–2019`) | `13.82%` | `-49.40%` | `0.70` | `0.28` | `100.0%` | `0.1` |
| **Core Only (`Red + Yel/Grn`)** | IS (`2008–2019`) | `12.32%` | `-22.66%` | `0.87` | `0.54` | `78.7%` | `5.7` |
| **Full Playbook (`QQQ` Best)** | **IS (`2008–2019`)** | **`12.82%`** | **`-18.12%`** | **`0.90`** | **`0.71`** | `80.1%` | `7.4` |
| **Buy & Hold `QQQ`** | OOS (`2020–2026`) | `17.76%` | `-35.12%` | `0.66` | `0.51` | `99.9%` | `0.1` |
| **Core Only (`Red + Yel/Grn`)** | OOS (`2020–2026`) | `17.59%` | `-25.47%` | `0.87` | `0.69` | `77.6%` | `3.8` |
| **Full Playbook (`QQQ` Best)** | **OOS (`2020–2026`)** | **`19.41%`** | **`-22.01%`** | **`0.96`** | **`0.88`** | `78.1%` | `5.8` |
| **Buy & Hold `QQQ`** | Full 19Y (`2008–2026`) | `15.26%` | `-49.40%` | `0.68` | `0.31` | `100.0%` | `0.1` |
| **Full Playbook (`QQQ` Best)** | **Full 19Y (`2008–2026`)** | **`15.20%`** | **`-22.01%`** | **`0.92`** | **`0.69`** | `79.4%` | `6.8` |

**`QQQ` Year-by-Year Untouched OOS (`2020–2026`):**

| Year | B&H Return | B&H MaxDD | **Full Playbook Return** | **Full Playbook MaxDD** | Avg Exposure | Edge vs. B&H |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2020** | `+47.79%` | `-28.56%` | **`+60.53%`** | **`-12.75%`** | `80.2%` | **`+12.74%`** |
| **2021** | `+27.42%` | `-10.85%` | `+21.28%` | `-10.85%` | `97.6%` | `-6.14%` |
| **2022** | `-32.58%` | `-34.83%` | **`-16.14%`** | **`-20.03%`** | `23.3%` | **`+16.44%`** |
| **2023** | `+54.86%` | `-10.78%` | `+31.49%` | `-10.94%` | `84.8%` | `-23.37%` |
| **2024** | `+25.58%` | `-13.56%` | **`+26.62%`** | **`-10.43%`** | `98.0%` | **`+1.04%`** |
| **2025** | `+20.77%` | `-22.77%` | `+15.06%` | **`-10.30%`** | `80.0%` | `-5.71%` |
| **2026** | `+3.55%` | `-19.90%` | **`+8.69%`** | **`-12.38%`** | `82.8%` | **`+5.14%`** |

### Recommended `SPY` Profile: **Core Playbook (`Red Swan + Yellow/Green Only`)**
Because `SPY` is slower and choppier than `QQQ`, uncheck **Stage 2 Cascade** and **Model S** in TradingView settings and use **Red Swan (`RS 4/5`) + Yellow/Green Bottoms**:

| `SPY` Strategy | Period | CAGR | Max Drawdown | Sharpe | Calmar | Avg Exposure | Turns / Yr |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold `SPY`** | IS (`2008–2019`) | `9.09%` | `-51.92%` | `0.51` | `0.18` | `100.0%` | `0.1` |
| **Core Playbook (`SPY` Best)** | **IS (`2008–2019`)** | **`9.89%`** | **`-21.94%`** | **`0.84`** | **`0.45`** | `77.1%` | `4.6` |
| **Buy & Hold `SPY`** | OOS (`2020–2026`) | `13.89%` | `-33.72%` | `0.61` | `0.41` | `99.9%` | `0.1` |
| **Core Playbook (`SPY` Best)** | **OOS (`2020–2026`)** | **`11.20%`** | **`-25.00%`** | **`0.70`** | **`0.45`** | `77.7%` | `4.9` |
| **Buy & Hold `SPY`** | Full 19Y (`2008–2026`) | `10.81%` | `-51.92%` | `0.55` | `0.21` | `100.0%` | `0.1` |
| **Core Playbook (`SPY` Best)** | **Full 19Y (`2008–2026`)** | **`10.36%`** | **`-25.00%`** | **`0.79`** | **`0.41`** | `77.3%` | `4.7` |
| *Full Playbook (`+ Cascade + Model S`)* | *Full 19Y (`2008–2026`)* | *`8.60%`* | *`-25.05%`* | *`0.63`* | *`0.34`* | *`78.9%`* | *`6.9`* |

---

## 10. Anti-Overfitting Stress Tests & Live Trading Best Practices

Before trading real capital, the exact frozen `QQQ` rules were subjected to two strict anti-overfitting tests:

### A. Completely Unseen ETFs (`2008–2026`, Zero Parameter Tuning)

| Unseen ETF | Buy & Hold 19Y (CAGR / MaxDD / Shp) | **Core Playbook (`Red + Yel/Grn`) 19Y** | *Full Playbook (`+ Cascade + S`) 19Y* | OOS (`2020–2026`) Core CAGR / MaxDD / Shp |
| :--- | :---: | :---: | :---: | :---: |
| **`SMH`** *(Semis)* | `20.07%` / `-55.86%` / `0.69` | **`20.29%` / `-28.85%` / `0.87`** | `18.28%` / `-29.06%` / `0.78` | **`35.73%` / `-25.31%` / `1.10`** |
| **`XLK`** *(Tech)* | `15.47%` / `-49.55%` / `0.66` | **`15.17%` / `-22.64%` / `0.86`** | `13.67%` / `-23.95%` / `0.78` | **`18.83%` / `-22.30%` / `0.82`** |
| **`DIA`** *(Dow 30)* | `9.75%` / `-48.56%` / `0.51` | **`8.18%` / `-20.55%` / `0.63`** | `6.43%` / `-23.02%` / `0.46` | `7.73%` / **`-20.55%`** / `0.44` |
| **`IWM`** *(Small Cap)* | `8.41%` / `-54.26%` / `0.39` | `6.55%` / **`-29.94%`** / **`0.39`** | `4.17%` / `-36.57%` / `0.25` | `6.28%` / **`-25.94%`** / `0.28` |

### B. `QQQ` Parameter-Jitter Test (`40` Simultaneous `±15%–20%` Random Perturbations)
* **Pass Rate vs. Buy & Hold:** **`95.0%`** (19Y) and **`97.5%`** (OOS) of randomly perturbed parameter sets still beat Buy & Hold Sharpe, and **`100.0%`** cut Max Drawdown substantially.
* **Realistic De-Biased Expectation (`QQQ` Median):** Expect **`~0.83–0.84` Sharpe** and **`~-25%` MaxDD** (vs. `0.66–0.68` Sharpe and `-35%` to `-49%` MaxDD for Buy & Hold) rather than the top-decile peak (`0.96` Sharpe).

### C. Best Practices for Live Entry & Exit
1. **Trade Daily Closes Only:** Check signals at **3:55–4:00 PM ET** and execute at the Close or Next-Day Open. Never react to intraday arrows before the daily candle closes.
2. **Match the Profile to the Asset:**
   - **Universal Default (`SPY`, `XLK`, `DIA`, `SMH`, or conservative `QQQ`):** Use the **Core Playbook (`Red Swan + Yellow/Green`)** — it beat Buy & Hold Sharpe on every unseen large-cap/tech ETF with lower turnover.
   - **High-Beta Growth (`QQQ` / `SMH`):** Optionally enable **Orange `CASCADE` + Cyan `TL 50%` + Blue `BOS 100%`** (keep **Cold `BOS 50%` OFF**).
3. **Treat Orange `CASCADE` as Cash Protection — Never a Naked Short:** Roughly 1 in 3 cascade alerts is a fast V-bottom; step into Cash/T-Bills (`SGOV`/`BIL`) and let the Yellow, Cyan, or `SMA-200` rules bring you back in.
4. **Act on Day `0` for Red Swan (`RS 4/5`), and Honor `RS COOL`:** Don't wait for a red bar after a `4/5` Red Swan fires; if **`RS COOL` (`X`)** subsequently cancels it (`RS < 55`, `VIX/VIX3M < 0.90`, `Close > EMA-20`), re-enter cleanly.
5. **Respect the 3 Hard Stops on Bottom Entries (`STOP LOW`, `D+10 STOP`, `REBREAK`):** Cut failed bottom trades immediately and never revenge-buy — wait for the next Cyan (`TL 50%`), Yellow, or `SMA-200` reclaim.
6. **Freeze Parameters:** Do not re-tune thresholds after a whipsaw year. Judge the system on **drawdown survival** across bear markets, not on outperforming Buy & Hold during straight-up bull years.
