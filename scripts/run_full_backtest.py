"""
Honest Test: How to Actually Beat QQQ Buy & Hold on BOTH CAGR AND Risk-Adjusted Metrics
(Strict Next-Open, 10 bps Friction, Real ^IRX Cash, IS 2008-2019 & Untouched OOS 2020-2026).

Compares:
  1. QQQ Buy & Hold (100% QQQ)
  2. Ultra-Selective Unlevered (94% Exp): Armed RED WARN (Frag>=70 in 21D) + Close < EMA20 -> Cash (Zero Leverage!)
  3. Clean Trend + Early Exit (Unlevered): Exit on (Close < SMA200 & Model L >= 40) OR (Armed RED WARN & Close < EMA20), Re-enter on (Close > SMA200) OR (50% Pilot on Model B + DC)
  4. Same as #3 + Modest 20% TQQQ Booster (1.40x Beta) ONLY in Clean Green Bull (Close > SMA200 & Frag < 55 & Model L < 40 & M_EMA5 < 45)
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from umbl_rs.shared_data import load_panel, IS_START, IS_END, OOS_START
from umbl_rs.tops_engine import compute_top_signals
from umbl_rs.bottoms_engine import compute_bottom_signals


def sim_levered_next_open(ohlcv: pd.DataFrame, tqqq_ohlcv: pd.DataFrame, w_qqq: pd.Series, w_tqqq: pd.Series, cash_ret: pd.Series, friction_bps: float = 10.0):
    df = ohlcv[["Open", "Close"]].copy()
    o = df["Open"].values
    c = df["Close"].values
    rf = cash_ret.reindex(df.index).fillna(0.0).values

    # Real TQQQ where available (Feb 2010+), else synthetic 3x QQQ minus 0.95% annual ER
    tq = tqqq_ohlcv[["Open", "Close"]].reindex(df.index)
    tq_o = tq["Open"].values
    tq_c = tq["Close"].values

    wq = w_qqq.reindex(df.index).fillna(0.0).values
    wt = w_tqqq.reindex(df.index).fillna(0.0).values
    n = len(df)
    eq = np.ones(n)
    prev_wq, prev_wt = 0.0, 0.0
    fric = friction_bps / 10000.0

    for t in range(1, n):
        # Strictly causal: signals from t-1 executed at Open(t)
        cur_wq, cur_wt = wq[t - 1], wt[t - 1]
        prev_wc = max(0.0, 1.0 - prev_wq - prev_wt)
        cur_wc = max(0.0, 1.0 - cur_wq - cur_wt)

        # Overnight return Close(t-1) -> Open(t) on previous weights
        q_on = o[t] / c[t - 1] - 1.0
        q_id = c[t] / o[t] - 1.0
        if np.isfinite(tq_o[t]) and np.isfinite(tq_c[t - 1]) and np.isfinite(tq_c[t]) and tq_c[t - 1] > 0 and tq_o[t] > 0:
            t_on = tq_o[t] / tq_c[t - 1] - 1.0
            t_id = tq_c[t] / tq_o[t] - 1.0
        else:
            t_on = 3.0 * q_on - (0.0095 / 252.0) * 0.5
            t_id = 3.0 * q_id - (0.0095 / 252.0) * 0.5

        r_on = prev_wq * q_on + prev_wt * t_on + prev_wc * (rf[t] * 0.5)
        turn = abs(cur_wq - prev_wq) + abs(cur_wt - prev_wt)
        r_id = cur_wq * q_id + cur_wt * t_id + cur_wc * (rf[t] * 0.5)
        eq[t] = eq[t - 1] * (1.0 + r_on) * (1.0 - turn * fric) * (1.0 + r_id)
        prev_wq, prev_wt = cur_wq, cur_wt

    s = pd.Series(eq, index=df.index)
    dr = s.pct_change().dropna()
    ex = dr - cash_ret.reindex(dr.index).fillna(0.0)
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = ((s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0) * 100
    mdd = (s / s.cummax() - 1.0).min() * 100
    sh = ex.mean() / ex.std() * np.sqrt(252.0) if ex.std() > 0 else 0.0
    cal = cagr / abs(mdd) if mdd < 0 else 0.0
    exp = (w_qqq + w_tqqq).mean() * 100
    turns = (w_qqq.diff().abs().sum() + w_tqqq.diff().abs().sum()) / yrs
    return cagr, mdd, sh, cal, exp, turns


def main():
    panel = load_panel()
    qqq = panel["targets"]["QQQ"]
    macro = panel["macro"]
    cash_ret = panel["cash_ret"]

    tqqq = yf.download("TQQQ", start="2010-01-01", interval="1d", auto_adjust=True, progress=False)
    if isinstance(tqqq.columns, pd.MultiIndex):
        tqqq.columns = tqqq.columns.get_level_values(0)
    tqqq.index = pd.to_datetime(tqqq.index).tz_localize(None)

    tops = compute_top_signals(qqq, macro)
    bots = compute_bottom_signals(qqq, macro)
    c = qqq["Close"]
    sma200 = c.rolling(200, min_periods=100).mean()
    ema20 = tops["ema20"]
    frag5 = tops["frag_ema5"]
    m5 = tops["m_ema5"]
    ml = tops["model_l"]
    armed70 = frag5.rolling(21).max() >= 70.0
    fast_buy = bots["fast_bottom_buy"].astype(bool)

    idx = qqq.index
    n = len(idx)

    # Strategy 1: Buy & Hold
    w1_q = pd.Series(1.0, index=idx)
    w1_t = pd.Series(0.0, index=idx)

    # Strategy 2: Ultra-Selective Unlevered (Armed Frag>=70 + Close < EMA20 -> Cash; Re-enter Close > EMA20)
    w2_q = np.ones(n)
    in_cash = False
    for i in range(n):
        if not in_cash and armed70.iloc[i] and c.iloc[i] < ema20.iloc[i]:
            in_cash = True
        elif in_cash and c.iloc[i] > ema20.iloc[i]:
            in_cash = False
        w2_q[i] = 0.0 if in_cash else 1.0
    w2_q = pd.Series(w2_q, index=idx)
    w2_t = pd.Series(0.0, index=idx)

    # Strategy 3: Structural SMA200 + Early Top Exit + 50% Pilot Fast Bottom (Unlevered)
    w3_q = np.ones(n)
    state = "LONG"
    for i in range(n):
        above200 = (c.iloc[i] > sma200.iloc[i]) if np.isfinite(sma200.iloc[i]) else True
        early_exit = bool(armed70.iloc[i] and c.iloc[i] < ema20.iloc[i])
        bear_exit = (not above200) and (ml.iloc[i] >= 40 or m5.iloc[i] >= 55)
        if state == "LONG":
            if early_exit or bear_exit:
                state = "CASH"
        elif state == "PILOT50":
            if above200 and ml.iloc[i] < 60:
                state = "LONG"
            elif m5.iloc[i] >= 80 and ml.iloc[i] >= 80:
                state = "CASH"
        elif state == "CASH":
            if above200 and (not early_exit):
                state = "LONG"
            elif fast_buy.iloc[i]:
                state = "PILOT50"
        w3_q[i] = 1.0 if state == "LONG" else (0.5 if state == "PILOT50" else 0.0)
    w3_q = pd.Series(w3_q, index=idx)
    w3_t = pd.Series(0.0, index=idx)

    # Strategy 4: Same as #3 + Modest 20% TQQQ Booster (80% QQQ + 20% TQQQ = 1.4x) ONLY in Clean Green Bull
    clean_bull = (w3_q == 1.0) & (c > sma200) & (frag5 < 55.0) & (ml < 40) & (m5 < 45.0)
    w4_q = np.where(clean_bull, 0.80, w3_q)
    w4_t = np.where(clean_bull, 0.20, 0.0)
    w4_q = pd.Series(w4_q, index=idx)
    w4_t = pd.Series(w4_t, index=idx)

    # Strategy 5: Same as #2 (Ultra-Selective 94% Exp) + 15% TQQQ in Clean Green Bull
    clean_bull2 = (w2_q == 1.0) & (c > sma200) & (frag5 < 55.0) & (ml < 40) & (m5 < 45.0)
    w5_q = pd.Series(np.where(clean_bull2, 0.85, w2_q), index=idx)
    w5_t = pd.Series(np.where(clean_bull2, 0.15, 0.0), index=idx)

    strats = [
        ("1. QQQ Buy & Hold (100% QQQ)", w1_q, w1_t),
        ("2. Unlevered: Armed REDWARN + <EMA20 (94% Exp)", w2_q, w2_t),
        ("3. Unlevered: SMA200 + EarlyTop + 50% FastBot", w3_q, w3_t),
        ("4. #3 + 20% TQQQ Booster in Clean Green Bull", w4_q, w4_t),
        ("5. #2 + 15% TQQQ Booster in Clean Green Bull", w5_q, w5_t),
    ]

    for lbl, sl in [("IS (2008-2019)", slice(IS_START, IS_END)), ("UNTOUCHED OOS (2020-2026)", slice(OOS_START, None)), ("FULL 19Y (2008-2026)", slice(IS_START, None))]:
        print(f"\n--- {lbl} (Strict Next-Open, Real TQQQ / 3x Pre-2010, Real ^IRX Cash, 10bps) ---")
        sub_q = qqq.loc[sl]
        sub_rf = cash_ret.loc[sl]
        for name, wq, wt in strats:
            cagr, mdd, sh, cal, exp, tr = sim_levered_next_open(sub_q, tqqq, wq.loc[sl], wt.loc[sl], sub_rf)
            print(f"  {name:<47} | CAGR={cagr:5.2f}% | MaxDD={mdd:6.2f}% | Sharpe={sh:4.2f} | Calmar={cal:4.2f} | Exp={exp:5.1f}% | Trn/Y={tr:4.1f}")


if __name__ == "__main__":
    main()

