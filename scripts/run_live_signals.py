"""
Live UMB-L-DC v2.0 Engine (EMA-Smoothed Model U_ZeroMA_v2 + Model M_EMA5 + Leading Fragility RED WARN)
======================================================================================================
Upgrades over v1:
  1. Zero Hardcoded Bars: Fetches live daily OHLCV & macro series directly via yfinance.
  2. Model U (U_ZeroMA_v2, EMA-3 Smoothed): Zero 200D/50D moving averages.
       - 35% Vol-Scaled TSMOM (63D & 126D)
       - 25% 126D Donchian Channel Position
       - 20% VIX / VIX3M Term Structure & VIX Level
       - 20% Duration-Matched Credit (HYG / LQD)
     Thresholds: Exit < 42% | Re-Entry >= 52% (hysteresis band).
  3. Model M (M_EMA5, Causal EMA-5 Smoothed):
       - 7-factor cascade hazard sigmoid smoothed with causal EMA-5 (cuts turnover in half,
         eliminates 1-day VIX jitter). Thresholds: Warn >= 70% | Emergency >= 85%.
  4. Model B (Bottom Capitulation Reversal, >= 40% fires GREEN REVERSAL).
  5. Model L (5-Pillar Institutional Liquidation Tally, equal-weight 20/20/20/20/20 using HYG/LQD).
  6. Leading Fragility RED WARN (5-pillar EMA-5 & EMA-10 smoothed + Close < EMA-20 confirmation).
  7. Model DC (Dead-Cat Bounce Gate: dM_EMA5/dt <= 0, L < 60, HYG/LQD 3D >= -0.2%, Upper Wick <= 0.35).
"""
import argparse
import json
import shutil
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MIRROR_DATA_DIR = Path("__DISABLED__")


def fetch_ohlcv(ticker: str, period: str = "3y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def zscore_rolling(s: pd.Series, win: int = 252) -> pd.Series:
    mu = s.rolling(win, min_periods=60).mean()
    sd = s.rolling(win, min_periods=60).std().replace(0, np.nan)
    return ((s - mu) / sd).fillna(0.0)


def fetch_macro_panel(period: str = "3y") -> pd.DataFrame:
    tickers = {
        "^VIX": "VIX",
        "^VIX3M": "VIX3M",
        "HYG": "HYG",
        "LQD": "LQD",
        "IEF": "IEF",
        "XLY": "XLY",
        "XLP": "XLP",
        "XLU": "XLU",
        "SPY": "SPY",
        "RSP": "RSP",
        "IWM": "IWM",
        "SMH": "SMH",
        "QQQ": "QQQ_MKT",
        "^TNX": "TNX",
    }
    cols = []
    for tk, name in tickers.items():
        s = fetch_ohlcv(tk, period=period)["Close"].rename(name)
        cols.append(s)
    return pd.concat(cols, axis=1).ffill()


def compute_symbol_umb_v2(symbol: str, px_df: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
    df = px_df[["Open", "High", "Low", "Close", "Volume"]].join(macro_df, how="inner").dropna()
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    ret1 = c.pct_change().fillna(0.0)

    vix = df["VIX"]
    term_ratio = df["VIX"] / df["VIX3M"].replace(0, np.nan)
    hyg_lqd = df["HYG"] / df["LQD"].replace(0, np.nan)
    hyg_ief = df["HYG"] / df["IEF"].replace(0, np.nan)
    canary = df["XLY"] / df["XLP"].replace(0, np.nan)
    util = df["XLU"] / df["SPY"].replace(0, np.nan)

    ema10 = c.ewm(span=10, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    sma50 = c.rolling(50, min_periods=20).mean()
    sma200 = c.rolling(200, min_periods=50).mean()
    dist_200 = (c / sma200 - 1.0) * 100.0

    # ---------------------------------------------------------
    # 1. Model U (U_ZeroMA_v2, EMA-3 Smoothed — ZERO 200D/50D MA)
    # ---------------------------------------------------------
    rv63 = ret1.rolling(63, min_periods=21).std().replace(0, np.nan) * np.sqrt(252.0)
    tsmom_63 = np.log(c / c.shift(63)) / (rv63 * np.sqrt(63.0 / 252.0))
    tsmom_126 = np.log(c / c.shift(126)) / (rv63 * np.sqrt(126.0 / 252.0))
    comp_tsmom = np.clip(50.0 + (0.45 * tsmom_63 + 0.55 * tsmom_126) * 28.0, 0.0, 100.0)

    hi126 = h.rolling(126, min_periods=40).max()
    lo126 = l.rolling(126, min_periods=40).min()
    comp_donchian = np.clip((c - lo126) / (hi126 - lo126).replace(0, np.nan) * 100.0, 0.0, 100.0)

    s_vol_term = np.clip((1.05 - term_ratio) / 0.20 * 100.0, 0.0, 100.0)
    s_vix_lvl = np.clip((32.0 - vix) / 18.0 * 100.0, 0.0, 100.0)
    comp_vol = 0.70 * s_vol_term + 0.30 * s_vix_lvl

    hl_mom = 0.5 * np.log(hyg_lqd / hyg_lqd.shift(21)) + 0.5 * np.log(hyg_lqd / hyg_lqd.shift(63))
    comp_cred = np.clip(50.0 + zscore_rolling(hl_mom, 252) * 25.0, 0.0, 100.0)

    u_raw = 0.35 * comp_tsmom + 0.25 * comp_donchian + 0.20 * comp_vol + 0.20 * comp_cred
    model_u = u_raw.ewm(span=3, adjust=False).mean()

    # ---------------------------------------------------------
    # 2. Model M (M_EMA5 — Causal EMA-5 Smoothed Downside Cascade Hazard)
    # ---------------------------------------------------------
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    pos_20d = ((c - l.rolling(20).min()) / (h.rolling(20).max() - l.rolling(20).min()).replace(0, np.nan)).fillna(0.5)

    hyg_ief_z = (hyg_ief - hyg_ief.rolling(50, min_periods=10).mean()) / hyg_ief.rolling(50, min_periods=10).std().replace(0, 1.0)
    canary_z = (canary - canary.rolling(50, min_periods=10).mean()) / canary.rolling(50, min_periods=10).std().replace(0, 1.0)
    hl = np.where(h - l <= 1e-6, 1.0, h - l)
    clv_daily = pd.Series(((c - l) - (h - c)) / hl, index=c.index)
    clv_ema5 = clv_daily.ewm(span=5, adjust=False).mean().fillna(0.0)
    upper_wick = pd.Series((h - np.maximum(c, o)) / hl, index=c.index)

    m_raw_sum = (
        np.maximum(0.0, (term_ratio - 0.95) / 0.15) * 2.0
        + np.maximum(0.0, (vix - 20.0) / 10.0) * 1.5
        + np.maximum(0.0, -hyg_ief_z) * 1.5
        + np.maximum(0.0, -clv_ema5) * 1.5
        + np.maximum(0.0, (0.50 - pos_20d) * 2.0) * 1.5
        + (c < sma50).astype(float) * 1.0
        + (c < sma200).astype(float) * 1.5
        + np.maximum(0.0, -canary_z) * 1.5
    )
    model_m_raw = (1.0 / (1.0 + np.exp(-(m_raw_sum - 6.5) / 2.0))) * 100.0
    model_m = model_m_raw.ewm(span=5, adjust=False).mean()
    dM_dt = model_m.diff(1)

    # ---------------------------------------------------------
    # 3. Model B (Bottom Capitulation Reversal Score)
    # ---------------------------------------------------------
    delta = c.diff()
    gain = delta.where(delta > 0, 0.0).rolling(5).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(5).mean()
    rsi5 = (100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))).fillna(50.0)
    z20_str = (c - ema20) / atr14.replace(0, np.nan)

    rvol20 = v / (v.rolling(20, min_periods=1).mean() + 1.0)
    rvol20_max5 = rvol20.rolling(5, min_periods=1).max()
    tp = (h + l + c) / 3.0
    pv = tp * v
    fr_vwap_flush5 = pv.rolling(5, min_periods=1).sum() / (v.rolling(5, min_periods=1).sum() + 1.0)
    low_arr, pv_arr, v_arr = l.values, pv.values, v.values
    trough_vwap = np.zeros(len(c))
    for i in range(len(c)):
        s_i = max(0, i - 4)
        t_i = s_i + np.argmin(low_arr[s_i : i + 1])
        trough_vwap[i] = pv_arr[t_i : i + 1].sum() / max(1.0, v_arr[t_i : i + 1].sum())
    fr_vwap_trough = pd.Series(trough_vwap, index=c.index)

    b_raw_sum = (
        np.maximum(0.0, (20.0 - rsi5) / 15.0) * 2.5
        + np.maximum(0.0, (-z20_str - 1.5) / 1.5) * 2.0
        + np.maximum(0.0, (0.15 - pos_20d) / 0.15) * 2.5
        + np.maximum(0.0, (-dist_200 - 5.0) / 10.0) * 2.0
        + np.where(rvol20_max5 >= 1.50, 2.5, np.where(rvol20_max5 >= 1.25, 1.5, 0.0))
        + np.where((c >= fr_vwap_trough) & (c >= fr_vwap_flush5 * 0.995), 2.0, 0.0)
        + np.where((clv_daily > 0.0) | (clv_ema5 > 0.0), 1.5, 0.0)
        + np.where(canary_z > -0.50, 2.0, 0.0)
        + np.where((vix < vix.shift(1)) & (vix.shift(1) > 20.0), 2.5, 0.0)
        + np.maximum(0.0, (term_ratio - 1.05) / 0.15) * 3.0
    )
    model_b = np.clip((b_raw_sum / 25.5) * 100.0, 0.0, 100.0)

    # ---------------------------------------------------------
    # 4. Model L (5-Pillar Liquidation Tally, Equal-Weight w/ Duration-Matched HYG/LQD)
    # ---------------------------------------------------------
    dn_v = pd.Series(np.where(ret1 < 0, v, 0.0), index=c.index).rolling(10).sum()
    up_v = pd.Series(np.where(ret1 > 0, v, 0.0), index=c.index).rolling(10).sum()
    p1 = ((canary < canary.rolling(50).mean()) & (canary.pct_change(10) < -0.015)).astype(int) * 20
    p2 = ((hyg_lqd < hyg_lqd.rolling(50).mean()) & (hyg_lqd.pct_change(10) < -0.008)).astype(int) * 20
    p3 = ((util > util.rolling(20).mean()) & (util.pct_change(10) > 0.015)).astype(int) * 20
    p4 = (df["IEF"].pct_change(10) > 0.015).astype(int) * 20
    p5 = (dn_v > up_v * 1.25).astype(int) * 20
    model_l = p1 + p2 + p3 + p4 + p5

    # ---------------------------------------------------------
    # 5. Leading Fragility RED SWAN (Clipped +/-2.5s + 4/5 Day-0 Broad Stress + EMA-20 Confirm)
    # ---------------------------------------------------------
    f1 = (-0.5 * zscore_rolling(np.log((df["RSP"] / df["SPY"]) / (df["RSP"] / df["SPY"]).shift(42)))
          - 0.5 * zscore_rolling(np.log((df["IWM"] / df["QQQ_MKT"]) / (df["IWM"] / df["QQQ_MKT"]).shift(42)))).clip(-2.5, 2.5)
    f2 = zscore_rolling(df["TNX"] - df["TNX"].shift(42)).clip(-2.5, 2.5)
    f3 = (-0.6 * zscore_rolling(np.log(hyg_lqd / hyg_lqd.shift(21)))
          - 0.4 * zscore_rolling(np.log((df["SMH"] / df["QQQ_MKT"]) / (df["SMH"] / df["QQQ_MKT"]).shift(21)))).clip(-2.5, 2.5)
    f4 = (0.5 * zscore_rolling(np.log(util / util.shift(21)))
          + 0.5 * zscore_rolling(np.log((df["XLP"] / df["XLY"]) / (df["XLP"] / df["XLY"]).shift(21)))).clip(-2.5, 2.5)
    f5 = zscore_rolling(np.log(vix / vix.shift(21))).clip(-2.5, 2.5)
    frag_pillars = sum((p >= 0.5).astype(int) for p in (f1, f2, f3, f4, f5))
    frag_raw = np.clip(50.0 + (0.25 * f1 + 0.20 * f2 + 0.20 * f3 + 0.20 * f4 + 0.15 * f5) * 25.0, 0.0, 100.0)
    frag_ema5 = frag_raw.ewm(span=5, adjust=False).mean()
    frag_ema10 = frag_raw.ewm(span=10, adjust=False).mean()
    dd63 = c / c.rolling(63, min_periods=20).max().replace(0, np.nan) - 1.0
    red_swan_4of5_day0 = (dd63 >= -0.05) & (frag_ema5 >= 70.0) & (frag_pillars >= 4)
    red_swan_model_cooling = (frag_ema5 < 55.0) & (term_ratio < 0.90) & (c > ema20)
    # Causal Red Swan Active / Invalidated tracker (cancels on Model Cooling or +7% hard cap)
    rs_on_arr, rs_inv_arr = np.zeros(len(c), dtype=bool), np.zeros(len(c), dtype=bool)
    rs_on, rs_px, rs_age = False, 0.0, 0
    for i in range(len(c)):
        if rs_on:
            rs_age += 1
            if bool(red_swan_model_cooling.iloc[i]) or (float(c.iloc[i]) >= rs_px * 1.07):
                rs_inv_arr[i] = True
                rs_on = False
            elif rs_age > 21:
                rs_on = False
        if bool(red_swan_4of5_day0.iloc[i]) and not rs_on:
            rs_on, rs_px, rs_age = True, float(c.iloc[i]), 0
        rs_on_arr[i] = rs_on
    red_warn_armed = pd.Series(rs_on_arr, index=c.index, dtype=bool)
    red_swan_invalidated = pd.Series(rs_inv_arr, index=c.index, dtype=bool)

    # ---------------------------------------------------------
    # 6. Model DC (Dead-Cat Bounce Gate) & Upgraded Green Arrow Macro Guards
    # ---------------------------------------------------------
    cred_3d = hyg_lqd.pct_change(3) * 100.0
    dc_cleared = (dM_dt <= 0.0) & (model_l < 60) & (cred_3d >= -0.20) & (upper_wick <= 0.35)
    tnx_21d = df["TNX"].diff(21).fillna(0.0)
    green_macro_guard = (vix < 45.0) & ((vix < 25.0) | (tnx_21d <= 0.10))
    green_bottom_fire = (model_b >= 40.0) & dc_cleared & (c >= o) & green_macro_guard
    green_arrow_tier = pd.Series(
        np.where(green_bottom_fire & (vix < 25.0), 1, np.where(green_bottom_fire, 2, 0)),
        index=c.index,
        dtype=int,
    )
    # Causal Green Arrow Invalidation: Close < 3D Washout Low OR Day+10 Time-Stop (still red) OR Model Re-Break
    low_3d = l.rolling(3, min_periods=1).min()
    g_on_arr, g_inv_arr = np.zeros(len(c), dtype=bool), np.zeros(len(c), dtype=bool)
    g_on, g_px, g_stop, g_age = False, 0.0, 0.0, 0
    for i in range(len(c)):
        if g_on:
            g_age += 1
            if (float(c.iloc[i]) < g_stop) or (g_age == 10 and float(c.iloc[i]) < g_px) or (int(model_l.iloc[i]) >= 80 and float(model_m.iloc[i]) >= 80.0):
                g_inv_arr[i] = True
                g_on = False
            elif g_age > 21:
                g_on = False
        if bool(green_bottom_fire.iloc[i]) and not g_on:
            g_on, g_px, g_stop, g_age = True, float(c.iloc[i]), float(low_3d.iloc[i]), 0
        g_on_arr[i] = g_on
    green_active = pd.Series(g_on_arr, index=c.index, dtype=bool)
    green_invalidated = pd.Series(g_inv_arr, index=c.index, dtype=bool)

    out = pd.DataFrame({
        "Close": c,
        "Ret1D": ret1 * 100.0,
        "EMA10": ema10,
        "EMA20": ema20,
        "U_ZeroMA_v2": model_u,
        "M_EMA5": model_m,
        "M_Raw": model_m_raw,
        "dM_EMA5": dM_dt,
        "B": model_b,
        "L": model_l,
        "Frag_EMA5": frag_ema5,
        "Frag_EMA10": frag_ema10,
        "Frag_Pillars": frag_pillars,
        "RedSwan_4of5_Day0": red_swan_4of5_day0,
        "RedSwan_Invalidated": red_swan_invalidated,
        "RedWarn_Armed": red_warn_armed,
        "DC_Cleared": dc_cleared,
        "Green_Macro_Guard": green_macro_guard,
        "Green_Arrow_Tier": green_arrow_tier,
        "Green_Active": green_active,
        "Green_Invalidated": green_invalidated,
        "VIX": vix,
        "VIX_3M": term_ratio,
        "Cred3D": cred_3d,
        "RSI5": rsi5,
    }, index=c.index)
    return out


def classify_regime(row: pd.Series) -> tuple[str, str]:
    u_v = float(row["U_ZeroMA_v2"])
    m_v = float(row["M_EMA5"])
    b_v = float(row["B"])
    l_v = int(row["L"])
    dc_ok = bool(row["DC_Cleared"])
    c_px = float(row["Close"])
    e20 = float(row["EMA20"])
    rw_armed = bool(row["RedWarn_Armed"])

    if b_v >= 40.0 and dc_ok:
        return "GREEN REVERSAL (Confirmed Bottom)", "RE-ENTER LONG (DC Cleared)"
    if m_v >= 85.0 or l_v >= 80:
        return "RED CASCADE (Emergency Waterfall)", "100% CASH / DEFENSIVE"
    if (m_v >= 70.0 or u_v < 42.0) or (rw_armed and c_px < e20):
        return "ORANGE/RED DEFENSIVE (Trend/EMA20 Broken)", "CASH / WAIT FOR DC CLEAR"
    if u_v >= 52.0 and m_v < 45.0 and l_v < 40:
        return "CYAN BULL (Zero-MA Trend Confirmed)", "100% LONG (+TQQQ Booster)"
    return "NEUTRAL / BUFFER (42-52% U or 45-70% M)", "50% CORE / NO LEVERAGE"


def compute_umb_scores(symbols=None, days: int = 7):
    if symbols is None:
        symbols = ["QQQ", "SPY", "GOOG"]
    macro = fetch_macro_panel(period="3y")
    snapshot = {"version": "UMB-L-DC_v2.0_EMA", "symbols": {}}

    for sym in symbols:
        px = fetch_ohlcv(sym, period="3y")
        res = compute_symbol_umb_v2(sym, px, macro).dropna(subset=["U_ZeroMA_v2", "M_EMA5"])
        tail = res.iloc[-days:]

        print("\n" + "=" * 142)
        print(f"  {sym} UMB-L-DC v2.0 (EMA-BASED: U_ZeroMA_v2 [EMA3] + M_EMA5 + Fragility EMA5/10) — through {tail.index[-1].strftime('%Y-%m-%d')}")
        print("=" * 142)
        rows = []
        for d, r in tail.iterrows():
            st, pos = classify_regime(r)
            rows.append({
                "Date": d.strftime("%Y-%m-%d"),
                "Close": f"${r['Close']:6.2f}",
                "1D%": f"{r['Ret1D']:+5.2f}%",
                "U_v2%": f"{r['U_ZeroMA_v2']:4.1f}%",
                "M_EMA5": f"{r['M_EMA5']:4.1f}%",
                "dM": f"{r['dM_EMA5']:+5.1f}",
                "B%": f"{r['B']:4.1f}%",
                "L": f"{int(r['L']):3d}",
                "Frag5/10": f"{r['Frag_EMA5']:4.1f}/{r['Frag_EMA10']:4.1f}",
                "DC": "OK" if r["DC_Cleared"] else "WAIT",
                "Regime": st,
            })
        print(pd.DataFrame(rows).to_string(index=False))

        last = tail.iloc[-1]
        st_last, pos_last = classify_regime(last)
        snapshot["as_of_date"] = tail.index[-1].strftime("%Y-%m-%d")
        snapshot["symbols"][sym] = {
            "close": round(float(last["Close"]), 2),
            "ema10": round(float(last["EMA10"]), 2),
            "ema20": round(float(last["EMA20"]), 2),
            "u_zeroma_v2_ema3": round(float(last["U_ZeroMA_v2"]), 2),
            "m_ema5": round(float(last["M_EMA5"]), 2),
            "m_raw": round(float(last["M_Raw"]), 2),
            "dm_ema5": round(float(last["dM_EMA5"]), 2),
            "model_b": round(float(last["B"]), 2),
            "model_l": int(last["L"]),
            "frag_ema5": round(float(last["Frag_EMA5"]), 2),
            "frag_ema10": round(float(last["Frag_EMA10"]), 2),
            "frag_pillars": int(last["Frag_Pillars"]),
            "red_swan_4of5_day0": bool(last["RedSwan_4of5_Day0"]),
            "red_swan_invalidated": bool(last["RedSwan_Invalidated"]),
            "red_warn_armed": bool(last["RedWarn_Armed"]),
            "dc_cleared": bool(last["DC_Cleared"]),
            "green_macro_guard": bool(last["Green_Macro_Guard"]),
            "green_arrow_tier": int(last["Green_Arrow_Tier"]),
            "green_active": bool(last["Green_Active"]),
            "green_invalidated": bool(last["Green_Invalidated"]),
            "regime": st_last,
            "posture": pos_last,
        }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DATA_DIR / "umb_l_dc_live.json"
    out_file.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    if MIRROR_DATA_DIR.exists():
        shutil.copy2(out_file, MIRROR_DATA_DIR / "umb_l_dc_live.json")
    print(f"\nSaved live v2.0 EMA UMB-L-DC snapshot to {out_file}")
    return snapshot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live UMB-L-DC v2.0 (EMA-Based U & M + Fragility RED WARN)")
    parser.add_argument("--symbols", nargs="+", default=["QQQ", "SPY", "GOOG"])
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    compute_umb_scores(symbols=args.symbols, days=args.days)

