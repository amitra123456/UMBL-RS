"""Cross-instrument Top/Bottom cash-rotation timing engine & benchmark suite.

Compares QQQ, SPY, ^GSPC (SPX), NQ=F (MNQ Futures), and single-stock GOOG
strictly causally across In-Sample (2008-2019) and untouched Out-of-Sample
(2020-present) using both `next_open` and `close` fills (10 bps friction).
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

import numpy as np
import pandas as pd

from umbl_rs.shared_data import (
    IS_END,
    IS_START,
    OOS_START,
    TARGET_TICKERS,
    load_panel,
    run_causal_backtest,
    zscore_causal,
)

DEFAULT_FRICTION_BPS: float = 10.0


# ---------------------------------------------------------------------------
# Strictly Causal Indicator & Regime Primitives
# ---------------------------------------------------------------------------


def compute_regime_features(
    ohlcv_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    ref_spy_close: pd.Series | None = None,
    ref_qqq_close: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute strictly causal Zero-MA Macro Regime features for an instrument.

    All series are aligned to ``ohlcv_df.index`` via forward-fill only (no
    backfill / no lookahead). Includes:
      - ``U_ZeroMA_v2`` (35% TSMOM + 25% 126D Donchian + 20% VIX/VIX3M + 20% HYG/LQD)
      - ``M_EMA5`` and ``dM_EMA5`` (EMA-5 smoothed crash hazard & 1D slope)
      - ``Model_L`` (5-pillar liquidation tally with duration-matched HYG/LQD)
      - ``Fragility`` & ``Armed_RED_WARN`` (5-pillar leading fragility >= 70 near highs)
      - ``EMA20``, ``SMA200``, ``hyg_lqd_3d``
    """
    idx = ohlcv_df.index
    px = ohlcv_df[["Open", "High", "Low", "Close", "Volume"]].astype("float64").copy()
    mac = macro_df.reindex(idx).ffill()

    o, h, l, c, v = px["Open"], px["High"], px["Low"], px["Close"], px["Volume"]
    ret1 = c.pct_change().fillna(0.0)
    hl = (h - l).where((h - l) > 1e-6, 1.0)

    vix = mac["^VIX"]
    vix3m = mac["^VIX3M"].replace(0.0, np.nan)
    hyg = mac["HYG"]
    lqd = mac["LQD"].replace(0.0, np.nan)
    ief = mac["IEF"].replace(0.0, np.nan)
    xly = mac["XLY"]
    xlp = mac["XLP"].replace(0.0, np.nan)
    xlu = mac["XLU"]
    rsp = mac["RSP"]
    iwm = mac["IWM"]
    smh = mac["SMH"]
    tnx = mac["^TNX"]

    spy_c = ref_spy_close.reindex(idx).ffill() if ref_spy_close is not None else c
    qqq_c = ref_qqq_close.reindex(idx).ffill() if ref_qqq_close is not None else c

    # Ratios
    term_ratio = vix / vix3m
    hyg_lqd = hyg / lqd
    hyg_ief = hyg / ief
    xly_xlp = xly / xlp
    xlu_spy = xlu / spy_c.replace(0.0, np.nan)

    # 1) U_ZeroMA_v2 (ZERO price moving averages)
    rv63 = ret1.rolling(63, min_periods=21).std(ddof=1).replace(0.0, np.nan) * np.sqrt(252.0)
    tsmom_63 = np.log(c / c.shift(63)) / (rv63 * np.sqrt(63.0 / 252.0))
    tsmom_126 = np.log(c / c.shift(126)) / (rv63 * np.sqrt(126.0 / 252.0))
    comp_tsmom = np.clip(50.0 + (0.45 * tsmom_63 + 0.55 * tsmom_126) * 28.0, 0.0, 100.0)

    hi126 = h.rolling(126, min_periods=40).max()
    lo126 = l.rolling(126, min_periods=40).min()
    comp_donchian = np.clip(
        (c - lo126) / (hi126 - lo126).replace(0.0, np.nan) * 100.0, 0.0, 100.0
    )

    s_vol_term = np.clip((1.05 - term_ratio) / 0.20 * 100.0, 0.0, 100.0)
    s_vix_lvl = np.clip((32.0 - vix) / 18.0 * 100.0, 0.0, 100.0)
    comp_vol = 0.70 * s_vol_term + 0.30 * s_vix_lvl

    hl_mom = 0.5 * np.log(hyg_lqd / hyg_lqd.shift(21)) + 0.5 * np.log(hyg_lqd / hyg_lqd.shift(63))
    comp_cred = np.clip(50.0 + zscore_causal(hl_mom, win=252, min_periods=60).fillna(0.0) * 25.0, 0.0, 100.0)

    u_raw = 0.35 * comp_tsmom + 0.25 * comp_donchian + 0.20 * comp_vol + 0.20 * comp_cred
    u_zeroma_v2 = u_raw.rolling(3, min_periods=1).mean()

    # 2) M_EMA5 (EMA-5 smoothed Model M crash hazard)
    sma50 = c.rolling(50, min_periods=20).mean()
    sma200 = c.rolling(200, min_periods=50).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    hi20 = h.rolling(20, min_periods=5).max()
    lo20 = l.rolling(20, min_periods=5).min()
    pos_20d = ((c - lo20) / (hi20 - lo20).replace(0.0, np.nan)).fillna(0.5)

    hyg_ief_z = zscore_causal(hyg_ief, win=50, min_periods=10).fillna(0.0)
    canary_z = zscore_causal(xly_xlp, win=50, min_periods=10).fillna(0.0)
    clv_ema5 = (((c - l) - (h - c)) / hl).ewm(span=5, adjust=False).mean().fillna(0.0)

    m_score = (
        np.maximum(0.0, (term_ratio - 0.95) / 0.15) * 2.0
        + np.maximum(0.0, (vix - 20.0) / 10.0) * 1.5
        + np.maximum(0.0, -hyg_ief_z) * 1.5
        + np.maximum(0.0, -clv_ema5) * 1.5
        + np.maximum(0.0, (0.50 - pos_20d) * 2.0) * 1.5
        + (c < sma50).astype("float64") * 1.0
        + (c < sma200).astype("float64") * 1.5
        + np.maximum(0.0, -canary_z) * 1.5
    )
    m_raw = (1.0 / (1.0 + np.exp(-(m_score - 6.5) / 2.0))) * 100.0
    m_ema5 = m_raw.ewm(span=5, adjust=False).mean()
    dm_ema5 = m_ema5.diff(1).fillna(0.0)

    # 3) Model L [HYG/LQD] (5-pillar institutional liquidation tally, 0-100)
    p1_l = ((xly_xlp < xly_xlp.rolling(50, min_periods=20).mean()) & (xly_xlp.pct_change(10) < -0.015)).astype(int) * 20
    p2_l = ((hyg_lqd < hyg_lqd.rolling(50, min_periods=20).mean()) & (hyg_lqd.pct_change(10) < -0.008)).astype(int) * 20
    p3_l = ((xlu_spy > xlu_spy.rolling(20, min_periods=10).mean()) & (xlu_spy.pct_change(10) > 0.015)).astype(int) * 20
    p4_l = (ief.pct_change(10) > 0.015).astype(int) * 20

    # Down-volume vs up-volume pillar (safe if volume has occasional 0 bars)
    v_eff = v.replace(0.0, np.nan).ffill().fillna(1.0)
    dn_v = pd.Series(np.where(ret1 < 0.0, v_eff, 0.0), index=idx).rolling(10, min_periods=5).sum()
    up_v = pd.Series(np.where(ret1 > 0.0, v_eff, 0.0), index=idx).rolling(10, min_periods=5).sum()
    p5_l = (dn_v > up_v * 1.25).astype(int) * 20
    model_l = (p1_l + p2_l + p3_l + p4_l + p5_l).astype("float64")

    # 4) 5-Pillar Leading Fragility & Armed RED WARN (20-day armed window near highs)
    rsp_spy = rsp / spy_c.replace(0.0, np.nan)
    iwm_qqq = iwm / qqq_c.replace(0.0, np.nan)
    smh_qqq = smh / qqq_c.replace(0.0, np.nan)
    xlp_xly = xlp / xly.replace(0.0, np.nan)

    f1 = -0.5 * zscore_causal(np.log(rsp_spy / rsp_spy.shift(42)), 252, 60).fillna(0.0) - 0.5 * zscore_causal(
        np.log(iwm_qqq / iwm_qqq.shift(42)), 252, 60
    ).fillna(0.0)
    f2 = zscore_causal(tnx - tnx.shift(42), 252, 60).fillna(0.0)
    f3 = -0.6 * zscore_causal(np.log(hyg_lqd / hyg_lqd.shift(21)), 252, 60).fillna(0.0) - 0.4 * zscore_causal(
        np.log(smh_qqq / smh_qqq.shift(21)), 252, 60
    ).fillna(0.0)
    f4 = 0.5 * zscore_causal(np.log(xlu_spy / xlu_spy.shift(21)), 252, 60).fillna(0.0) + 0.5 * zscore_causal(
        np.log(xlp_xly / xlp_xly.shift(21)), 252, 60
    ).fillna(0.0)
    f5 = zscore_causal(np.log(vix / vix.shift(21)), 252, 60).fillna(0.0)

    raw_frag = 0.25 * f1 + 0.20 * f2 + 0.20 * f3 + 0.20 * f4 + 0.15 * f5
    fragility = np.clip(50.0 + raw_frag * 25.0, 0.0, 100.0).ewm(span=5, adjust=False).mean()

    dd_63 = c / c.rolling(63, min_periods=20).max() - 1.0
    red_warn_trigger = (dd_63 >= -0.05) & (fragility >= 70.0)
    armed_red_warn = red_warn_trigger.rolling(20, min_periods=1).max().fillna(0.0) > 0.5

    hyg_lqd_3d = hyg_lqd.pct_change(3).fillna(0.0)

    return pd.DataFrame(
        {
            "Close": c,
            "EMA20": ema20,
            "SMA200": sma200,
            "U_ZeroMA_v2": u_zeroma_v2,
            "M_EMA5": m_ema5,
            "dM_EMA5": dm_ema5,
            "Model_L": model_l,
            "Fragility": fragility,
            "Armed_RED_WARN": armed_red_warn,
            "hyg_lqd_3d": hyg_lqd_3d,
        },
        index=idx,
    )


def zero_ma_macro_weights(
    ohlcv_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    ref_spy_close: pd.Series | None = None,
    ref_qqq_close: pd.Series | None = None,
) -> pd.Series:
    """Generate strictly causal 0/1 cash-rotation weights for Zero-MA Macro Regime.

    Exit to cash (w=0) when ANY of:
      - ``U_ZeroMA_v2 < 42.0`` (structural breakdown)
      - ``M_EMA5 >= 85.0`` (emergency crash cascade)
      - ``Model_L >= 80.0`` (institutional liquidation)
      - ``Armed_RED_WARN`` AND ``Close < EMA20`` (early top confirmation)

    Re-enter equity (w=1) when Dead-Cat Gate is clear (``Model_L < 60``,
    ``M_EMA5 < 70``, ``hyg_lqd_3d >= -0.002``) AND ``U_ZeroMA_v2 >= 52.0``
    (canonical 42 -> 52 hysteresis band) AND (not ``Armed_RED_WARN`` or ``Close > EMA20``).
    """
    feat = compute_regime_features(
        ohlcv_df, macro_df, ref_spy_close=ref_spy_close, ref_qqq_close=ref_qqq_close
    )
    n = len(feat)
    w = np.ones(n, dtype="float64")

    c = feat["Close"].to_numpy()
    ema20 = feat["EMA20"].to_numpy()
    u = feat["U_ZeroMA_v2"].to_numpy()
    m = feat["M_EMA5"].to_numpy()
    ml = feat["Model_L"].to_numpy()
    armed = feat["Armed_RED_WARN"].to_numpy()
    hl3 = feat["hyg_lqd_3d"].to_numpy()

    state = 1.0  # start invested once valid
    for i in range(n):
        if np.isnan(u[i]) or np.isnan(m[i]) or np.isnan(ema20[i]):
            w[i] = 1.0
            continue

        exit_trig = (
            (u[i] < 42.0)
            or (m[i] >= 85.0)
            or (ml[i] >= 80.0)
            or (armed[i] and (c[i] < ema20[i]))
        )
        dc_clear = (ml[i] < 60.0) and (m[i] < 70.0) and (hl3[i] >= -0.002)
        reentry_trig = (
            dc_clear
            and (u[i] >= 52.0)
            and ((not armed[i]) or (c[i] > ema20[i]))
        )

        if state > 0.5:
            if exit_trig:
                state = 0.0
        else:
            if reentry_trig and not exit_trig:
                state = 1.0

        w[i] = state

    return pd.Series(w, index=feat.index, name="ZeroMA_Macro_Regime")


def sma200_weights(ohlcv_df: pd.DataFrame) -> pd.Series:
    """Plain Close > SMA200 binary timing signal (strictly causal)."""
    c = ohlcv_df["Close"].astype("float64")
    sma200 = c.rolling(200, min_periods=50).mean()
    w = (c > sma200).astype("float64")
    w = w.where(sma200.notna(), 1.0)
    w.name = "Close_gt_SMA200"
    return w


def goog_hybrid_weights(
    goog_df: pd.DataFrame,
    qqq_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    spy_close: pd.Series,
) -> pd.Series:
    """Hybrid single-stock GOOG timing: Macro Regime + GOOG/QQQ RS + Idiosyncratic Guard.

    Rules (strictly causal):
      1. Macro Regime Gate: QQQ Zero-MA Macro Regime must be Risk-On (w_macro == 1).
      2. Idiosyncratic Breakdown Guard: Even if macro is Risk-On, step to cash if
         GOOG breaks its own EMA20 AND shows severe idiosyncratic deterioration:
           - GOOG/QQQ 21D relative momentum z-score < -1.25 AND 63D RS < 0, OR
           - GOOG drawdown from 63D high < -12% while below EMA20, OR
           - GOOG own U_ZeroMA_v2 < 35.0.
      3. Re-entry from idiosyncratic guard: Macro is Risk-On AND GOOG reclaims EMA20
         (or GOOG own U_ZeroMA_v2 >= 50 and RS 21D z-score > -0.5).
    """
    idx = goog_df.index
    w_macro = zero_ma_macro_weights(
        qqq_df, macro_df, ref_spy_close=spy_close, ref_qqq_close=qqq_df["Close"]
    ).reindex(idx).ffill().fillna(1.0)

    g_feat = compute_regime_features(
        goog_df, macro_df, ref_spy_close=spy_close, ref_qqq_close=qqq_df["Close"]
    )
    g_c = goog_df["Close"].astype("float64")
    q_c = qqq_df["Close"].reindex(idx).ffill().astype("float64")

    rs = g_c / q_c.replace(0.0, np.nan)
    rs_21_lr = np.log(rs / rs.shift(21))
    rs_63_lr = np.log(rs / rs.shift(63))
    rs_21_z = zscore_causal(rs_21_lr, win=252, min_periods=60).fillna(0.0)

    g_dd63 = g_c / g_c.rolling(63, min_periods=20).max() - 1.0
    g_ema20 = g_feat["EMA20"]
    g_u = g_feat["U_ZeroMA_v2"]

    n = len(idx)
    w = np.ones(n, dtype="float64")
    wm = w_macro.to_numpy()
    c_arr = g_c.to_numpy()
    ema_arr = g_ema20.to_numpy()
    u_arr = g_u.to_numpy()
    rsz_arr = rs_21_z.to_numpy()
    rs63_arr = rs_63_lr.fillna(0.0).to_numpy()
    dd63_arr = g_dd63.fillna(0.0).to_numpy()

    state = 1.0
    for i in range(n):
        if np.isnan(u_arr[i]) or np.isnan(ema_arr[i]):
            w[i] = wm[i]
            state = wm[i]
            continue

        if wm[i] < 0.5:
            state = 0.0
        else:
            idio_break = (
                (c_arr[i] < ema_arr[i])
                and (
                    ((rsz_arr[i] < -1.25) and (rs63_arr[i] < 0.0))
                    or (dd63_arr[i] < -0.12)
                )
            ) or (u_arr[i] < 35.0)

            idio_recover = (c_arr[i] > ema_arr[i]) or (
                (u_arr[i] >= 50.0) and (rsz_arr[i] > -0.5)
            )

            if state > 0.5:
                if idio_break:
                    state = 0.0
            else:
                if idio_recover and not idio_break:
                    state = 1.0

        w[i] = state

    return pd.Series(w, index=idx, name="GOOG_Hybrid_RS_Guard")


# ---------------------------------------------------------------------------
# Performance & Microstructure Diagnostics
# ---------------------------------------------------------------------------


def compute_trade_win_rate(
    weights: pd.Series,
    daily_returns: pd.Series,
    cash_ret: pd.Series,
) -> tuple[float, float, int]:
    """Return (daily_active_win_rate, round_trip_trade_win_rate, num_trades).

    A round-trip trade is each contiguous span where ``weights > 0.5``.
    A trade is a winner if its compounded return beats compounded cash return
    over the exact same active span.
    """
    w = weights.astype("float64")
    r = daily_returns.reindex(w.index).fillna(0.0)
    cr = cash_ret.reindex(w.index).fillna(0.0)

    active = w > 0.5
    if active.sum() == 0:
        return 0.0, 0.0, 0

    daily_win = float((r[active] > 0.0).mean())

    # Identify contiguous active trade episodes
    in_trade = active.to_numpy()
    r_arr = r.to_numpy()
    cr_arr = cr.to_numpy()

    wins = 0
    total = 0
    i = 0
    n = len(in_trade)
    while i < n:
        if in_trade[i]:
            j = i
            while j < n and in_trade[j]:
                j += 1
            trade_ret = float(np.prod(1.0 + r_arr[i:j]) - 1.0)
            cash_span = float(np.prod(1.0 + cr_arr[i:j]) - 1.0)
            if trade_ret > cash_span:
                wins += 1
            total += 1
            i = j
        else:
            i += 1

    trade_win = float(wins / total) if total > 0 else 0.0
    return daily_win, trade_win, total


def _invoke_signal_fn(
    signal_fn: Callable[..., Any],
    ohlcv_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    symbol: str,
    panel: dict[str, Any],
) -> pd.Series:
    """Invoke a caller-supplied ``signal_fn`` flexibly and extract a weight Series."""
    sig = inspect.signature(signal_fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    n_pos = len(params)

    if n_pos >= 3:
        res = signal_fn(ohlcv_df, macro_df, symbol)
    elif n_pos == 2:
        first_name = params[0].name.lower()
        if "panel" in first_name or "data" in first_name:
            res = signal_fn(panel, symbol)
        else:
            res = signal_fn(ohlcv_df, macro_df)
    else:
        res = signal_fn(ohlcv_df)

    if isinstance(res, pd.DataFrame):
        for col in ("target_weight", "weight", "weights", "signal", "position"):
            if col in res.columns:
                ser = res[col]
                break
        else:
            ser = res.iloc[:, 0]
    elif isinstance(res, pd.Series):
        ser = res
    elif isinstance(res, dict) and "weights" in res:
        ser = pd.Series(res["weights"], index=ohlcv_df.index)
    else:
        ser = pd.Series(res, index=ohlcv_df.index)

    return ser.reindex(ohlcv_df.index).astype("float64").ffill().fillna(0.0)


def compute_gap_diagnostics(panel: dict[str, Any]) -> pd.DataFrame:
    """Quantify overnight gap structure for all 5 instruments over IS and OOS."""
    rows: list[dict[str, Any]] = []
    targets = panel["targets"]

    for sym in TARGET_TICKERS:
        df = targets[sym]
        gap = (df["Open"] / df["Close"].shift(1) - 1.0).dropna()
        intraday = (df["Close"] / df["Open"] - 1.0).dropna()

        for split_name, start, end in (
            ("IS", IS_START, IS_END),
            ("OOS", OOS_START, None),
        ):
            g_s = gap.loc[start:end] if end else gap.loc[start:]
            i_s = intraday.loc[start:end] if end else intraday.loc[start:]
            rows.append(
                {
                    "Instrument": sym,
                    "Split": split_name,
                    "AvgAbsGap_bps": float(g_s.abs().mean() * 1e4),
                    "P95AbsGap_bps": float(g_s.abs().quantile(0.95) * 1e4),
                    "MaxAbsGap_pct": float(g_s.abs().max() * 100.0),
                    "AvgAbsIntraday_bps": float(i_s.abs().mean() * 1e4),
                    "GapShareOfVol": float(
                        g_s.std(ddof=1) / np.sqrt(g_s.var(ddof=1) + i_s.var(ddof=1))
                    ),
                    "ZeroGapDays": int((g_s == 0.0).sum()),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main Export: evaluate_all_instruments
# ---------------------------------------------------------------------------


def evaluate_all_instruments(
    signal_fn: Callable[..., Any] | None = None,
    friction_bps: float = DEFAULT_FRICTION_BPS,
    panel: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Evaluate Top/Bottom cash-rotation timing across QQQ, SPY, ^GSPC, NQ=F, GOOG.

    Parameters
    ----------
    signal_fn : callable, optional
        Optional unified top+bottom signal generator passed by the integrator.
        Supports ``signal_fn(ohlcv_df, macro_df)``,
        ``signal_fn(ohlcv_df, macro_df, symbol)``, or ``signal_fn(panel, symbol)``.
        When provided, evaluated alongside built-in benchmarks as ``Unified_Signal``.
    friction_bps : float, default 10.0
        Transaction cost per unit of turnover in basis points.
    panel : dict, optional
        Pre-loaded output of ``load_panel()``.

    Returns
    -------
    pd.DataFrame
        Summary leaderboard across all 5 instruments, strategies, IS/OOS splits,
        and both ``next_open`` and ``close`` fill modes, including Value-Add vs
        each instrument's own Buy & Hold.
    """
    data = panel if panel is not None else load_panel()
    targets: dict[str, pd.DataFrame] = data["targets"]
    macro: pd.DataFrame = data["macro"]
    cash_ret: pd.Series = data["cash_ret"]

    spy_close = targets["SPY"]["Close"]
    qqq_df = targets["QQQ"]
    qqq_close = qqq_df["Close"]

    # Precompute QQQ pure macro signal once (for GOOG Pure Macro benchmark)
    qqq_macro_w = zero_ma_macro_weights(
        qqq_df, macro, ref_spy_close=spy_close, ref_qqq_close=qqq_close
    )

    records: list[dict[str, Any]] = []

    for sym in TARGET_TICKERS:
        df = targets[sym]

        # Build strategy weight map on FULL 2006-present history (zero warmup loss at IS_START)
        strat_weights: dict[str, pd.Series] = {
            "Buy_Hold": pd.Series(1.0, index=df.index, name="Buy_Hold"),
            "Close_gt_SMA200": sma200_weights(df),
            "ZeroMA_Macro_Regime": zero_ma_macro_weights(
                df, macro, ref_spy_close=spy_close, ref_qqq_close=qqq_close
            ),
        }

        if sym == "GOOG":
            strat_weights["GOOG_Pure_Macro"] = (
                qqq_macro_w.reindex(df.index).ffill().fillna(1.0)
            )
            strat_weights["GOOG_Pure_OwnPrice"] = strat_weights["ZeroMA_Macro_Regime"]
            strat_weights["GOOG_Hybrid_RS_Guard"] = goog_hybrid_weights(
                df, qqq_df, macro, spy_close
            )

        if signal_fn is not None:
            strat_weights["Unified_Signal"] = _invoke_signal_fn(
                signal_fn, df, macro, sym, data
            )

        for split_name, start, end in (
            ("IS", IS_START, IS_END),
            ("OOS", OOS_START, None),
        ):
            df_slice = df.loc[start:end] if end else df.loc[start:]
            cash_slice = cash_ret.reindex(df_slice.index).ffill().fillna(0.0)

            for fill_mode in ("next_open", "close"):
                # Run Buy & Hold first for Value-Add baseline
                bh_w = strat_weights["Buy_Hold"].reindex(df_slice.index)
                bh_bt = run_causal_backtest(
                    df_slice,
                    bh_w,
                    cash_ret=cash_slice,
                    fill_mode=fill_mode,
                    friction_bps=friction_bps,
                )

                for strat_name, full_w in strat_weights.items():
                    w_slice = full_w.reindex(df_slice.index)
                    bt = (
                        bh_bt
                        if strat_name == "Buy_Hold"
                        else run_causal_backtest(
                            df_slice,
                            w_slice,
                            cash_ret=cash_slice,
                            fill_mode=fill_mode,
                            friction_bps=friction_bps,
                        )
                    )
                    daily_wr, trade_wr, n_trades = compute_trade_win_rate(
                        bt["weights"], bt["daily_returns"], cash_slice
                    )

                    records.append(
                        {
                            "Instrument": sym,
                            "Strategy": strat_name,
                            "Split": split_name,
                            "FillMode": fill_mode,
                            "CAGR": bt["CAGR"],
                            "MaxDD": bt["MaxDD"],
                            "Sharpe": bt["Sharpe"],
                            "Calmar": bt["Calmar"],
                            "Exposure": bt["Exposure"],
                            "TurnsPerYear": bt["TurnsPerYear"],
                            "DailyWinRate": daily_wr,
                            "TradeWinRate": trade_wr,
                            "NumTrades": n_trades,
                            "ValAdd_CAGR": bt["CAGR"] - bh_bt["CAGR"],
                            "ValAdd_MaxDD": bt["MaxDD"] - bh_bt["MaxDD"],
                            "ValAdd_Sharpe": bt["Sharpe"] - bh_bt["Sharpe"],
                        }
                    )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# CLI Reporting & Diagnostics
# ---------------------------------------------------------------------------


def _fmt_pct(val: float, signed: bool = False) -> str:
    if pd.isna(val):
        return "   N/A"
    return f"{val * 100:+6.2f}%" if signed else f"{val * 100:6.2f}%"


def print_instrument_report(lb: pd.DataFrame, panel: dict[str, Any]) -> None:
    """Print structured IS/OOS leaderboards, gap slippage, GOOG study, and caveats."""
    core_strats = ["Buy_Hold", "Close_gt_SMA200", "ZeroMA_Macro_Regime"]
    if "Unified_Signal" in lb["Strategy"].unique():
        core_strats.append("Unified_Signal")

    print("=" * 118)
    print("CROSS-INSTRUMENT TOP/BOTTOM CASH-ROTATION LEADERBOARD (Next-Open Fill, 10 bps Friction, ^IRX Cash)")
    print("=" * 118)

    for split in ("IS", "OOS"):
        label = f"IN-SAMPLE ({IS_START} to {IS_END})" if split == "IS" else f"OUT-OF-SAMPLE ({OOS_START} to present)"
        print(f"\n--- {label} ---")
        hdr = (
            f"{'Inst':<6} {'Strategy':<21} | {'CAGR':>7} {'MaxDD':>7} {'Sharpe':>6} {'Calmar':>6} "
            f"| {'Exp':>6} {'Trn/Y':>5} {'TrdWR':>6} {'#Tr':>3} | {'VA_CAGR':>7} {'VA_DD':>7} {'VA_Shp':>6}"
        )
        print(hdr)
        print("-" * len(hdr))
        sub = lb[(lb["Split"] == split) & (lb["FillMode"] == "next_open") & (lb["Strategy"].isin(core_strats))]
        for _, r in sub.iterrows():
            print(
                f"{r['Instrument']:<6} {r['Strategy']:<21} | "
                f"{_fmt_pct(r['CAGR']):>7} {_fmt_pct(r['MaxDD']):>7} {r['Sharpe']:6.2f} {r['Calmar']:6.2f} | "
                f"{r['Exposure']*100:5.1f}% {r['TurnsPerYear']:5.1f} {r['TradeWinRate']*100:5.1f}% {int(r['NumTrades']):3d} | "
                f"{_fmt_pct(r['ValAdd_CAGR'], True):>7} {_fmt_pct(r['ValAdd_MaxDD'], True):>7} {r['ValAdd_Sharpe']:+6.2f}"
            )

    # 2. GOOG Single-Stock Deep Dive
    print("\n" + "=" * 118)
    print("SINGLE-STOCK GOOG STUDY: PURE MACRO vs PURE OWN-PRICE vs HYBRID (Macro + GOOG/QQQ RS + Idio Guard)")
    print("=" * 118)
    goog_strats = [
        "Buy_Hold",
        "Close_gt_SMA200",
        "GOOG_Pure_Macro",
        "GOOG_Pure_OwnPrice",
        "GOOG_Hybrid_RS_Guard",
    ]
    for split in ("IS", "OOS"):
        print(f"\n--- GOOG {split} (Next-Open, 10 bps) ---")
        sub = lb[
            (lb["Instrument"] == "GOOG")
            & (lb["Split"] == split)
            & (lb["FillMode"] == "next_open")
            & (lb["Strategy"].isin(goog_strats))
        ]
        for _, r in sub.iterrows():
            print(
                f"  {r['Strategy']:<22} | CAGR={_fmt_pct(r['CAGR'])} | MaxDD={_fmt_pct(r['MaxDD'])} "
                f"| Sharpe={r['Sharpe']:5.2f} | Calmar={r['Calmar']:5.2f} | Exp={r['Exposure']*100:5.1f}% "
                f"| Trn/Y={r['TurnsPerYear']:4.1f} | TrdWR={r['TradeWinRate']*100:5.1f}% "
                f"| VA_CAGR={_fmt_pct(r['ValAdd_CAGR'], True)} | VA_DD={_fmt_pct(r['ValAdd_MaxDD'], True)}"
            )

    # 3. Overnight Gap Slippage: Close-to-Close vs Next-Open Degradation
    print("\n" + "=" * 118)
    print("OVERNIGHT GAP SLIPPAGE: CLOSE-TO-CLOSE vs NEXT-OPEN DEGRADATION (ZeroMA_Macro_Regime, 10 bps)")
    print("=" * 118)
    gap_df = compute_gap_diagnostics(panel)
    z_sub = lb[lb["Strategy"] == "ZeroMA_Macro_Regime"]
    piv = z_sub.pivot_table(
        index=["Instrument", "Split"],
        columns="FillMode",
        values=["CAGR", "MaxDD", "Sharpe"],
    )
    print(
        f"{'Inst':<6} {'Split':<5} | {'CAGR_Cls':>8} {'CAGR_Opn':>8} {'Deg_bps':>8} | "
        f"{'Shp_Cls':>7} {'Shp_Opn':>7} {'dShp':>6} | {'Avg|Gap|':>8} {'P95|Gap|':>8} {'ZeroGaps':>8}"
    )
    print("-" * 105)
    for sym in TARGET_TICKERS:
        for split in ("IS", "OOS"):
            row_p = piv.loc[(sym, split)]
            g_row = gap_df[(gap_df["Instrument"] == sym) & (gap_df["Split"] == split)].iloc[0]
            c_cls = float(row_p[("CAGR", "close")])
            c_opn = float(row_p[("CAGR", "next_open")])
            s_cls = float(row_p[("Sharpe", "close")])
            s_opn = float(row_p[("Sharpe", "next_open")])
            deg_bps = (c_opn - c_cls) * 1e4
            print(
                f"{sym:<6} {split:<5} | {c_cls*100:7.2f}% {c_opn*100:7.2f}% {deg_bps:+7.1f} | "
                f"{s_cls:7.2f} {s_opn:7.2f} {s_opn-s_cls:+6.2f} | "
                f"{g_row['AvgAbsGap_bps']:6.1f}bp {g_row['P95AbsGap_bps']:6.1f}bp {int(g_row['ZeroGapDays']):8d}"
            )

    # 4. NQ=F (MNQ Futures) vs QQQ & ^GSPC (SPX) vs SPY Structural Reality Notes
    print("\n" + "=" * 118)
    print("INSTRUMENT TRADING REALITIES & DATA CAVEATS (NQ=F vs QQQ | ^GSPC vs SPY)")
    print("=" * 118)
    for split in ("IS", "OOS"):
        q_bh = lb[(lb["Instrument"] == "QQQ") & (lb["Strategy"] == "Buy_Hold") & (lb["Split"] == split) & (lb["FillMode"] == "next_open")].iloc[0]
        n_bh = lb[(lb["Instrument"] == "NQ=F") & (lb["Strategy"] == "Buy_Hold") & (lb["Split"] == split) & (lb["FillMode"] == "next_open")].iloc[0]
        s_bh = lb[(lb["Instrument"] == "SPY") & (lb["Strategy"] == "Buy_Hold") & (lb["Split"] == split) & (lb["FillMode"] == "next_open")].iloc[0]
        g_bh = lb[(lb["Instrument"] == "^GSPC") & (lb["Strategy"] == "Buy_Hold") & (lb["Split"] == split) & (lb["FillMode"] == "next_open")].iloc[0]
        print(
            f"  [{split}] QQQ B&H={q_bh['CAGR']*100:.2f}% vs NQ=F B&H={n_bh['CAGR']*100:.2f}% "
            f"(diff={(n_bh['CAGR']-q_bh['CAGR'])*100:+.2f}%/yr) | "
            f"SPY B&H={s_bh['CAGR']*100:.2f}% vs ^GSPC B&H={g_bh['CAGR']*100:.2f}% "
            f"(diff={(g_bh['CAGR']-s_bh['CAGR'])*100:+.2f}%/yr)"
        )
    print(
        "  - NQ=F (MNQ) Caveats: yfinance NQ=F is an unadjusted stitched front-month continuous contract.\n"
        "    (1) Price-return only: omits ~0.6-0.9%/yr QQQ dividends AND includes quarterly roll jumps.\n"
        "    (2) Implied carry/financing (r - q) is baked into the futures basis; in a live MNQ account,\n"
        "        excess margin earns T-bill yield (~^IRX), largely offsetting financing drag vs QQQ.\n"
        "    (3) 23h Globex session shrinks overnight Close->Open gaps dramatically (~14 bps vs ~53 bps QQQ),\n"
        "        meaning real-world execution slippage on daily signals is materially lower on MNQ than RTH QQQ.\n"
        "    (4) Futures offer 60/40 Section 1256 tax treatment & zero wash-sale rules, plus clean 1x-2x sizing.\n"
        "  - ^GSPC (SPX) Caveats: Cash index is NOT directly tradable (requires SPX options / ES / MES / SPY),\n"
        "    excludes ~1.5-2.0%/yr dividends captured by SPY auto_adjust=True, and has synthetic/lagged Open prints."
    )


if __name__ == "__main__":
    panel_data = load_panel()
    leaderboard = evaluate_all_instruments(panel=panel_data)
    print_instrument_report(leaderboard, panel_data)

