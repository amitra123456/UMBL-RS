"""Independent Red-Team Audit & Pytest Verification Suite for `research/top_bottom_engine/`.

Tests & Diagnostics:
  1. STRICT ZERO-LOOKAHEAD PERTURBATION TESTS (pytest):
     Truncates cached market panel at 5 key historical dates:
       2020-02-19, 2021-12-06, 2022-10-13, 2026-10-21, 2026-11-23
     Asserts bit-for-bit equality (tol 1e-9) between signal(T | full_data) and
     signal(T | data[:T]) across:
       - tops_engine.compute_top_signals
       - bottoms_engine.compute_bottom_signals
       - unified_backtester.compute_unified_weights (QQQ all modes & GOOG Hybrid)

  2. EXECUTION & FRICTION STRESS TESTS (pytest + diagnostic report):
     Compares fill_mode='next_open' vs 'close' at 10 bps and 20 bps (double slippage)
     on untouched OOS (2020-2026) for QQQ, NQ=F, SPY, and GOOG Hybrid.
     Verifies zero NaNs, finite weights, and strict weight bounds:
       [0.0, 1.0] for long-only modes, [-0.2, 1.0] for long_plus_20pct_hedge.

  3. ROOT-CAUSE DIAGNOSIS OF OOS 2020-2026 MAXDD (-36.96% QQQ TwoStage vs -17.45% IS):
     Decomposes the exact worst OOS drawdown window on QQQ (trade-by-trade & state-by-state)
     and evaluates principled, IS-justified counterfactual fixes on BOTH IS (2008-2019)
     and OOS (2020-2026) without modifying any production engine files.

  4. LIVE 2026 SANITY & ARTIFACT CHECKS (pytest):
     - Oct 2026 early warning & exit fired BEFORE Nov 5, 2026 crash on QQQ, SPY, GOOG.
     - Nov 23, 2026 Dead-Cat Bounce REJECTED (weight == 0.0, dc_cleared == False).
     - Both PNG charts exist and are non-empty.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from umbl_rs.bottoms_engine import compute_bottom_signals
from umbl_rs.plot_unified_signals import EQUITY_PNG, SIGNALS_PNG
from umbl_rs.shared_data import (
    IS_END,
    IS_START,
    OOS_START,
    load_panel,
    run_causal_backtest,
)
from umbl_rs.tops_engine import compute_top_signals
from umbl_rs.unified_backtester import (
    VALID_MODES,
    compute_unified_weights,
)

KEY_DATES: tuple[str, ...] = (
    "2020-02-19",
    "2021-12-06",
    "2022-10-13",
    "2026-10-21",
    "2026-11-23",
)
STRESS_SYMBOLS: tuple[str, ...] = ("QQQ", "NQ=F", "SPY", "GOOG")
TOL: float = 1e-9


# ---------------------------------------------------------------------------
# Cached Session Fixture & Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def panel() -> dict[str, Any]:
    return load_panel()


def _assert_frame_equal_at_cutoff(
    full_df: pd.DataFrame,
    trunc_df: pd.DataFrame,
    cutoff_date: str,
    label: str,
    tol: float = TOL,
) -> float:
    """Assert exact match on date T and across [:T] with tolerance `tol`. Returns max abs diff."""
    a_prefix = full_df.loc[:cutoff_date]
    b_prefix = trunc_df
    assert list(a_prefix.index) == list(b_prefix.index), f"{label} @ {cutoff_date}: index mismatch"
    assert list(a_prefix.columns) == list(b_prefix.columns), f"{label} @ {cutoff_date}: columns mismatch"

    cutoff_ts = pd.Timestamp(cutoff_date)
    assert cutoff_ts in a_prefix.index, f"{label}: cutoff {cutoff_date} not in index"

    max_diff = 0.0
    for col in a_prefix.columns:
        sa = a_prefix[col]
        sb = b_prefix[col]
        if pd.api.types.is_bool_dtype(sa) or not pd.api.types.is_numeric_dtype(sa):
            eq = (sa.fillna("__NA__") == sb.fillna("__NA__"))
            assert bool(eq.all()), (
                f"LOOKAHEAD DETECTED in {label} col={col!r} @ {cutoff_date}: "
                f"at T: full={sa.loc[cutoff_ts]!r} vs trunc={sb.loc[cutoff_ts]!r}"
            )
        else:
            na_match = sa.isna() == sb.isna()
            assert bool(na_match.all()), f"LOOKAHEAD NaN mismatch in {label} col={col!r} @ {cutoff_date}"
            valid = ~sa.isna()
            if valid.any():
                diff = float((sa[valid] - sb[valid]).abs().max())
                max_diff = max(max_diff, diff)
                assert diff <= tol, (
                    f"LOOKAHEAD DETECTED in {label} col={col!r} @ {cutoff_date}: "
                    f"max_diff={diff:.3e} > tol={tol:.1e} "
                    f"(at T: full={sa.loc[cutoff_ts]} vs trunc={sb.loc[cutoff_ts]})"
                )
    return max_diff


# ---------------------------------------------------------------------------
# 1. STRICT ZERO-LOOKAHEAD PERTURBATION TESTS (pytest)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cutoff_date", KEY_DATES)
def test_zero_lookahead_tops_engine(panel: dict[str, Any], cutoff_date: str) -> None:
    qqq = panel["targets"]["QQQ"]
    macro = panel["macro"]
    full_sig = compute_top_signals(qqq, macro)
    trunc_sig = compute_top_signals(qqq.loc[:cutoff_date], macro.loc[:cutoff_date])
    _assert_frame_equal_at_cutoff(full_sig, trunc_sig, cutoff_date, "tops_engine(QQQ)")


@pytest.mark.parametrize("cutoff_date", KEY_DATES)
def test_zero_lookahead_bottoms_engine(panel: dict[str, Any], cutoff_date: str) -> None:
    qqq = panel["targets"]["QQQ"]
    macro = panel["macro"]
    full_sig = compute_bottom_signals(qqq, macro)
    trunc_sig = compute_bottom_signals(qqq.loc[:cutoff_date], macro.loc[:cutoff_date])
    _assert_frame_equal_at_cutoff(full_sig, trunc_sig, cutoff_date, "bottoms_engine(QQQ)")


@pytest.mark.parametrize("cutoff_date", KEY_DATES)
@pytest.mark.parametrize("mode", VALID_MODES)
def test_zero_lookahead_unified_qqq(panel: dict[str, Any], cutoff_date: str, mode: str) -> None:
    qqq = panel["targets"]["QQQ"]
    macro = panel["macro"]
    full_sig = compute_unified_weights(qqq, macro, symbol="QQQ", mode=mode)
    trunc_sig = compute_unified_weights(qqq.loc[:cutoff_date], macro.loc[:cutoff_date], symbol="QQQ", mode=mode)
    _assert_frame_equal_at_cutoff(full_sig, trunc_sig, cutoff_date, f"unified(QQQ,{mode})")


@pytest.mark.parametrize("cutoff_date", KEY_DATES)
def test_zero_lookahead_unified_goog_hybrid(panel: dict[str, Any], cutoff_date: str) -> None:
    qqq = panel["targets"]["QQQ"]
    goog = panel["targets"]["GOOG"]
    macro = panel["macro"]
    full_sig = compute_unified_weights(goog, macro, symbol="GOOG", mode="long_only_twostage", qqq_df=qqq)
    trunc_sig = compute_unified_weights(
        goog.loc[:cutoff_date],
        macro.loc[:cutoff_date],
        symbol="GOOG",
        mode="long_only_twostage",
        qqq_df=qqq.loc[:cutoff_date],
    )
    _assert_frame_equal_at_cutoff(full_sig, trunc_sig, cutoff_date, "unified(GOOG_Hybrid)")


# ---------------------------------------------------------------------------
# 2. EXECUTION, WEIGHT INTEGRITY & FRICTION STRESS TESTS (pytest)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("symbol", STRESS_SYMBOLS)
@pytest.mark.parametrize("mode", VALID_MODES)
def test_weight_integrity_and_bounds(panel: dict[str, Any], symbol: str, mode: str) -> None:
    df = panel["targets"][symbol]
    macro = panel["macro"]
    q_ref = panel["targets"]["QQQ"] if symbol == "GOOG" else None

    uni = compute_unified_weights(df, macro, symbol=symbol, mode=mode, qqq_df=q_ref)
    w = uni["weight"]

    assert not w.isna().any(), f"{symbol}/{mode}: NaN weights found"
    assert np.isfinite(w.to_numpy(dtype="float64")).all(), f"{symbol}/{mode}: non-finite weights found"

    if mode in ("long_only_twostage", "long_only_binary"):
        assert float(w.min()) >= -1e-12, f"{symbol}/{mode}: weight < 0 ({w.min()})"
        assert float(w.max()) <= 1.0 + 1e-12, f"{symbol}/{mode}: weight > 1 ({w.max()})"
    else:
        assert float(w.min()) >= -0.20 - 1e-12, f"{symbol}/{mode}: weight < -0.2 ({w.min()})"
        assert float(w.max()) <= 1.0 + 1e-12, f"{symbol}/{mode}: weight > 1 ({w.max()})"


@pytest.mark.parametrize("symbol", STRESS_SYMBOLS)
def test_execution_friction_monotonicity_oos(panel: dict[str, Any], symbol: str) -> None:
    df = panel["targets"][symbol]
    macro = panel["macro"]
    cash_ret = panel["cash_ret"]
    q_ref = panel["targets"]["QQQ"] if symbol == "GOOG" else None

    uni = compute_unified_weights(df, macro, symbol=symbol, mode="long_only_twostage", qqq_df=q_ref)
    oos_df = df.loc[OOS_START:]
    oos_w = uni["weight"].reindex(oos_df.index)
    oos_cash = cash_ret.reindex(oos_df.index).ffill().fillna(0.0)

    for fill_mode in ("next_open", "close"):
        bt10 = run_causal_backtest(oos_df, oos_w, oos_cash, fill_mode=fill_mode, friction_bps=10.0)
        bt20 = run_causal_backtest(oos_df, oos_w, oos_cash, fill_mode=fill_mode, friction_bps=20.0)

        for lbl, bt in (("10bps", bt10), ("20bps", bt20)):
            assert np.isfinite(bt["CAGR"]), f"{symbol}/{fill_mode}/{lbl}: non-finite CAGR"
            assert np.isfinite(bt["MaxDD"]) and bt["MaxDD"] <= 0.0, f"{symbol}/{fill_mode}/{lbl}: invalid MaxDD"
            assert np.isfinite(bt["Sharpe"]), f"{symbol}/{fill_mode}/{lbl}: non-finite Sharpe"
            assert (bt["equity_curve"] > 0.0).all(), f"{symbol}/{fill_mode}/{lbl}: non-positive equity"
            assert not bt["daily_returns"].isna().any(), f"{symbol}/{fill_mode}/{lbl}: NaN daily_returns"

        # Double slippage (20 bps) must reduce CAGR relative to 10 bps when turnover > 0
        assert bt20["CAGR"] <= bt10["CAGR"] + 1e-12, (
            f"{symbol}/{fill_mode}: 20bps CAGR ({bt20['CAGR']:.4%}) > 10bps CAGR ({bt10['CAGR']:.4%})"
        )


# ---------------------------------------------------------------------------
# 4. LIVE 2026 SANITY & ARTIFACT CHECKS (pytest)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("symbol", ("QQQ", "SPY", "GOOG"))
def test_live_oct_2026_early_warning_before_nov5_crash(panel: dict[str, Any], symbol: str) -> None:
    df = panel["targets"][symbol]
    macro = panel["macro"]
    q_ref = panel["targets"]["QQQ"] if symbol == "GOOG" else None

    uni = compute_unified_weights(df, macro, symbol=symbol, mode="long_only_twostage", qqq_df=q_ref)
    oct_win = uni.loc["2026-09-15":"2026-11-04"]

    # Must have warned/trimmed (weight <= 0.5) AND exited to CASH (weight == 0.0) strictly before Nov 5, 2026
    warned = (oct_win["top_stage1_warn"] | oct_win["early_warn_signal"] | (oct_win["weight"] <= 0.50)).any()
    exited_cash = (oct_win["weight"] == 0.0).any()
    assert bool(warned), f"{symbol}: No Oct 2026 early warning/trim before Nov 5 crash"
    assert bool(exited_cash), f"{symbol}: Did not exit to CASH (0%) before Nov 5 crash"

    # On Nov 4 (day before Nov 5 crash), must already be in CASH (0%)
    pre_crash_dt = uni.loc[:"2026-11-04"].index[-1]
    assert float(uni.loc[pre_crash_dt, "weight"]) == 0.0, (
        f"{symbol}: Expected 0.0 weight on {pre_crash_dt.date()} before Nov 5 crash, "
        f"got {uni.loc[pre_crash_dt, 'weight']}"
    )


@pytest.mark.parametrize("symbol", ("QQQ", "SPY", "GOOG"))
def test_live_nov23_2026_dead_cat_bounce_rejected(panel: dict[str, Any], symbol: str) -> None:
    df = panel["targets"][symbol]
    macro = panel["macro"]
    q_ref = panel["targets"]["QQQ"] if symbol == "GOOG" else None

    uni = compute_unified_weights(df, macro, symbol=symbol, mode="long_only_twostage", qqq_df=q_ref)
    dt = pd.Timestamp("2026-11-23")
    assert dt in uni.index, f"{symbol}: 2026-11-23 missing from index"

    row = uni.loc[dt]
    assert float(row["weight"]) == 0.0, f"{symbol} @ 2026-11-23: expected weight==0.0, got {row['weight']}"
    assert bool(row["dc_cleared"]) is False, f"{symbol} @ 2026-11-23: expected dc_cleared==False, got True"
    assert bool(row["fast_buy_signal"]) is False, f"{symbol} @ 2026-11-23: expected fast_buy_signal==False, got True"


def test_png_artifacts_exist_and_nonempty() -> None:
    for png_path in (SIGNALS_PNG, EQUITY_PNG):
        assert png_path.exists(), f"Missing PNG artifact: {png_path}"
        size = png_path.stat().st_size
        assert size > 10_000, f"PNG artifact suspiciously small ({size} bytes): {png_path}"


def test_structural_reentry_zero_lookahead(panel: dict[str, Any]) -> None:
    """Truncating OHLCV at 2023-12-29 must produce bit-identical TL & BOS signals."""
    from umbl_rs.structural_reentry import compute_causal_bos_choch, compute_causal_trendline_break

    qqq = panel["targets"]["QQQ"]
    cut = pd.Timestamp("2023-12-29")
    qqq_trunc = qqq.loc[:cut]

    tl_full = compute_causal_trendline_break(qqq).loc[:cut]
    tl_trunc = compute_causal_trendline_break(qqq_trunc)
    assert tl_full["tl_break"].equals(tl_trunc["tl_break"]), "Lookahead detected in causal trendline break"
    assert np.allclose(
        tl_full["tl_val"].fillna(-1.0).to_numpy(),
        tl_trunc["tl_val"].fillna(-1.0).to_numpy(),
        atol=1e-12,
    ), "Lookahead detected in causal trendline projection"

    bos_full = compute_causal_bos_choch(qqq).loc[:cut]
    bos_trunc = compute_causal_bos_choch(qqq_trunc)
    assert bos_full["bull_bos"].equals(bos_trunc["bull_bos"]), "Lookahead detected in causal BOS/CHoCH"
    assert np.allclose(
        bos_full["last_sh"].fillna(-1.0).to_numpy(),
        bos_trunc["last_sh"].fillna(-1.0).to_numpy(),
        atol=1e-12,
    ), "Lookahead detected in causal swing high"


def test_structural_reentry_combined_signals(panel: dict[str, Any]) -> None:
    """Verify combined Model S signals fire cleanly and obey the Macro Guard."""
    from umbl_rs.structural_reentry import compute_structural_reentry_signals

    qqq = panel["targets"]["QQQ"]
    macro = panel["macro"]
    uni = compute_unified_weights(qqq, macro, symbol="QQQ", mode="long_only_twostage")
    s_df = compute_structural_reentry_signals(qqq, uni["model_l"], uni["m_ema5"])

    for col in ("tl_val", "tl_break", "last_sh", "bull_bos", "macro_ok", "tl_reentry_50", "bos_reentry_100"):
        assert col in s_df.columns, f"Missing column {col} in structural reentry output"

    # Macro guard must block any reentry when macro_ok is False
    assert not (s_df["tl_reentry_50"] & ~s_df["macro_ok"]).any()
    assert not (s_df["bos_reentry_100"] & ~s_df["macro_ok"]).any()
    # Must detect the classic Nov 2023 descending trendline breakout window
    nov23 = s_df.loc["2023-11-01":"2023-11-15"]
    assert bool(nov23["tl_break"].any()), "Expected causal descending trendline break in early Nov 2023"


# ---------------------------------------------------------------------------
# Diagnostic Audit Runner (Sections 1, 2, 3, 4)
# ---------------------------------------------------------------------------


def _run_friction_stress_table(panel: dict[str, Any]) -> pd.DataFrame:
    macro = panel["macro"]
    cash_ret = panel["cash_ret"]
    qqq = panel["targets"]["QQQ"]

    rows: list[dict[str, Any]] = []
    for sym in STRESS_SYMBOLS:
        df = panel["targets"][sym]
        q_ref = qqq if sym == "GOOG" else None
        uni = compute_unified_weights(df, macro, symbol=sym, mode="long_only_twostage", qqq_df=q_ref)

        oos_df = df.loc[OOS_START:]
        oos_w = uni["weight"].reindex(oos_df.index)
        oos_cash = cash_ret.reindex(oos_df.index).ffill().fillna(0.0)

        for fill_mode in ("next_open", "close"):
            for bps in (10.0, 20.0):
                bt = run_causal_backtest(oos_df, oos_w, oos_cash, fill_mode=fill_mode, friction_bps=bps)
                rows.append(
                    {
                        "Symbol": sym,
                        "FillMode": fill_mode,
                        "Bps": int(bps),
                        "CAGR": bt["CAGR"],
                        "MaxDD": bt["MaxDD"],
                        "Sharpe": bt["Sharpe"],
                        "Calmar": bt["Calmar"],
                        "Exposure": bt["Exposure"],
                        "TurnsPerYear": bt["TurnsPerYear"],
                    }
                )
    return pd.DataFrame(rows)


def _diagnose_qqq_oos_maxdd(panel: dict[str, Any]) -> dict[str, Any]:
    """Deep-dive root-cause diagnosis of QQQ OOS (2020-2026) MaxDD (-36.96%)."""
    qqq = panel["targets"]["QQQ"]
    macro = panel["macro"]
    cash_ret = panel["cash_ret"]

    uni = compute_unified_weights(qqq, macro, symbol="QQQ", mode="long_only_twostage")
    sma200 = qqq["Close"].rolling(200, min_periods=50).mean()

    oos_df = qqq.loc[OOS_START:]
    oos_uni = uni.reindex(oos_df.index)
    oos_sma200 = sma200.reindex(oos_df.index)
    oos_cash = cash_ret.reindex(oos_df.index).ffill().fillna(0.0)

    bt = run_causal_backtest(oos_df, oos_uni["weight"], oos_cash, fill_mode="next_open", friction_bps=10.0)
    eq = bt["equity_curve"]
    dd = eq / eq.cummax() - 1.0
    trough_dt = dd.idxmin()
    max_dd = float(dd.loc[trough_dt])
    peak_dt = eq.loc[:trough_dt].idxmax()

    # Slice the exact peak -> trough drawdown window
    win_eq = eq.loc[peak_dt:trough_dt]
    win_ret = bt["daily_returns"].loc[peak_dt:trough_dt]
    win_w_exec = bt["weights"].loc[peak_dt:trough_dt]
    # Note: signal state at Close(t-1) drives execution on day t
    win_sig_state = oos_uni["state"].shift(1).reindex(win_ret.index).fillna("FULL_LONG")

    # Log-return attribution by executed state inside the drawdown window
    log_ret = np.log1p(win_ret)
    state_attrib: dict[str, dict[str, Any]] = {}
    for st_name in ("FULL_LONG", "TRIM_50", "FAST_BOTTOM_LONG", "CASH"):
        mask = win_sig_state == st_name
        days = int(mask.sum())
        cum_pct = float(np.expm1(log_ret[mask].sum()) * 100.0) if days > 0 else 0.0
        state_attrib[st_name] = {"days": days, "cum_ret_pct": round(cum_pct, 2)}

    # Enumerate every active trade (non-CASH span) inside [peak_dt, trough_dt]
    win_uni = oos_uni.loc[peak_dt:trough_dt]
    trades: list[dict[str, Any]] = []
    in_trade = False
    t_start_idx = None
    t_entry_state = None
    t_entry_u = None
    t_entry_below_sma200 = None
    t_max_w = 0.0

    dates = win_ret.index
    for i, dt in enumerate(dates):
        w_t = float(win_w_exec.iloc[i])
        st_t = str(win_sig_state.iloc[i])
        if not in_trade and w_t > 0.0:
            in_trade = True
            t_start_idx = i
            t_entry_state = st_t
            sig_dt = dates[i - 1] if i > 0 else dt
            t_entry_u = float(oos_uni.loc[sig_dt, "u_zeroma_v2"])
            t_entry_below_sma200 = bool(oos_df.loc[sig_dt, "Close"] < oos_sma200.loc[sig_dt])
            t_max_w = w_t
        elif in_trade:
            if w_t > 0.0:
                t_max_w = max(t_max_w, w_t)
            if w_t == 0.0 or i == len(dates) - 1:
                end_i = i if w_t == 0.0 else i + 1
                sub_r = win_ret.iloc[t_start_idx:end_i]
                tr_ret = float((1.0 + sub_r).prod() - 1.0) * 100.0
                # Check if FAST_BOTTOM_LONG graduated to FULL_LONG during this trade
                states_seen = list(dict.fromkeys(win_sig_state.iloc[t_start_idx:end_i].tolist()))
                trades.append(
                    {
                        "entry_exec": dates[t_start_idx].strftime("%Y-%m-%d"),
                        "exit_exec": dates[end_i - 1].strftime("%Y-%m-%d"),
                        "days": int(end_i - t_start_idx),
                        "entry_state": t_entry_state,
                        "states_path": "->".join(states_seen),
                        "max_w": round(t_max_w, 2),
                        "entry_u_zma": round(t_entry_u, 1),
                        "below_sma200": t_entry_below_sma200,
                        "trade_ret_pct": round(tr_ret, 2),
                    }
                )
                in_trade = False

    return {
        "peak_date": peak_dt.strftime("%Y-%m-%d"),
        "trough_date": trough_dt.strftime("%Y-%m-%d"),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "state_attribution": state_attrib,
        "trades": trades,
    }


def _simulate_counterfactual_weights(
    ohlcv_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    variant: str,
    symbol: str = "QQQ",
    qqq_df: pd.DataFrame | None = None,
) -> pd.Series:
    """Strictly causal counterfactual simulator for testing principled IS-justified fixes.

    Variants:
      - 'baseline': exact current unified_backtester long_only_twostage
      - 'fix_a_pilot50_u45': cap FAST_BOTTOM_LONG to 0.50 when u_zeroma_v2 < 45 (else 0.75)
      - 'fix_b_bear_cap50': cap weight to 0.50 whenever Close < SMA200 (both FAST_BOTTOM_LONG & FULL_LONG)
      - 'fix_c_sma200_gate': cap FAST_BOTTOM_LONG to 0.50 when u_zeroma_v2 < 45 AND cap FULL_LONG to 0.50
                             when Close < SMA200 & u_zeroma_v2 < 60 (require strong regime to go 100% below SMA200)
    """
    if variant == "baseline":
        return compute_unified_weights(ohlcv_df, macro_df, symbol=symbol, mode="long_only_twostage", qqq_df=qqq_df)["weight"]

    # For GOOG Hybrid, apply the macro variant to QQQ first, then overlay GOOG's exact idio guard via weight scaling
    if symbol == "GOOG" and qqq_df is not None:
        base_g = compute_unified_weights(ohlcv_df, macro_df, symbol="GOOG", mode="long_only_twostage", qqq_df=qqq_df)
        base_q = compute_unified_weights(qqq_df, macro_df, symbol="QQQ", mode="long_only_twostage")
        var_q = _simulate_counterfactual_weights(qqq_df, macro_df, variant=variant, symbol="QQQ")
        # If GOOG idio guard forced CASH (base_g == 0 while base_q > 0), keep 0; else follow var_q
        idio_cash = (base_g["weight"] == 0.0) & (base_q["weight"] > 0.0)
        out_w = var_q.reindex(ohlcv_df.index).ffill().fillna(0.0)
        return out_w.where(~idio_cash, 0.0)

    uni = compute_unified_weights(ohlcv_df, macro_df, symbol=symbol, mode="long_only_twostage")
    sma200 = ohlcv_df["Close"].astype("float64").rolling(200, min_periods=50).mean()
    below_sma200 = (ohlcv_df["Close"] < sma200).fillna(False)
    u = uni["u_zeroma_v2"].fillna(50.0)
    w = uni["weight"].copy()
    st = uni["state"]

    if variant == "fix_a_pilot50_u45":
        mask = (st == "FAST_BOTTOM_LONG") & (u < 45.0)
        w = w.where(~mask, 0.50)
    elif variant == "fix_b_bear_cap50":
        w = np.where(below_sma200, np.minimum(w, 0.50), w)
        w = pd.Series(w, index=uni.index, dtype="float64")
    elif variant == "fix_c_sma200_gate":
        mask_fb = (st == "FAST_BOTTOM_LONG") & (u < 45.0)
        w = w.where(~mask_fb, 0.50)
        mask_bear = below_sma200 & (u < 60.0)
        w = pd.Series(np.where(mask_bear, np.minimum(w, 0.50), w), index=uni.index, dtype="float64")
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return w


def _run_counterfactual_comparison(panel: dict[str, Any]) -> pd.DataFrame:
    macro = panel["macro"]
    cash_ret = panel["cash_ret"]
    qqq = panel["targets"]["QQQ"]

    variants = (
        "baseline",
        "fix_a_pilot50_u45",
        "fix_b_bear_cap50",
        "fix_c_sma200_gate",
    )
    rows: list[dict[str, Any]] = []
    for sym in STRESS_SYMBOLS:
        df = panel["targets"][sym]
        q_ref = qqq if sym == "GOOG" else None
        for var in variants:
            w_full = _simulate_counterfactual_weights(df, macro, variant=var, symbol=sym, qqq_df=q_ref)
            for split_name, start, end in (("IS", IS_START, IS_END), ("OOS", OOS_START, None)):
                sl = df.loc[start:end] if end else df.loc[start:]
                cr = cash_ret.reindex(sl.index).ffill().fillna(0.0)
                bt = run_causal_backtest(sl, w_full.reindex(sl.index), cr, fill_mode="next_open", friction_bps=10.0)
                rows.append(
                    {
                        "Symbol": sym,
                        "Split": split_name,
                        "Variant": var,
                        "CAGR": bt["CAGR"],
                        "MaxDD": bt["MaxDD"],
                        "Sharpe": bt["Sharpe"],
                        "Calmar": bt["Calmar"],
                        "Exposure": bt["Exposure"],
                        "TurnsPerYear": bt["TurnsPerYear"],
                    }
                )
    return pd.DataFrame(rows)


def run_full_audit_report() -> None:
    panel = load_panel()
    qqq = panel["targets"]["QQQ"]
    goog = panel["targets"]["GOOG"]
    macro = panel["macro"]

    print("=" * 116)
    print("RED-TEAM AUDIT REPORT: research/top_bottom_engine/")
    print("=" * 116)

    # 1. Zero-Lookahead Perturbation Audit
    print("\n[1] STRICT ZERO-LOOKAHEAD PERTURBATION AUDIT (tol = 1e-9)")
    print("-" * 116)
    full_top = compute_top_signals(qqq, macro)
    full_bot = compute_bottom_signals(qqq, macro)
    full_u_q = compute_unified_weights(qqq, macro, symbol="QQQ", mode="long_only_twostage")
    full_u_g = compute_unified_weights(goog, macro, symbol="GOOG", mode="long_only_twostage", qqq_df=qqq)

    for dt in KEY_DATES:
        d_top = _assert_frame_equal_at_cutoff(
            full_top, compute_top_signals(qqq.loc[:dt], macro.loc[:dt]), dt, "tops_engine"
        )
        d_bot = _assert_frame_equal_at_cutoff(
            full_bot, compute_bottom_signals(qqq.loc[:dt], macro.loc[:dt]), dt, "bottoms_engine"
        )
        d_uq = _assert_frame_equal_at_cutoff(
            full_u_q, compute_unified_weights(qqq.loc[:dt], macro.loc[:dt], symbol="QQQ", mode="long_only_twostage"),
            dt, "unified_QQQ"
        )
        d_ug = _assert_frame_equal_at_cutoff(
            full_u_g,
            compute_unified_weights(goog.loc[:dt], macro.loc[:dt], symbol="GOOG", mode="long_only_twostage", qqq_df=qqq.loc[:dt]),
            dt, "unified_GOOG"
        )
        print(
            f"  Cutoff {dt} | tops={d_top:.2e} | bottoms={d_bot:.2e} | "
            f"unified_QQQ={d_uq:.2e} | unified_GOOG={d_ug:.2e} | PASS"
        )

    # 2. Execution & Friction Stress Table (OOS 2020-2026)
    print("\n[2] EXECUTION & FRICTION STRESS TEST — UNTOUCHED OOS (2020-2026, Unified_long_only_twostage)")
    print("-" * 116)
    stress_df = _run_friction_stress_table(panel)
    print(
        f"  {'Symbol':<6} {'FillMode':<10} {'Bps':>4} | {'CAGR':>7} {'MaxDD':>8} {'Sharpe':>6} {'Calmar':>6} "
        f"| {'Exp%':>6} {'Trn/Y':>6}"
    )
    print("  " + "-" * 78)
    for _, r in stress_df.iterrows():
        print(
            f"  {r['Symbol']:<6} {r['FillMode']:<10} {int(r['Bps']):>4} | "
            f"{r['CAGR']*100:6.2f}% {r['MaxDD']*100:7.2f}% {r['Sharpe']:6.2f} {r['Calmar']:6.2f} | "
            f"{r['Exposure']*100:5.1f}% {r['TurnsPerYear']:6.2f}"
        )

    # Summary of overnight gap drag & 10->20 bps friction drag
    print("\n  Gap Drag (next_open - close @ 10bps) & Friction Drag (20bps - 10bps @ next_open):")
    for sym in STRESS_SYMBOLS:
        sub = stress_df[stress_df["Symbol"] == sym]
        no10 = sub[(sub["FillMode"] == "next_open") & (sub["Bps"] == 10)].iloc[0]
        no20 = sub[(sub["FillMode"] == "next_open") & (sub["Bps"] == 20)].iloc[0]
        cl10 = sub[(sub["FillMode"] == "close") & (sub["Bps"] == 10)].iloc[0]
        gap_drag = (no10["CAGR"] - cl10["CAGR"]) * 100.0
        fric_drag = (no20["CAGR"] - no10["CAGR"]) * 100.0
        print(
            f"    {sym:<5}: GapDrag={gap_drag:+5.2f}%/yr | 10->20bps Drag={fric_drag:+5.2f}%/yr "
            f"| OOS Next-Open 20bps: CAGR={no20['CAGR']*100:5.2f}%, MaxDD={no20['MaxDD']*100:6.2f}%, Shp={no20['Sharpe']:.2f}"
        )

    # 3. Root-Cause Diagnosis of QQQ OOS MaxDD (-36.96%)
    print("\n[3] ROOT-CAUSE DIAGNOSIS: QQQ OOS MAXDD (-36.96% TwoStage vs -17.45% IS)")
    print("-" * 116)
    diag = _diagnose_qqq_oos_maxdd(panel)
    print(f"  Worst OOS Drawdown Window : {diag['peak_date']} -> {diag['trough_date']} | MaxDD = {diag['max_dd_pct']:.2f}%")
    print("  State-by-State Compounded Return Attribution Inside Drawdown Window:")
    for st_name, info in diag["state_attribution"].items():
        print(f"    {st_name:<18}: {info['days']:3d} days | CumRet = {info['cum_ret_pct']:+6.2f}%")

    print("\n  Trade-by-Trade Log Inside Worst OOS Drawdown Window:")
    print(
        f"    {'EntryExec':<10} {'ExitExec':<10} {'Days':>4} | {'EntryState':<16} {'MaxW':>4} | "
        f"{'U_ZMA':>5} {'<SMA200':>7} | {'Ret%':>7} | Path"
    )
    print("    " + "-" * 98)
    for tr in diag["trades"]:
        print(
            f"    {tr['entry_exec']:<10} {tr['exit_exec']:<10} {tr['days']:4d} | "
            f"{tr['entry_state']:<16} {tr['max_w']:4.2f} | {tr['entry_u_zma']:5.1f} "
            f"{str(tr['below_sma200']):>7} | {tr['trade_ret_pct']:+6.2f}% | {tr['states_path']}"
        )

    # Counterfactual IS + OOS test of principled fixes
    print("\n  Principled IS-Justified Fix Counterfactuals (Next-Open, 10bps, ^IRX Cash):")
    cf_df = _run_counterfactual_comparison(panel)
    for split in ("IS", "OOS"):
        print(f"\n  --- {split} ---")
        print(
            f"    {'Sym':<5} {'Variant':<20} | {'CAGR':>7} {'MaxDD':>8} {'Sharpe':>6} {'Calmar':>6} | {'Exp%':>6} {'Trn/Y':>6}"
        )
        print("    " + "-" * 74)
        sub = cf_df[cf_df["Split"] == split]
        for _, r in sub.iterrows():
            print(
                f"    {r['Symbol']:<5} {r['Variant']:<20} | "
                f"{r['CAGR']*100:6.2f}% {r['MaxDD']*100:7.2f}% {r['Sharpe']:6.2f} {r['Calmar']:6.2f} | "
                f"{r['Exposure']*100:5.1f}% {r['TurnsPerYear']:6.2f}"
            )

    # 4. Live 2026 Sanity & Artifacts
    print("\n[4] LIVE 2026 SANITY & ARTIFACT CHECKS")
    print("-" * 116)
    for sym in ("QQQ", "SPY", "GOOG"):
        df = panel["targets"][sym]
        q_ref = qqq if sym == "GOOG" else None
        uni = compute_unified_weights(df, macro, symbol=sym, mode="long_only_twostage", qqq_df=q_ref)
        oct_w = uni.loc["2026-09-15":"2026-11-04"]
        first_warn = oct_w.index[oct_w["weight"] <= 0.50][0].strftime("%Y-%m-%d")
        first_cash = oct_w.index[oct_w["weight"] == 0.0][0].strftime("%Y-%m-%d")
        nov23 = uni.loc["2026-11-23"]
        print(
            f"  {sym:<4} | First<=50%: {first_warn} | FirstCASH: {first_cash} | "
            f"Nov23: w={nov23['weight']:.2f}, dc_cleared={bool(nov23['dc_cleared'])}, "
            f"fast_buy={bool(nov23['fast_buy_signal'])}"
        )
    for p in (SIGNALS_PNG, EQUITY_PNG):
        print(f"  PNG: {p.name} | exists={p.exists()} | size={p.stat().st_size / 1024:.1f} KB")
    print("=" * 116)


if __name__ == "__main__":
    run_full_audit_report()

