"""Shared strictly causal market data & backtest utilities for Top/Bottom research."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

# Canonical research splits
IS_START: str = "2008-01-01"
IS_END: str = "2019-12-31"
OOS_START: str = "2020-01-01"

# Download window (2-year warmup prior to IS_START for rolling z-scores / indicators)
DATA_START: str = "2006-01-01"

# Universe definitions
TARGET_TICKERS: tuple[str, ...] = ("QQQ", "SPY", "^GSPC", "NQ=F", "GOOG")
MACRO_TICKERS: tuple[str, ...] = (
    "^VIX",
    "^VIX3M",
    "^SKEW",
    "^TNX",
    "^IRX",
    "HYG",
    "LQD",
    "IEF",
    "TLT",
    "RSP",
    "IWM",
    "SMH",
    "XLY",
    "XLP",
    "XLU",
    "XLF",
    "GLD",
    "UUP",
)
OHLCV_COLS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")

CACHE_DIR: Path = Path(__file__).resolve().parent / "cache"
CACHE_PATH: Path = CACHE_DIR / "market_panel.parquet"


def _download_ohlcv(ticker: str, start: str = DATA_START) -> pd.DataFrame:
    """Download daily auto-adjusted OHLCV for a single ticker with clean tz-naive index."""
    df = yf.download(
        ticker,
        start=start,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned empty DataFrame for ticker {ticker!r}")

    if isinstance(df.columns, pd.MultiIndex):
        # Flatten MultiIndex (Price, Ticker) or (Ticker, Price)
        lvl0 = set(df.columns.get_level_values(0))
        if "Close" in lvl0:
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(-1)

    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")].sort_index()

    keep = [c for c in OHLCV_COLS if c in df.columns]
    out = df[keep].astype("float64")
    for c in OHLCV_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out[list(OHLCV_COLS)]


def _build_and_cache_panel() -> pd.DataFrame:
    """Download all targets and macro series, align strictly causally, and write parquet."""
    target_frames: dict[str, pd.DataFrame] = {}
    for sym in TARGET_TICKERS:
        target_frames[sym] = _download_ohlcv(sym, start=DATA_START)

    macro_frames: dict[str, pd.DataFrame] = {}
    for sym in MACRO_TICKERS:
        macro_frames[sym] = _download_ohlcv(sym, start=DATA_START)

    # Master trading calendar: US equity trading days from SPY
    master_index = target_frames["SPY"].index.sort_values().unique()
    master_index.name = "Date"

    cols: dict[str, pd.Series] = {}

    # Targets: align to master equity calendar; do NOT backfill or forward-fill price targets
    # except for rare futures holiday/missing bars in NQ=F where we check raw availability first
    for sym in TARGET_TICKERS:
        df = target_frames[sym].reindex(master_index)
        for field in OHLCV_COLS:
            cols[f"TGT|{sym}|{field}"] = df[field]

    # Macro: align to master equity calendar and forward-fill ONLY (never lookahead backfill)
    for sym in MACRO_TICKERS:
        df = macro_frames[sym].reindex(master_index).ffill()
        cols[f"MAC|{sym}|Close"] = df["Close"]
        if sym == "^VIX":
            cols["MAC|^VIX|High"] = df["High"]
            cols["MAC|^VIX|Low"] = df["Low"]

    panel = pd.DataFrame(cols, index=master_index)
    panel.index.name = "Date"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(CACHE_PATH, engine="pyarrow")
    return panel


def load_panel(force_refresh: bool = False) -> dict[str, Any]:
    """Load cached market panel (downloading if missing or force_refresh=True).

    Returns
    -------
    dict with keys:
      - 'targets': dict[str, pd.DataFrame] mapping each target ticker
        ('QQQ', 'SPY', '^GSPC', 'NQ=F', 'GOOG') to its OHLCV DataFrame
        with columns ['Open', 'High', 'Low', 'Close', 'Volume'].
      - 'macro': pd.DataFrame indexed by Date with columns for each macro
        ticker Close ('^VIX', '^VIX3M', '^SKEW', '^TNX', '^IRX', 'HYG',
        'LQD', 'IEF', 'TLT', 'RSP', 'IWM', 'SMH', 'XLY', 'XLP', 'XLU',
        'XLF', 'GLD', 'UUP') plus '^VIX_High' and '^VIX_Low'.
      - 'cash_ret': pd.Series of daily risk-free cash returns (^IRX / 100 / 252,
        clipped at >= 0.0, forward-filled).
    """
    if force_refresh or not CACHE_PATH.exists():
        panel = _build_and_cache_panel()
    else:
        panel = pd.read_parquet(CACHE_PATH, engine="pyarrow")
        idx = pd.to_datetime(panel.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        panel.index = idx.normalize()
        panel.index.name = "Date"

    targets: dict[str, pd.DataFrame] = {}
    for sym in TARGET_TICKERS:
        df = pd.DataFrame(
            {field: panel[f"TGT|{sym}|{field}"] for field in OHLCV_COLS},
            index=panel.index,
        )
        # Drop rows where Close is NaN (e.g. any missing futures bar) without lookahead
        df = df.dropna(subset=["Close"])
        targets[sym] = df

    macro_cols: dict[str, pd.Series] = {}
    for sym in MACRO_TICKERS:
        macro_cols[sym] = panel[f"MAC|{sym}|Close"]
        if sym == "^VIX":
            macro_cols["^VIX_High"] = panel["MAC|^VIX|High"]
            macro_cols["^VIX_Low"] = panel["MAC|^VIX|Low"]
    macro = pd.DataFrame(macro_cols, index=panel.index)

    cash_ret = (macro["^IRX"] / 100.0 / 252.0).clip(lower=0.0).ffill().fillna(0.0)
    cash_ret.name = "cash_ret"

    return {
        "targets": targets,
        "macro": macro,
        "cash_ret": cash_ret,
    }


def zscore_causal(
    series: pd.Series,
    win: int = 252,
    min_periods: int = 60,
) -> pd.Series:
    """Strictly causal rolling z-score using only observations <= t."""
    s = pd.Series(series, dtype="float64")
    mu = s.rolling(window=win, min_periods=min_periods).mean()
    sd = s.rolling(window=win, min_periods=min_periods).std(ddof=1).replace(0.0, np.nan)
    return (s - mu) / sd


def run_causal_backtest(
    ohlcv_df: pd.DataFrame,
    target_weights: pd.Series,
    cash_ret: pd.Series | None = None,
    fill_mode: str = "next_open",
    friction_bps: float = 10.0,
) -> dict[str, Any]:
    """Strictly causal single-asset backtest engine.

    Signal weight ``target_weights[t-1]`` computed at ``Close(t-1)`` is executed:
      - ``fill_mode='next_open'``: at ``Open(t)``. Day ``t`` captures
        ``Close(t-1) -> Open(t)`` on the prior weight ``w_{t-1}`` and
        ``Open(t) -> Close(t)`` on the newly executed weight ``w_t``, charging
        ``friction_bps`` on ``|w_t - w_{t-1}|``.
      - ``fill_mode='close'``: at ``Close(t-1)``. Day ``t`` captures
        ``Close(t-1) -> Close(t)`` on ``w_t``, charging ``friction_bps`` on
        ``|w_t - w_{t-1}|``.

    Returns
    -------
    dict with keys:
      equity_curve, weights, daily_returns, CAGR, MaxDD, Sharpe, Calmar,
      Exposure, TurnsPerYear
    """
    if fill_mode not in ("next_open", "close"):
        raise ValueError(f"fill_mode must be 'next_open' or 'close', got {fill_mode!r}")

    idx = ohlcv_df.index.intersection(target_weights.index).sort_values()
    if len(idx) < 2:
        raise ValueError("Aligned ohlcv_df and target_weights must have at least 2 rows.")

    ohlcv = ohlcv_df.loc[idx]
    w_sig = target_weights.reindex(idx).astype("float64").ffill().fillna(0.0)

    if cash_ret is None:
        cash_r = pd.Series(0.0, index=idx, dtype="float64")
    else:
        cash_r = cash_ret.reindex(idx).astype("float64").ffill().fillna(0.0)

    # Strictly causal shift: signal at Close(t-1) executes on day t
    w_exec = w_sig.shift(1).fillna(0.0)
    w_prev = w_exec.shift(1).fillna(0.0)

    turnover = (w_exec - w_prev).abs()
    cost = turnover * (friction_bps / 10000.0)

    open_p = ohlcv["Open"].astype("float64")
    close_p = ohlcv["Close"].astype("float64")
    prev_close = close_p.shift(1)

    if fill_mode == "next_open":
        r_overnight = (open_p / prev_close - 1.0).fillna(0.0)
        r_intraday = (close_p / open_p - 1.0).fillna(0.0)
        asset_ret = (1.0 + w_prev * r_overnight) * (1.0 + w_exec * r_intraday) - 1.0
        port_ret = asset_ret + (1.0 - w_exec) * cash_r - cost
    else:
        r_close = (close_p / prev_close - 1.0).fillna(0.0)
        port_ret = w_exec * r_close + (1.0 - w_exec) * cash_r - cost

    port_ret.name = "daily_returns"
    equity_curve = (1.0 + port_ret).cumprod()
    equity_curve.name = "equity_curve"
    w_exec.name = "weights"

    cal_years = (idx[-1] - idx[0]).days / 365.25
    years = cal_years if cal_years > 0 else len(idx) / 252.0

    end_eq = float(equity_curve.iloc[-1])
    cagr = float(end_eq ** (1.0 / years) - 1.0) if (years > 0 and end_eq > 0) else np.nan

    dd = equity_curve / equity_curve.cummax() - 1.0
    max_dd = float(dd.min())

    excess = port_ret - cash_r
    excess_sd = float(excess.std(ddof=1))
    sharpe = float((excess.mean() / excess_sd) * np.sqrt(252.0)) if excess_sd > 0 else 0.0

    calmar = float(cagr / abs(max_dd)) if (max_dd < 0 and np.isfinite(cagr)) else np.nan
    exposure = float(w_exec.abs().mean())
    turns_per_year = float(turnover.sum() / years) if years > 0 else 0.0

    return {
        "equity_curve": equity_curve,
        "weights": w_exec,
        "daily_returns": port_ret,
        "CAGR": cagr,
        "MaxDD": max_dd,
        "Sharpe": sharpe,
        "Calmar": calmar,
        "Exposure": exposure,
        "TurnsPerYear": turns_per_year,
    }


def _verify_panel(panel_dict: dict[str, Any]) -> None:
    """Print coverage, NaN diagnostics, and run a quick backtest sanity check."""
    targets = panel_dict["targets"]
    macro = panel_dict["macro"]
    cash_ret = panel_dict["cash_ret"]

    print(f"Cache file: {CACHE_PATH} ({CACHE_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Splits: IS=[{IS_START}, {IS_END}], OOS=[{OOS_START}, present]")
    print("\n--- TARGETS ---")
    for sym, df in targets.items():
        is_slice = df.loc[IS_START:]
        nans_full = int(df[["Open", "High", "Low", "Close"]].isna().sum().sum())
        nans_is = int(is_slice[["Open", "High", "Low", "Close"]].isna().sum().sum())
        print(
            f"  {sym:6s} | rows={len(df):4d} | {df.index[0].date()} -> {df.index[-1].date()} "
            f"| OHLC NaNs (full/IS+OOS)={nans_full}/{nans_is}"
        )

    print("\n--- MACRO (post-ffill, no backfill) ---")
    macro_is = macro.loc[IS_START:]
    print(f"  Macro shape: {macro.shape} | {macro.index[0].date()} -> {macro.index[-1].date()}")
    for col in macro.columns:
        first_valid = macro[col].first_valid_index()
        nans_full = int(macro[col].isna().sum())
        nans_is = int(macro_is[col].isna().sum())
        print(
            f"  {col:10s} | first_valid={first_valid.date() if first_valid is not None else 'NONE'} "
            f"| last={macro[col].iloc[-1]:8.3f} | NaNs (full/IS+OOS)={nans_full}/{nans_is}"
        )

    print(
        f"\n--- CASH_RET ---\n  rows={len(cash_ret)} | {cash_ret.index[0].date()} -> {cash_ret.index[-1].date()} "
        f"| NaNs={int(cash_ret.isna().sum())} | mean_ann={cash_ret.mean() * 252 * 100:.2f}%"
    )

    # Sanity check: Buy & Hold QQQ in both next_open and close modes over IS+OOS
    qqq = targets["QQQ"].loc[IS_START:]
    ones = pd.Series(1.0, index=qqq.index)
    bt_open = run_causal_backtest(qqq, ones, cash_ret, fill_mode="next_open", friction_bps=10.0)
    bt_close = run_causal_backtest(qqq, ones, cash_ret, fill_mode="close", friction_bps=10.0)
    print("\n--- BACKTEST SANITY (QQQ B&H 2008-present, 10bps) ---")
    for label, bt in (("next_open", bt_open), ("close    ", bt_close)):
        print(
            f"  {label} | CAGR={bt['CAGR']*100:5.2f}% | MaxDD={bt['MaxDD']*100:6.2f}% "
            f"| Sharpe={bt['Sharpe']:4.2f} | Calmar={bt['Calmar']:4.2f} "
            f"| Exp={bt['Exposure']*100:5.1f}% | Turns/Yr={bt['TurnsPerYear']:4.2f}"
        )


if __name__ == "__main__":
    data = load_panel(force_refresh=True)
    _verify_panel(data)

