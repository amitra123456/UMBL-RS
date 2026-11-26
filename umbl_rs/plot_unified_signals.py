"""Publication-grade dark-theme visual charts for the Unified Top/Bottom Engine.

Generates two PNG charts saved directly to the coordinator's artifacts directory:
  1. `unified_top_bottom_qqq_spy_goog.png`:
       3-panel OOS (2020-2026) price & signal chart for QQQ, SPY, and GOOG (Hybrid)
       showing CASH red shading, Stage-1 Early Top Warning amber diamonds,
       Stage-2 SELL crimson down arrows, Early Bottom / DC-Cleared BUY bright green
       up arrows, and a live 2026-11-25 status badge on each panel.
  2. `unified_equity_curves_oos.png`:
       3x2 OOS (2020-2026) Equity Curve (left) + Drawdown (right) comparison of
       Unified Two-Stage Engine vs Buy & Hold vs Plain SMA200 for QQQ, NQ=F (MNQ),
       and GOOG (Hybrid).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from umbl_rs.instruments_engine import sma200_weights
from umbl_rs.shared_data import (
    OOS_START,
    load_panel,
    run_causal_backtest,
)
from umbl_rs.unified_backtester import (
    DEFAULT_FRICTION_BPS,
    compute_unified_weights,
)

ARTIFACTS_DIR: Path = Path(
    r"docs/charts"
)
SIGNALS_PNG: Path = ARTIFACTS_DIR / "unified_top_bottom_qqq_spy_goog.png"
EQUITY_PNG: Path = ARTIFACTS_DIR / "unified_equity_curves_oos.png"

# Dark theme palette
BG_FIG = "#0B0F17"
BG_AX = "#111827"
GRID_COL = "#1F2937"
TEXT_MAIN = "#F3F4F6"
TEXT_MUTED = "#9CA3AF"
SPINE_COL = "#374151"

COL_PRICE = "#E5E7EB"
COL_EMA20 = "#38BDF8"
COL_CASH_SHADE = "#DC2626"
COL_TRIM_SHADE = "#F59E0B"
COL_WARN = "#FBBF24"      # Amber diamond
COL_SELL = "#EF4444"      # Crimson down arrow
COL_FAST_BUY = "#22C55E"  # Bright green up arrow (Fast Bottom)
COL_TREND_BUY = "#4ADE80" # Mint-green up arrow (Trend Re-Entry)

COL_UNI = "#38BDF8"       # Cyan/Sky for Unified Two-Stage
COL_BH = "#9CA3AF"        # Slate gray for Buy & Hold
COL_SMA = "#F59E0B"       # Amber for Plain SMA200


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": SPINE_COL,
            "axes.labelcolor": TEXT_MAIN,
            "text.color": TEXT_MAIN,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_COL,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )


def _shade_regime_spans(ax: plt.Axes, dates: pd.DatetimeIndex, mask: np.ndarray, color: str, alpha: float) -> None:
    """Shade contiguous True spans in `mask` cleanly with axvspan."""
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            start_dt = dates[i]
            end_dt = dates[j - 1]
            if i == j - 1:
                end_dt = start_dt + pd.Timedelta(days=1)
            ax.axvspan(start_dt, end_dt, color=color, alpha=alpha, linewidth=0, zorder=1)
            i = j
        else:
            i += 1


def plot_signals_panel(panel: dict[str, Any], out_path: Path = SIGNALS_PNG) -> Path:
    """Generate 3-panel OOS (2020-2026) QQQ, SPY, GOOG unified top/bottom signal chart."""
    _apply_dark_style()
    targets = panel["targets"]
    macro = panel["macro"]
    qqq_df = targets["QQQ"]

    specs = [
        ("QQQ", "QQQ — Nasdaq-100 ETF (Unified Two-Stage Top/Bottom Engine)", None),
        ("SPY", "SPY — S&P 500 ETF (Unified Two-Stage Top/Bottom Engine)", None),
        ("GOOG", "GOOG — Alphabet Inc. (Hybrid: QQQ Macro Regime + GOOG/QQQ RS & Idio Guard)", qqq_df),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(16, 13.5), sharex=True, gridspec_kw={"hspace": 0.16})
    fig.patch.set_facecolor(BG_FIG)

    fig.suptitle(
        "Unified Strictly Causal Top & Bottom Engine — OOS Signals (2020–2026)",
        fontsize=16,
        fontweight="bold",
        color=TEXT_MAIN,
        y=0.975,
    )
    fig.text(
        0.5,
        0.950,
        "Red Shading = 100% CASH (T-Bills)  |  Amber Diamonds = Stage-1 Early Top Warn (50% Trim)  |  "
        "Crimson Arrows = Stage-2 SELL  |  Green Arrows = Early Bottom / DC-Cleared BUY",
        ha="center",
        fontsize=10.5,
        color=TEXT_MUTED,
    )

    for ax, (sym, title, q_ref) in zip(axes, specs):
        df = targets[sym]
        uni = compute_unified_weights(df, macro, symbol=sym, mode="long_only_twostage", qqq_df=q_ref)

        df_oos = df.loc[OOS_START:]
        uni_oos = uni.reindex(df_oos.index)
        dates = df_oos.index
        close = df_oos["Close"]
        ema20 = uni_oos["ema20"]

        # Regime shading
        cash_mask = uni_oos["state"].isin(["CASH", "HEDGE_SHORT"]).to_numpy(dtype=bool)
        trim_mask = (uni_oos["state"] == "TRIM_50").to_numpy(dtype=bool)
        _shade_regime_spans(ax, dates, cash_mask, COL_CASH_SHADE, alpha=0.16)
        _shade_regime_spans(ax, dates, trim_mask, COL_TRIM_SHADE, alpha=0.10)

        # Price & EMA20
        ax.plot(dates, close, color=COL_PRICE, linewidth=1.35, label=f"{sym} Close", zorder=3)
        ax.plot(dates, ema20, color=COL_EMA20, linewidth=0.85, alpha=0.55, linestyle="-", label="EMA20", zorder=2)

        # Signals
        warn_idx = uni_oos.index[uni_oos["early_warn_signal"]]
        sell_idx = uni_oos.index[uni_oos["sell_signal"]]
        fast_idx = uni_oos.index[uni_oos["fast_buy_signal"]]
        trend_idx = uni_oos.index[uni_oos["trend_buy_signal"]]

        if len(warn_idx) > 0:
            ax.scatter(
                warn_idx,
                close.loc[warn_idx] * 1.022,
                marker="D",
                s=44,
                color=COL_WARN,
                edgecolors="#111827",
                linewidths=0.6,
                zorder=5,
                label="Stage-1 Early Warn (50% Trim)",
            )
        if len(sell_idx) > 0:
            ax.scatter(
                sell_idx,
                close.loc[sell_idx] * 1.032,
                marker="v",
                s=64,
                color=COL_SELL,
                edgecolors="#111827",
                linewidths=0.6,
                zorder=6,
                label="Stage-2 SELL (Exit to CASH)",
            )
        if len(fast_idx) > 0:
            ax.scatter(
                fast_idx,
                close.loc[fast_idx] * 0.962,
                marker="^",
                s=76,
                color=COL_FAST_BUY,
                edgecolors="#052E16",
                linewidths=0.7,
                zorder=7,
                label="Fast Bottom BUY (<+3% DC-Cleared)",
            )
        if len(trend_idx) > 0:
            ax.scatter(
                trend_idx,
                close.loc[trend_idx] * 0.972,
                marker="^",
                s=52,
                color=COL_TREND_BUY,
                edgecolors="#052E16",
                linewidths=0.6,
                alpha=0.85,
                zorder=6,
                label="Trend Re-Entry BUY (DC-Cleared)",
            )

        # Live 2026-11-25 Status Badge
        last_dt = dates[-1]
        last_px = float(close.iloc[-1])
        last_r = uni_oos.iloc[-1]
        st = str(last_r["state"])
        wt = float(last_r["weight"]) * 100.0
        dc_str = "OPEN" if bool(last_r["dc_cleared"]) else "CLOSED"
        badge_edge = COL_SELL if st in ("CASH", "HEDGE_SHORT") else (COL_WARN if st == "TRIM_50" else COL_FAST_BUY)
        badge_bg = "#2A1215" if st in ("CASH", "HEDGE_SHORT") else ("#2A2112" if st == "TRIM_50" else "#0F291E")

        badge_text = (
            f"LIVE {last_dt.strftime('%Y-%m-%d')}  |  {sym}: ${last_px:,.2f}\n"
            f"Posture: {st} ({wt:.0f}% Eq)  |  DC Gate: {dc_str}\n"
            f"M_EMA5={last_r['m_ema5']:.1f}  Model_L={last_r['model_l']:.0f}  U_ZMA={last_r['u_zeroma_v2']:.1f}"
        )
        ax.text(
            0.012,
            0.94,
            badge_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color=TEXT_MAIN,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.45", facecolor=badge_bg, edgecolor=badge_edge, linewidth=1.3, alpha=0.92),
            zorder=8,
        )

        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=TEXT_MAIN, pad=6)
        ax.set_ylabel("Price ($)", fontsize=9.5, color=TEXT_MUTED)
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
        ax.grid(True, alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if sym == "QQQ":
            ax.legend(
                loc="lower right",
                ncol=3,
                frameon=True,
                facecolor=BG_FIG,
                edgecolor=SPINE_COL,
                fontsize=8.3,
                framealpha=0.9,
            )

    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Out-of-Sample Date (2020–2026)", fontsize=10, color=TEXT_MUTED)

    fig.subplots_adjust(left=0.065, right=0.985, top=0.92, bottom=0.055)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    return out_path


def plot_equity_curves_oos(panel: dict[str, Any], out_path: Path = EQUITY_PNG) -> Path:
    """Generate 3x2 OOS (2020-2026) Equity Curve + Drawdown comparison for QQQ, NQ=F, GOOG."""
    _apply_dark_style()
    targets = panel["targets"]
    macro = panel["macro"]
    cash_ret = panel["cash_ret"]
    qqq_df = targets["QQQ"]

    specs = [
        ("QQQ", "QQQ (Nasdaq-100 ETF)", None),
        ("NQ=F", "NQ=F (E-Mini / Micro Nasdaq Futures)", None),
        ("GOOG", "GOOG (Hybrid: QQQ Macro + RS/Idio Guard)", qqq_df),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(16.5, 13.0), sharex="col", gridspec_kw={"hspace": 0.20, "wspace": 0.14})
    fig.patch.set_facecolor(BG_FIG)

    fig.suptitle(
        "Untouched Out-of-Sample (2020–2026) Equity Curves & Drawdowns — Next-Open, 10 bps Friction, Real ^IRX Cash",
        fontsize=15,
        fontweight="bold",
        color=TEXT_MAIN,
        y=0.975,
    )
    fig.text(
        0.5,
        0.950,
        "Comparing Unified Two-Stage Top/Bottom Engine vs Buy & Hold vs Plain Close > SMA200",
        ha="center",
        fontsize=10.5,
        color=TEXT_MUTED,
    )

    for row_idx, (sym, label, q_ref) in enumerate(specs):
        ax_eq = axes[row_idx, 0]
        ax_dd = axes[row_idx, 1]

        df = targets[sym]
        df_oos = df.loc[OOS_START:]
        cr_oos = cash_ret.reindex(df_oos.index).ffill().fillna(0.0)

        w_bh = pd.Series(1.0, index=df.index, dtype="float64")
        w_sma = sma200_weights(df)
        w_uni = compute_unified_weights(df, macro, symbol=sym, mode="long_only_twostage", qqq_df=q_ref)["weight"]

        bt_bh = run_causal_backtest(df_oos, w_bh.reindex(df_oos.index), cr_oos, "next_open", DEFAULT_FRICTION_BPS)
        bt_sma = run_causal_backtest(df_oos, w_sma.reindex(df_oos.index), cr_oos, "next_open", DEFAULT_FRICTION_BPS)
        bt_uni = run_causal_backtest(df_oos, w_uni.reindex(df_oos.index), cr_oos, "next_open", DEFAULT_FRICTION_BPS)

        curves = [
            ("Unified Two-Stage", bt_uni, COL_UNI, 2.0, "-"),
            ("Plain SMA200", bt_sma, COL_SMA, 1.4, "--"),
            ("Buy & Hold", bt_bh, COL_BH, 1.3, "-"),
        ]

        for name, bt, col, lw, ls in curves:
            eq = bt["equity_curve"]
            dd = (eq / eq.cummax() - 1.0) * 100.0
            ax_eq.plot(eq.index, eq, color=col, linewidth=lw, linestyle=ls, label=name, zorder=4 if name.startswith("Unified") else 3)
            ax_dd.plot(dd.index, dd, color=col, linewidth=lw * 0.85, linestyle=ls, label=name, zorder=4 if name.startswith("Unified") else 3)
            if name.startswith("Unified"):
                ax_dd.fill_between(dd.index, dd, 0.0, color=col, alpha=0.14, zorder=2)

        # Stats box on equity panel
        stats_txt = (
            f"Strategy          CAGR    MaxDD   Shp   Cal\n"
            f"Unified 2-Stg  {bt_uni['CAGR']*100:6.2f}% {bt_uni['MaxDD']*100:7.2f}% {bt_uni['Sharpe']:5.2f} {bt_uni['Calmar']:5.2f}\n"
            f"Plain SMA200   {bt_sma['CAGR']*100:6.2f}% {bt_sma['MaxDD']*100:7.2f}% {bt_sma['Sharpe']:5.2f} {bt_sma['Calmar']:5.2f}\n"
            f"Buy & Hold     {bt_bh['CAGR']*100:6.2f}% {bt_bh['MaxDD']*100:7.2f}% {bt_bh['Sharpe']:5.2f} {bt_bh['Calmar']:5.2f}"
        )
        ax_eq.text(
            0.018,
            0.95,
            stats_txt,
            transform=ax_eq.transAxes,
            va="top",
            ha="left",
            fontsize=8.2,
            family="monospace",
            color=TEXT_MAIN,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_FIG, edgecolor=SPINE_COL, alpha=0.90),
            zorder=7,
        )

        ax_eq.set_title(f"{label} — OOS Equity ($1.00 Start)", loc="left", fontsize=11, fontweight="bold", pad=5)
        ax_dd.set_title(f"{label} — OOS Drawdown (%)", loc="left", fontsize=11, fontweight="bold", pad=5)
        ax_eq.set_ylabel("Growth of $1", fontsize=9.5, color=TEXT_MUTED)
        ax_dd.set_ylabel("Drawdown (%)", fontsize=9.5, color=TEXT_MUTED)
        ax_eq.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:.2f}"))
        ax_dd.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}%"))
        ax_dd.axhline(0.0, color=SPINE_COL, linewidth=0.8)

        for ax in (ax_eq, ax_dd):
            ax.grid(True, alpha=0.45)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        if row_idx == 0:
            ax_eq.legend(
                loc="lower right",
                frameon=True,
                facecolor=BG_FIG,
                edgecolor=SPINE_COL,
                fontsize=8.5,
                framealpha=0.92,
            )

    for col_idx in (0, 1):
        axes[-1, col_idx].xaxis.set_major_locator(mdates.YearLocator())
        axes[-1, col_idx].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axes[-1, col_idx].set_xlabel("Out-of-Sample Date (2020–2026)", fontsize=10, color=TEXT_MUTED)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.915, bottom=0.055)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    return out_path


def main() -> None:
    panel = load_panel()
    p1 = plot_signals_panel(panel, SIGNALS_PNG)
    p2 = plot_equity_curves_oos(panel, EQUITY_PNG)
    print(f"Generated: {p1} ({p1.stat().st_size / 1024:.1f} KB)")
    print(f"Generated: {p2} ({p2.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

