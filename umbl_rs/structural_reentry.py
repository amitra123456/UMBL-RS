"""
Strictly Causal 2-Step Structural Re-Entry Engine (Model S — Structure).
========================================================================
Provides post-stop / post-exit re-entry triggers without any lookahead:
  - Step 1 (50% Pilot): Descending Trendline Break + Macro Guard (Model L < 60 & Model M < 55)
  - Step 2 (Scale to 100% or V-Bottom 50% Pilot): Bullish BOS / CHoCH + Macro Guard

Every swing pivot at bar (i - right) is confirmed strictly causally at bar i once
`right` subsequent bars have closed. Truncating the input DataFrame at any date T
produces bit-identical signals on all bars <= T.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_causal_bos_choch(
    ohlcv: pd.DataFrame,
    left: int = 3,
    right: int = 2,
) -> pd.DataFrame:
    """
    Strictly causal Bullish BOS / CHoCH (horizontal swing-high break).

    A swing high at bar p = i - right is confirmed ONLY at bar i when High[p] is the
    maximum of High[p - left : p + right + 1]. `bull_bos` fires once on the first
    close strictly above the latest confirmed swing high.
    """
    h = ohlcv["High"].to_numpy(dtype=float)
    l = ohlcv["Low"].to_numpy(dtype=float)
    c = ohlcv["Close"].to_numpy(dtype=float)
    n = len(c)

    last_sh = np.full(n, np.nan)
    last_sl = np.full(n, np.nan)
    bull_bos = np.zeros(n, dtype=bool)
    bull_hl = np.zeros(n, dtype=bool)

    cur_sh = np.nan
    cur_sl = np.nan
    old_sl = np.nan
    sh_broken = False

    for i in range(left + right, n):
        p = i - right
        win_h = h[p - left : p + right + 1]
        win_l = l[p - left : p + right + 1]
        if h[p] >= np.max(win_h):
            cur_sh = float(h[p])
            sh_broken = False
        if l[p] <= np.min(win_l):
            if np.isfinite(cur_sl):
                old_sl = cur_sl
            cur_sl = float(l[p])

        last_sh[i] = cur_sh
        last_sl[i] = cur_sl

        if np.isfinite(cur_sh) and (not sh_broken) and (c[i] > cur_sh):
            bull_bos[i] = True
            sh_broken = True

        if np.isfinite(cur_sl) and np.isfinite(old_sl) and (cur_sl > old_sl):
            bull_hl[i] = True

    return pd.DataFrame(
        {
            "last_sh": last_sh,
            "last_sl": last_sl,
            "bull_bos": bull_bos,
            "bull_hl": bull_hl,
        },
        index=ohlcv.index,
    )


def compute_causal_trendline_break(
    ohlcv: pd.DataFrame,
    left: int = 5,
    right: int = 3,
    min_pivot_sep: int = 8,
    max_pivot_sep: int = 95,
    min_drop_pct: float = 0.005,
) -> pd.DataFrame:
    """
    Strictly causal Descending Trendline Breakout.

    Tracks confirmed swing highs (confirmed at bar i = p + right). Whenever the latest
    confirmed swing high forms a Lower High against a prior swing high within
    [min_pivot_sep, max_pivot_sep] bars (h1 > h2 * (1 + min_drop_pct)), projects the
    downward-sloping line forward causally and fires `tl_break` once on the first
    close strictly above the projected trendline.
    """
    h = ohlcv["High"].to_numpy(dtype=float)
    c = ohlcv["Close"].to_numpy(dtype=float)
    n = len(c)

    tl_val = np.full(n, np.nan)
    tl_break = np.zeros(n, dtype=bool)

    pivots: list[tuple[int, float]] = []
    active_line: tuple[int, float, float] | None = None
    line_broken = False

    for i in range(left + right, n):
        p = i - right
        if h[p] >= np.max(h[p - left : p + right + 1]):
            if not pivots or (p - pivots[-1][0] >= 5):
                pivots.append((p, float(h[p])))
                if len(pivots) >= 2:
                    t2, h2 = pivots[-1]
                    best_p1: tuple[int, float] | None = None
                    for t1, h1 in reversed(pivots[:-1]):
                        if t2 - t1 > max_pivot_sep:
                            break
                        if (t2 - t1 >= min_pivot_sep) and (h1 > h2 * (1.0 + min_drop_pct)):
                            best_p1 = (t1, h1)
                            break
                    if best_p1 is not None:
                        t1, h1 = best_p1
                        slope = (h2 - h1) / float(t2 - t1)
                        active_line = (t1, h1, slope)
                        line_broken = False

        if active_line is not None:
            t1, h1, slope = active_line
            proj = h1 + slope * float(i - t1)
            prev_proj = h1 + slope * float(i - 1 - t1)
            tl_val[i] = proj
            if (not line_broken) and (c[i] > proj) and (c[i - 1] <= prev_proj * 1.005):
                tl_break[i] = True
                line_broken = True

    return pd.DataFrame(
        {
            "tl_val": tl_val,
            "tl_break": tl_break,
        },
        index=ohlcv.index,
    )


def compute_structural_reentry_signals(
    ohlcv: pd.DataFrame,
    model_l: pd.Series,
    model_m: pd.Series,
    tl_left: int = 5,
    tl_right: int = 3,
    bos_left: int = 3,
    bos_right: int = 2,
    max_model_l: float = 60.0,
    max_model_m: float = 55.0,
) -> pd.DataFrame:
    """
    Combines causal Descending Trendline Break + Bullish BOS/CHoCH with the
    UMBL-RS Macro Safety Guard (Model L < 60 & Model M EMA5 < 55).
    """
    tl = compute_causal_trendline_break(ohlcv, left=tl_left, right=tl_right)
    bos = compute_causal_bos_choch(ohlcv, left=bos_left, right=bos_right)

    ml = model_l.reindex(ohlcv.index).ffill().fillna(0.0)
    mm = model_m.reindex(ohlcv.index).ffill().fillna(0.0)
    macro_ok = (ml < max_model_l) & (mm < max_model_m)

    out = pd.DataFrame(index=ohlcv.index)
    out["tl_val"] = tl["tl_val"]
    out["tl_break"] = tl["tl_break"]
    out["last_sh"] = bos["last_sh"]
    out["last_sl"] = bos["last_sl"]
    out["bull_bos"] = bos["bull_bos"]
    out["bull_hl"] = bos["bull_hl"]
    out["macro_ok"] = macro_ok
    out["tl_reentry_50"] = tl["tl_break"] & macro_ok
    out["bos_reentry_100"] = bos["bull_bos"] & macro_ok
    return out
