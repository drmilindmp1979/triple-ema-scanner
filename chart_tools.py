"""Reusable TradingView / Zerodha-style chart toolbar helpers for Plotly charts.

Provides:
  - Plotly modebar config with pan + scrollZoom + Trendline (drawline),
    Freehand Arc / iHS curve (drawopenpath), Circle/Oval (drawcircle),
    Rectangle (drawrect), and Erase (eraseshape).
  - Compact Streamlit toolbar for Fixed Horizontal Lines, Auto Fibonacci Retracement
    (default: Recent Major Swing; optional: Visible Window or Manual High/Low) with
    high-contrast, non-overlapping right-margin pill labels, TradingView-style
    Profit/Loss R:R Bar, and 1-click Open on TradingView link.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PLOTLY_PRO_CONFIG: dict[str, Any] = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToAdd": [
        "drawline",
        "drawopenpath",
        "drawcircle",
        "drawrect",
        "eraseshape",
    ],
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

# Crisp high-contrast palette (bright text inside dark pill badges)
FIB_LEVELS: list[tuple[float, str]] = [
    (0.0, "#CBD5E1"),
    (0.236, "#60A5FA"),
    (0.382, "#34D399"),
    (0.5, "#FBBF24"),
    (0.618, "#FB923C"),
    (0.786, "#F87171"),
    (1.0, "#CBD5E1"),
]


def detect_fib_swing(
    plot_df: pd.DataFrame,
    mode: str = "Recent Swing (Auto)",
    *,
    manual_high: float = 0.0,
    manual_low: float = 0.0,
    lookback_weeks_before_peak: int = 78,
) -> dict[str, Any]:
    """Return {high, low, high_dt, low_dt, start_dt} for Fibonacci retracement."""
    if plot_df.empty:
        return {"high": 0.0, "low": 0.0, "high_dt": None, "low_dt": None, "start_dt": None}

    if mode == "Manual High / Low" and manual_high > manual_low > 0:
        return {
            "high": float(manual_high),
            "low": float(manual_low),
            "high_dt": plot_df.index[-1],
            "low_dt": plot_df.index[0],
            "start_dt": plot_df.index[0],
        }

    if mode == "Visible Window":
        hi_idx = plot_df["High"].idxmax()
        lo_idx = plot_df["Low"].idxmin()
        return {
            "high": float(plot_df.loc[hi_idx, "High"]),
            "low": float(plot_df.loc[lo_idx, "Low"]),
            "high_dt": hi_idx,
            "low_dt": lo_idx,
            "start_dt": min(hi_idx, lo_idx),
        }

    # Default: Recent Major Swing (find major peak, then lowest trough in prior ~1.5Y rally leg)
    # Focus peak search on the latest ~104 weeks (2Y) so ancient secular highs don't hijack recent legs
    peak_scope = plot_df.tail(min(len(plot_df), 104))
    hi_idx = peak_scope["High"].idxmax()
    hi_pos = int(plot_df.index.get_loc(hi_idx))
    lo_start_pos = max(0, hi_pos - lookback_weeks_before_peak)
    pre_peak = plot_df.iloc[lo_start_pos : hi_pos + 1]
    if pre_peak.empty or len(pre_peak) < 4:
        lo_idx = plot_df["Low"].idxmin()
    else:
        lo_idx = pre_peak["Low"].idxmin()
    lo_val = float(plot_df.loc[lo_idx, "Low"])
    hi_val = float(plot_df.loc[hi_idx, "High"])
    # Guard if peak happens to sit near/below trough (e.g. steady downtrend)
    if hi_val <= lo_val:
        hi_idx = plot_df["High"].idxmax()
        lo_idx = plot_df["Low"].idxmin()
        hi_val = float(plot_df.loc[hi_idx, "High"])
        lo_val = float(plot_df.loc[lo_idx, "Low"])
    return {
        "high": hi_val,
        "low": lo_val,
        "high_dt": hi_idx,
        "low_dt": lo_idx,
        "start_dt": min(hi_idx, lo_idx),
    }


def render_chart_tools_bar(
    key_prefix: str,
    *,
    last_close: float = 0.0,
    default_entry: float | None = None,
    default_target: float | None = None,
    default_sl: float | None = None,
    tv_symbol: str | None = None,
    plot_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Render a compact horizontal drawing/pattern toolbar above a Plotly chart."""
    with st.expander("Drawing, Fibonacci & Profit/Loss Bar Tools (Trendline · iHS Arc · Horizontal · R:R)", expanded=False, icon=":material/draw:"):
        c1, c2, c3, c4 = st.columns([1.15, 1.15, 1.8, 0.9], vertical_alignment="center")
        with c1:
            show_fib = st.checkbox("Auto Fibonacci (0–100%)", value=False, key=f"{key_prefix}_fib_on")
        with c2:
            show_rr = st.checkbox("Profit / Loss (R:R) Bar", value=False, key=f"{key_prefix}_rr_on")
        with c3:
            hlines_raw = st.text_input(
                "Fixed Horizontal Line(s) (comma-sep ₹)",
                value="",
                placeholder="e.g. 2307, 2777.6, 3000",
                key=f"{key_prefix}_hlines",
            )
        with c4:
            if tv_symbol:
                st.link_button(
                    "TradingView ↗",
                    f"https://in.tradingview.com/chart/?symbol={tv_symbol}",
                    width="stretch",
                )

        fib_mode = "Recent Swing (Auto)"
        fib_man_hi = 0.0
        fib_man_lo = 0.0
        if show_fib:
            cf1, cf2, cf3 = st.columns([1.5, 1.0, 1.0], vertical_alignment="bottom")
            with cf1:
                fib_mode = st.selectbox(
                    "Fibonacci Anchor",
                    options=["Recent Swing (Auto)", "Visible Window", "Manual High / Low"],
                    index=0,
                    key=f"{key_prefix}_fib_mode",
                )
            if fib_mode == "Manual High / Low":
                def_hi = float(plot_df["High"].max()) if (plot_df is not None and not plot_df.empty) else max(last_close * 1.2, 100.0)
                def_lo = float(plot_df["Low"].min()) if (plot_df is not None and not plot_df.empty) else max(last_close * 0.8, 50.0)
                with cf2:
                    fib_man_hi = st.number_input("Swing High (0%)", min_value=0.01, value=round(def_hi, 2), key=f"{key_prefix}_fib_hi")
                with cf3:
                    fib_man_lo = st.number_input("Swing Low (100%)", min_value=0.01, value=round(def_lo, 2), key=f"{key_prefix}_fib_lo")

            if plot_df is not None and not plot_df.empty:
                sw = detect_fib_swing(plot_df, mode=fib_mode, manual_high=fib_man_hi, manual_low=fib_man_lo)
                hi_s, lo_s = sw["high"], sw["low"]
                rng_s = hi_s - lo_s
                if rng_s > 0:
                    hi_lbl = sw["high_dt"].strftime("%b %y") if (sw["high_dt"] is not None and fib_mode != "Manual High / Low") else "Manual"
                    lo_lbl = sw["low_dt"].strftime("%b %y") if (sw["low_dt"] is not None and fib_mode != "Manual High / Low") else "Manual"
                    lvls_txt = " · ".join(f"**{r*100:.1f}%:** `{hi_s - rng_s*r:,.1f}`" for r, _ in FIB_LEVELS[1:-1])
                    st.caption(f"📐 **Fib Anchor ({fib_mode}):** `{lo_s:,.1f}` ({lo_lbl}) → **`{hi_s:,.1f}`** ({hi_lbl})  |  {lvls_txt}")

        rr_vals = {"entry": 0.0, "target": 0.0, "sl": 0.0}
        if show_rr:
            base = float(default_entry or last_close or 100.0)
            def_t = float(default_target or round(base * 1.15, 2))
            def_s = float(default_sl or round(base * 0.90, 2))
            cr1, cr2, cr3, cr4 = st.columns([1, 1, 1, 1.3], vertical_alignment="bottom")
            with cr1:
                rr_e = st.number_input("Entry ₹", min_value=0.01, value=max(0.01, base), key=f"{key_prefix}_rr_e")
            with cr2:
                rr_t = st.number_input("Target ₹", min_value=0.01, value=max(0.01, def_t), key=f"{key_prefix}_rr_t")
            with cr3:
                rr_s = st.number_input("Stop Loss ₹", min_value=0.01, value=max(0.01, def_s), key=f"{key_prefix}_rr_s")
            with cr4:
                rew = rr_t - rr_e
                rsk = rr_e - rr_s
                rew_p = (rew / rr_e * 100.0) if rr_e > 0 else 0.0
                rsk_p = (rsk / rr_e * 100.0) if rr_e > 0 else 0.0
                rr_ratio = (rew / rsk) if rsk > 0 else 0.0
                st.caption(f"**Target:** `{rew_p:+.1f}%` · **Risk:** `-{rsk_p:.1f}%` · **R:R:** **`{rr_ratio:.2f}x`**")
            rr_vals = {"entry": rr_e, "target": rr_t, "sl": rr_s}

        st.caption(
            "**Mouse & Toolbar Guide:** Drag chart to **pan/center** · Scroll wheel to **zoom** · Double-click to **reset**. "
            "Top-right chart icons: **╱ Trendline** · **∿ Freehand Arc (draw iHS / Cup)** · **○ Circle (Head/Shoulders)** · **▭ Box** · **⌫ Erase**."
        )

    hlines: list[float] = []
    for tok in (hlines_raw or "").split(","):
        s = tok.strip().replace("₹", "")
        if not s:
            continue
        try:
            v = float(s)
            if v > 0:
                hlines.append(v)
        except ValueError:
            pass

    return {
        "show_fib": show_fib,
        "fib_mode": fib_mode,
        "fib_manual_high": fib_man_hi,
        "fib_manual_low": fib_man_lo,
        "show_rr": show_rr,
        "rr": rr_vals,
        "hlines": hlines,
    }


def apply_chart_overlays(
    fig: go.Figure,
    plot_df: pd.DataFrame,
    tools: dict[str, Any],
    *,
    row: int = 1,
    col: int = 1,
) -> go.Figure:
    """Apply fixed horizontal lines, readable right-margin Fibonacci pills, and TradingView Profit/Loss R:R box."""
    if plot_df.empty:
        return fig

    dates = plot_df.index
    x_right = dates[-1]

    # 1. Fixed Horizontal Lines
    for lvl in tools.get("hlines") or []:
        fig.add_hline(
            y=float(lvl),
            line_dash="solid",
            line_color="#E2E8F0",
            line_width=1.4,
            annotation_text=f"  {float(lvl):,.2f}  ",
            annotation_position="top left",
            annotation_font={"color": "#F8FAFC", "size": 11},
            annotation_bgcolor="rgba(15, 23, 42, 0.92)",
            annotation_bordercolor="#CBD5E1",
            annotation_borderwidth=1,
            row=row,
            col=col,
        )

    # 2. Auto Fibonacci Retracement — clean right-margin pill badges (ZERO overlap with candles!)
    if tools.get("show_fib"):
        sw = detect_fib_swing(
            plot_df,
            mode=str(tools.get("fib_mode") or "Recent Swing (Auto)"),
            manual_high=float(tools.get("fib_manual_high") or 0.0),
            manual_low=float(tools.get("fib_manual_low") or 0.0),
        )
        hi = sw["high"]
        lo = sw["low"]
        rng = hi - lo
        x_start = sw["start_dt"] if sw["start_dt"] is not None else dates[0]
        if rng > 0:
            # Push label neatly into clear space to the right of the last candle
            x_line_end = x_right + pd.Timedelta(weeks=3)
            x_axis_pad = x_right + pd.Timedelta(weeks=36)
            for ratio, clr in FIB_LEVELS:
                px = hi - rng * ratio
                is_edge = ratio in (0.0, 1.0)
                fig.add_shape(
                    type="line",
                    x0=x_start,
                    x1=x_line_end,
                    y0=px,
                    y1=px,
                    line={"color": clr, "width": 1.6 if ratio in (0.382, 0.5, 0.618) else 1.15, "dash": "solid" if is_edge else "dash"},
                    row=row,
                    col=col,
                )
                fig.add_annotation(
                    x=x_line_end,
                    y=px,
                    text=f"<b>{ratio*100:.1f}%</b>  {px:,.1f}",
                    showarrow=False,
                    xanchor="left",
                    yanchor="middle",
                    font={"color": clr, "size": 11},
                    bgcolor="rgba(15, 23, 42, 0.94)",
                    bordercolor=clr,
                    borderwidth=1,
                    borderpad=3,
                    row=row,
                    col=col,
                )
            # Expand right x-axis range so pill badges sit completely outside the candles & never clip
            fig.update_xaxes(range=[dates[0], x_axis_pad], row=row, col=col)
            fig.update_yaxes(range=[lo - rng * 0.12, hi + rng * 0.10], row=row, col=col)

    # 3. TradingView-style Profit / Loss (R:R) Position Bar
    if tools.get("show_rr"):
        rr = tools.get("rr") or {}
        ent = float(rr.get("entry") or 0.0)
        tgt = float(rr.get("target") or 0.0)
        sl = float(rr.get("sl") or 0.0)
        if ent > 0:
            span = max(12, len(dates) // 5)
            x0 = dates[max(0, len(dates) - span)]
            x1 = x_right
            if tgt > ent:
                fig.add_shape(
                    type="rect", x0=x0, x1=x1, y0=ent, y1=tgt,
                    fillcolor="rgba(34, 197, 94, 0.18)",
                    line={"color": "#22C55E", "width": 1.4},
                    row=row, col=col,
                )
            if sl < ent:
                fig.add_shape(
                    type="rect", x0=x0, x1=x1, y0=sl, y1=ent,
                    fillcolor="rgba(239, 68, 68, 0.18)",
                    line={"color": "#EF4444", "width": 1.4},
                    row=row, col=col,
                )
            if tgt > ent and sl < ent:
                ratio = (tgt - ent) / max(ent - sl, 1e-6)
                fig.add_annotation(
                    x=x0, y=tgt,
                    text=f"<b>Profit +{(tgt/ent-1)*100:.1f}% | R:R {ratio:.2f}x</b>",
                    showarrow=False, xanchor="left", yanchor="bottom",
                    font={"color": "#4ADE80", "size": 11},
                    bgcolor="rgba(15, 23, 42, 0.90)",
                    bordercolor="#22C55E",
                    borderwidth=1,
                    borderpad=3,
                    row=row, col=col,
                )
                fig.add_annotation(
                    x=x0, y=sl,
                    text=f"<b>Risk -{(1-sl/ent)*100:.1f}%</b>",
                    showarrow=False, xanchor="left", yanchor="top",
                    font={"color": "#F87171", "size": 11},
                    bgcolor="rgba(15, 23, 42, 0.90)",
                    bordercolor="#EF4444",
                    borderwidth=1,
                    borderpad=3,
                    row=row, col=col,
                )

    return fig
