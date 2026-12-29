"""Reusable TradingView / Zerodha-style chart toolbar helpers for Plotly charts.

Provides:
  - Plotly modebar config with pan + scrollZoom + Trendline (drawline),
    Freehand Arc / iHS curve (drawopenpath), Circle/Oval (drawcircle),
    Rectangle (drawrect), and Erase (eraseshape).
  - Compact Streamlit toolbar for Fixed Horizontal Lines, Auto Fibonacci Retracement
    (0 / 23.6 / 38.2 / 50 / 61.8 / 78.6 / 100%), TradingView-style Profit/Loss R:R Bar,
    and 1-click Open on TradingView link.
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

FIB_LEVELS: list[tuple[float, str]] = [
    (0.0, "#94A3B8"),
    (0.236, "#60A5FA"),
    (0.382, "#34D399"),
    (0.5, "#FBBF24"),
    (0.618, "#F97316"),
    (0.786, "#F87171"),
    (1.0, "#94A3B8"),
]


def render_chart_tools_bar(
    key_prefix: str,
    *,
    last_close: float = 0.0,
    default_entry: float | None = None,
    default_target: float | None = None,
    default_sl: float | None = None,
    tv_symbol: str | None = None,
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

    return {"show_fib": show_fib, "show_rr": show_rr, "rr": rr_vals, "hlines": hlines}


def apply_chart_overlays(
    fig: go.Figure,
    plot_df: pd.DataFrame,
    tools: dict[str, Any],
    *,
    row: int = 1,
    col: int = 1,
) -> go.Figure:
    """Apply fixed horizontal lines, Auto Fibonacci retracement, and TradingView Profit/Loss R:R box."""
    if plot_df.empty:
        return fig

    dates = plot_df.index
    x_right = dates[-1]
    x_fib_start = dates[0]

    # 1. Fixed Horizontal Lines
    for lvl in tools.get("hlines") or []:
        fig.add_hline(
            y=float(lvl),
            line_dash="solid",
            line_color="#E2E8F0",
            line_width=1.4,
            annotation_text=f"H-Line: {float(lvl):,.2f}",
            annotation_position="top left",
            annotation_font_color="#E2E8F0",
            row=row,
            col=col,
        )

    # 2. Auto Fibonacci Retracement (High -> Low of visible bars)
    if tools.get("show_fib"):
        hi = float(plot_df["High"].max())
        lo = float(plot_df["Low"].min())
        rng = hi - lo
        if rng > 0:
            for ratio, clr in FIB_LEVELS:
                px = hi - rng * ratio
                fig.add_shape(
                    type="line",
                    x0=x_fib_start,
                    x1=x_right,
                    y0=px,
                    y1=px,
                    line={"color": clr, "width": 1.1, "dash": "dash" if ratio not in (0.0, 1.0) else "solid"},
                    row=row,
                    col=col,
                )
                fig.add_annotation(
                    x=x_right,
                    y=px,
                    text=f"Fib {ratio*100:.1f}% ({px:,.1f})",
                    showarrow=False,
                    xanchor="right",
                    yanchor="bottom",
                    font={"color": clr, "size": 10},
                    row=row,
                    col=col,
                )

    # 3. TradingView-style Profit / Loss (R:R) Position Bar
    if tools.get("show_rr"):
        rr = tools.get("rr") or {}
        ent = float(rr.get("entry") or 0.0)
        tgt = float(rr.get("target") or 0.0)
        sl = float(rr.get("sl") or 0.0)
        if ent > 0:
            # Place box across the right ~20% of visible bars (minimum 12 bars wide)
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
                    text=f"Profit +{(tgt/ent-1)*100:.1f}% | R:R {ratio:.2f}x",
                    showarrow=False, xanchor="left", yanchor="bottom",
                    font={"color": "#4ADE80", "size": 11},
                    row=row, col=col,
                )
                fig.add_annotation(
                    x=x0, y=sl,
                    text=f"Risk -{(1-sl/ent)*100:.1f}%",
                    showarrow=False, xanchor="left", yanchor="top",
                    font={"color": "#F87171", "size": 11},
                    row=row, col=col,
                )

    return fig
