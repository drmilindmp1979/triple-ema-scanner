"""Streamlit + Plotly Local Web App for Triple Weekly EMA (50W/100W/200W) Scanner & NSE Index Radar."""

from __future__ import annotations

from datetime import date
import hmac
import importlib
import inspect
import io
import os
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from cloud_sync import (
    is_github_sync_enabled,
    push_all_to_github,
    sync_all_from_github,
)
import config as _cfg_mod
if "catastrophe_sl_pct" not in _cfg_mod.STRATEGY_PROFILES.get("LARGE_NEXT50", {}):
    importlib.reload(_cfg_mod)
from config import (
    CORE_NSE_INDICES,
    DEFAULT_MIN_PRICE_INR,
    DEFAULT_MIN_WEEKLY_TURNOVER_CR,
    DEFAULT_ZONE_PCT,
    HABIT_D_STEP1_PCT,
    HABIT_D_TRAIL_PCT,
    MIN_SWING_AWAY_PCT,
    POOL_DIVISOR,
    PRIORITY_UNIVERSES,
    STRATEGY_PROFILES,
    get_strategy_profile,
)
import data_manager as _dm_mod
if not hasattr(_dm_mod, "get_holiday_source_status") or not hasattr(_dm_mod, "fetch_upcoming_earnings_info"):
    importlib.reload(_dm_mod)
from data_manager import (
    fetch_all_nse_indices_catalog,
    fetch_equity_master,
    fetch_upcoming_earnings_info,
    get_cache_stats,
    get_current_week_holiday_notice,
    get_holiday_source_status,
    get_recent_ipos,
    load_watchlist,
    save_custom_constituent_csv,
    save_watchlist,
)
from scanner_service import (
    compute_nifty_regime,
    load_single_asset_deep_dive,
    run_historical_backtest,
    scan_nse_indices,
    scan_stock_universe,
)
import trade_tracker as _tt_mod
if "cat_gtt_status" not in inspect.getsource(_tt_mod.evaluate_habit_d_trade):
    importlib.reload(_tt_mod)
from trade_tracker import (
    PortfolioConfigCorruptedError,
    TradesFileCorruptedError,
    add_trade,
    allocate_sniper_slots,
    close_trade,
    delete_trade,
    evaluate_habit_d_trade,
    load_portfolio_budget,
    load_trade_weekly_df,
    load_trades,
    mark_half_booked,
    save_portfolio_budget,
    validate_trade_record,
)
from chart_tools import PLOTLY_PRO_CONFIG, apply_chart_overlays, render_chart_tools_bar
from etf_rotation_ui import render_etf_rotation_tab
from stock_portfolio import compute_stock_portfolio_metrics, load_stock_portfolio
from stock_portfolio_ui import render_stock_portfolio_subtab


def _safe_load_trades_ui() -> list[dict[str, Any]]:
    try:
        data = load_trades()
        st.session_state["trades_file_corrupted"] = False
        return data
    except TradesFileCorruptedError as exc:
        st.session_state["trades_file_corrupted"] = True
        st.error(f"Trade file error: {exc} Position sizing is paused—use 'Pull from GitHub' in Tab 5 or repair data/my_trades.json.")
        return []
import alerts as _al_mod
if "cat_trigger_px" not in inspect.getsource(_al_mod.compute_order_execution_ticket):
    importlib.reload(_al_mod)
from alerts import (
    filter_alerts_for_dispatch,
    load_alert_settings,
    save_alert_settings,
    send_email_alerts,
    send_habit_d_telegram_alerts,
    send_telegram_alerts,
)
from verdict_engine import sniper_mask_df

st.set_page_config(
    page_title="Triple Weekly EMA Scanner — NSE",
    page_icon=":material/candlestick_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "scan_result": None,
        "index_scan_result": None,
        "backtest_df": None,
        "scan_universe_select": PRIORITY_UNIVERSES[0],
        "playbook_lock_on": True,
        "selected_deep_dive_id": "ASHOKLEY",
        "selected_deep_dive_type": "STOCK",
        "selected_deep_dive_ema": 100,
        "selected_deep_dive_universe": PRIORITY_UNIVERSES[0],
        "backtest_universe": PRIORITY_UNIVERSES[0],
        "alert_settings": load_alert_settings(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if not st.session_state.get("gh_bootstrapped"):
        st.session_state["gh_bootstrapped"] = True
        if is_github_sync_enabled():
            ok_sync, msg_sync = sync_all_from_github()
            st.session_state["gh_last_sync_status"] = (ok_sync, msg_sync)


def _set_deep_dive_target(
    asset_id: str,
    asset_type: str,
    ema_period: int,
    universe_name: str | None = None,
) -> None:
    """Update Deep-Dive target and reset widget keys so Tab 2 reflects cross-tab clicks cleanly."""
    st.session_state["selected_deep_dive_id"] = asset_id
    st.session_state["selected_deep_dive_type"] = asset_type
    st.session_state["selected_deep_dive_ema"] = int(ema_period)
    if universe_name:
        st.session_state["selected_deep_dive_universe"] = universe_name
    st.session_state["dd_asset_type"] = asset_type
    st.session_state["dd_ema_select"] = int(ema_period)
    for k in ("dd_index_select", "dd_stock_select", "dd_stock_input"):
        st.session_state.pop(k, None)


def _enforce_optional_access_pin() -> None:
    """If APP_ACCESS_PIN is configured in env/st.secrets, require PIN entry before loading private data."""
    expected = (os.getenv("APP_ACCESS_PIN") or "").strip()
    if not expected:
        try:
            if "APP_ACCESS_PIN" in st.secrets:
                expected = str(st.secrets["APP_ACCESS_PIN"]).strip()
        except Exception:
            expected = ""
    if not expected or st.session_state.get("pin_unlocked"):
        return
    st.title("Triple Weekly EMA Scanner — Private Access")
    with st.form("pin_unlock_form"):
        entered = st.text_input("Enter Access PIN", type="password")
        if st.form_submit_button("Unlock", type="primary"):
            if hmac.compare_digest(entered.strip(), expected):
                st.session_state["pin_unlocked"] = True
                st.rerun()
            else:
                st.error("Incorrect PIN.")
    st.stop()


_enforce_optional_access_pin()
_init_state()


@st.cache_data(ttl=180, show_spinner=False)
def _cached_nifty_regime() -> dict[str, Any]:
    return compute_nifty_regime(force_refresh=False)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_index_catalog() -> pd.DataFrame:
    return fetch_all_nse_indices_catalog(force_refresh=False)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_equity_master() -> pd.DataFrame:
    return fetch_equity_master(force_refresh=False)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_trade_weekly_df(symbol: str, asset_type: str = "STOCK") -> pd.DataFrame:
    return load_trade_weekly_df(symbol, asset_type)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_deep_dive(
    identifier: str,
    asset_type: str,
    zone_pct: float,
    min_swing_away_pct: float,
    universe_name: str,
) -> dict[str, Any]:
    return load_single_asset_deep_dive(
        identifier,
        asset_type=asset_type,
        zone_pct=zone_pct,
        min_swing_away_pct=min_swing_away_pct,
        universe_name=universe_name,
    )


@st.cache_data(ttl=900, show_spinner=False)
def _cached_earnings_info(symbol: str) -> dict[str, Any]:
    return fetch_upcoming_earnings_info(symbol)


def _verdict_badge_label(verdict: str) -> str:
    if "CONFIRMED BUY" in verdict:
        return f":green-badge[{verdict}]"
    if "BUY ON DIP" in verdict:
        return f":blue-badge[{verdict}]"
    if "LIVE WATCH" in verdict:
        return f":orange-badge[{verdict}]"
    if "FULL PROFIT" in verdict or "AVOID" in verdict:
        return f":red-badge[{verdict}]"
    if "PARTIAL PROFIT" in verdict:
        return f":yellow-badge[{verdict}]"
    return f":gray-badge[{verdict}]"


def _pattern_badge_label(tier: str) -> str:
    if "A+ Rising" in tier:
        return f":green-badge[{tier}]"
    if "A Rising" in tier:
        return f":blue-badge[{tier}]"
    if "Profit Climax" in tier:
        return f":yellow-badge[{tier}]"
    return f":gray-badge[{tier}]"


def _guard_badge_label(g: str) -> str:
    if "⚠" in g:
        return f":orange-badge[{g}]"
    if "✓" in g:
        return f":green-badge[{g}]"
    return f":gray-badge[{g}]"


def _render_should_buy_box(item: dict[str, Any]) -> None:
    exec_cmd = item.get("execution_action")
    advice = item.get("action_advice")
    if not exec_cmd and not advice:
        if item.get("why_verdict_text"):
            st.info(f"**Why {item['verdict']} ({item['conviction_score']}%):** {item['why_verdict_text']}")
        return
    headline = item.get("action_headline", item.get("verdict", ""))
    if exec_cmd:
        msg = f"**{headline}:** `{exec_cmd}`  \n{advice or ''}"
    else:
        msg = f"**{headline}:** {advice}"
    verdict = item.get("verdict", "")
    rs_label = item.get("rs_label", "")
    if verdict == "CONFIRMED BUY":
        st.success(msg)
    elif verdict in {"FULL PROFIT BOOK / EXIT", "AVOID / BREAKDOWN RISK"}:
        st.error(msg)
    elif rs_label == "VALUE TRAP" or verdict in {"LIVE WATCH", "PARTIAL PROFIT BOOK (Trim 25-50%)"}:
        st.warning(msg)
    else:
        st.info(msg)

    slot_rec = item.get("slot_recommendation")
    if slot_rec and verdict == "CONFIRMED BUY":
        p_div = int(item.get("pool_divisor", POOL_DIVISOR))
        st.caption(f"**Portfolio Slot Plan (Pool ÷ {p_div}):** `{slot_rec}`")

    guards = item.get("guard_badges") or []
    if guards:
        with st.container(horizontal=True):
            st.caption("Execution Guards:")
            for g in guards:
                st.markdown(_guard_badge_label(g))


def _build_deep_dive_chart(
    identifier: str,
    weekly_df: pd.DataFrame,
    selected_ema: int,
    episodes: list[dict[str, Any]],
    zone_pct: float,
    habit_d_levels: dict[str, Any] | None = None,
    lookback_bars: int = 260,
) -> go.Figure:
    """Create 3-row interactive Plotly chart: Price+EMAs+±2% Band+Touch Pins, 14W RSI, Volume/RVOL."""
    plot_df = weekly_df.tail(lookback_bars).copy()
    dates = plot_df.index

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.60, 0.20, 0.20],
        subplot_titles=(
            f"{identifier} — Weekly Price & 50W / 100W / 200W EMAs (±{zone_pct:.1f}% Band around {selected_ema}W)",
            "14-Week Wilder RSI",
            "Weekly Volume / Turnover vs. 20W SMA",
        ),
    )

    # Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=dates,
            open=plot_df["Open"],
            high=plot_df["High"],
            low=plot_df["Low"],
            close=plot_df["Close"],
            name="Weekly OHLC",
            increasing_line_color="#34D399",
            decreasing_line_color="#F87171",
        ),
        row=1,
        col=1,
    )

    # ±zone_pct band around selected EMA
    ema_col = f"EMA_{selected_ema}"
    if ema_col in plot_df.columns and plot_df[ema_col].notna().any():
        upper_band = plot_df[ema_col] * (1.0 + zone_pct / 100.0)
        lower_band = plot_df[ema_col] * (1.0 - zone_pct / 100.0)
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=upper_band,
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=lower_band,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(96, 165, 250, 0.14)",
                name=f"±{zone_pct:.1f}% Zone ({selected_ema}W)",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    ema_colors = {50: "#22C55E", 100: "#3B82F6", 200: "#EF4444"}  # Green 50W, Blue 100W, Red 200W (TradingView match)
    for p in (50, 100, 200):
        col = f"EMA_{p}"
        if col in plot_df.columns and plot_df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=plot_df[col],
                    mode="lines",
                    name=f"{p}W EMA",
                    line={"color": ema_colors[p], "width": 2.4 if p == selected_ema else 1.6},
                ),
                row=1,
                col=1,
            )

    # Touch episode arrows/pins (last 5 completed touches) with plain-English gain labels
    visible_start = dates.min().strftime("%Y-%m-%d")
    pin_x, pin_y, pin_text, pin_hover = [], [], [], []
    for ep in episodes[-5:][::-1]:
        if ep["touch_date"] >= visible_start:
            dt_ts = pd.Timestamp(ep["touch_date"])
            # Place arrow just under the candle low if available in plot_df
            low_here = float(plot_df.loc[dt_ts, "Low"]) * 0.975 if dt_ts in plot_df.index else ep["touch_close"] * 0.97
            gain_lbl = f"+{ep['mfe_pct']:.0f}%" if ep["mfe_pct"] >= 10 else f"{ep['mae_pct']:.0f}%"
            pin_x.append(dt_ts)
            pin_y.append(low_here)
            pin_text.append(f"{dt_ts.strftime('%b %y')} ({gain_lbl})")
            pin_hover.append(
                f"<b>Touch: {dt_ts.strftime('%d %b %Y')}</b><br>"
                f"Touch Price: {ep['touch_close']:,.2f} (EMA {ep['ema_at_touch']:,.2f})<br>"
                f"Max Rebound: {ep['mfe_pct']:+.1f}%<br>"
                f"Worst Dip First: {ep['mae_pct']:+.1f}%<br>"
                f"14W RSI: {ep['rsi_at_touch']}"
            )
    if pin_x:
        fig.add_trace(
            go.Scatter(
                x=pin_x,
                y=pin_y,
                mode="markers+text",
                text=pin_text,
                textposition="bottom center",
                textfont={"color": "#FBBF24", "size": 11},
                hovertext=pin_hover,
                hoverinfo="text",
                marker={"size": 12, "color": "#FBBF24", "symbol": "triangle-up"},
                name="Past EMA Touches",
            ),
            row=1,
            col=1,
        )

    # Habit D Trade Plan / Open Trade Trailing Lines
    if habit_d_levels:
        entry_px = habit_d_levels.get("entry_px")
        step1_px = habit_d_levels.get("step1_px")
        sl_px = habit_d_levels.get("sl_px")
        sl_lbl = habit_d_levels.get("sl_label", "Habit D SL")
        if entry_px:
            fig.add_hline(
                y=float(entry_px),
                line_dash="dot",
                line_color="#38BDF8",
                annotation_text=f"Entry: {float(entry_px):,.2f}",
                annotation_position="top left",
                row=1,
                col=1,
            )
        if step1_px:
            s1_pct = float(habit_d_levels.get("step1_pct", HABIT_D_STEP1_PCT))
            fig.add_hline(
                y=float(step1_px),
                line_dash="dash",
                line_color="#22C55E",
                annotation_text=f"Habit D +{s1_pct:.0f}% (Book 50%): {float(step1_px):,.2f}",
                annotation_position="top right",
                row=1,
                col=1,
            )
        if sl_px:
            fig.add_hline(
                y=float(sl_px),
                line_dash="dash",
                line_color="#EF4444",
                annotation_text=f"{sl_lbl}: {float(sl_px):,.2f}",
                annotation_position="bottom right",
                row=1,
                col=1,
            )

    # RSI Panel
    if "RSI_14" in plot_df.columns:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=plot_df["RSI_14"],
                mode="lines",
                name="14W RSI",
                line={"color": "#38BDF8", "width": 1.8},
            ),
            row=2,
            col=1,
        )
        for level, clr in [(70, "#F87171"), (45, "#94A3B8"), (30, "#34D399")]:
            fig.add_hline(y=level, line_dash="dot", line_color=clr, opacity=0.6, row=2, col=1)

    # Volume / Turnover Panel
    vol_series = plot_df["Turnover"] if ("Turnover" in plot_df.columns and (plot_df["Turnover"] > 0).sum() > 5) else plot_df["Volume"]
    if (vol_series > 0).sum() > 0:
        bar_colors = ["#34D399" if g else "#F87171" for g in plot_df["Is_Green"]]
        fig.add_trace(
            go.Bar(
                x=dates,
                y=vol_series,
                marker_color=bar_colors,
                opacity=0.65,
                name="Volume / Turnover",
            ),
            row=3,
            col=1,
        )
        if "Vol_SMA_20" in plot_df.columns and plot_df["Vol_SMA_20"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=plot_df["Vol_SMA_20"],
                    mode="lines",
                    name="20W Avg Vol",
                    line={"color": "#FBBF24", "width": 1.5},
                ),
                row=3,
                col=1,
            )

    fig.update_layout(
        height=760,
        template="plotly_dark",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        dragmode="pan",
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


@st.dialog("Confirm Habit D Trade Entry")
def _track_trade_dialog(preset: dict[str, Any]) -> None:
    pb_key = str(preset.get("playbook_key") or "LARGE_NEXT50")
    prof = STRATEGY_PROFILES.get(pb_key, STRATEGY_PROFILES["LARGE_NEXT50"])
    s1_pct = float(preset.get("step1_pct") or prof["step1_pct"])
    tr_pct = float(preset.get("trail_pct") or prof["trail_pct"])
    cat_pct = float(prof.get("catastrophe_sl_pct") or (28.0 if pb_key == "MIDCAP_150" else 25.0))
    idle_v = str(preset.get("idle_vehicle") or prof["idle_vehicle"])
    div_v = int(prof["pool_divisor"])
    st.caption(
        f"**{prof['label']} (`{idle_v}` · Pool ÷ {div_v}):** Tracks `+{s1_pct:.0f}%` partial booking (50%), "
        f"`-{tr_pct:.0f}%` weekly-close trailing SL (Floor: Entry), and `-{cat_pct:.0f}%` emergency Catastrophe GTT."
    )
    budget = load_portfolio_budget(playbook_key=pb_key)
    default_cap = float(preset.get("capital_inr") or round(budget["total_pool_inr"] / max(div_v, 1), 0) or 200000.0)
    _pre_px = float(preset.get("buy_price", 100.0))
    _pre_qty = int(default_cap // _pre_px) if (_pre_px > 0 and default_cap > 0) else 0
    _pre_half = max(1, _pre_qty // 2) if _pre_qty > 0 else 0
    _pre_s1 = round(_pre_px * (1.0 + s1_pct / 100.0), 2)
    _pre_cat_trig = round(_pre_px * (1.0 - cat_pct / 100.0), 2)
    _pre_cat_lim = round(_pre_cat_trig * 0.98, 2)
    if _pre_qty > 0:
        st.info(
            f"**Day-1 Zerodha/Dhan GTTs (~{_pre_qty} sh):** "
            f"(1) Step-1 SELL **{_pre_half} sh** @ **₹{_pre_s1:,.2f}** · "
            f"(2) Catastrophe SELL **{_pre_qty} sh**: Trigger **₹{_pre_cat_trig:,.2f}** / Limit **₹{_pre_cat_lim:,.2f}** (-{cat_pct:.0f}% · 2% buffer). "
            f"Cancel/halve Catastrophe GTT once Step-1 fills."
        )
    with st.form("confirm_habit_d_form"):
        sym = st.text_input("Symbol / Index", value=preset.get("symbol", "")).strip().upper()
        c1, c2 = st.columns(2)
        with c1:
            b_px = st.number_input("Buy Price (₹)", min_value=0.01, value=float(preset.get("buy_price", 100.0)), step=0.5)
            b_dt = st.date_input("Buy Date", value=date.today())
        with c2:
            sl_px = st.number_input("Initial Stop-Loss (Weekly Close < ₹)", min_value=0.01, value=float(preset.get("initial_sl", 94.0)), step=0.5)
            cap = st.number_input("Invested Capital (₹)", min_value=1000.0, value=default_cap, step=10000.0)
        notes = st.text_input("Notes (Optional)", value=f"{preset.get('ema_period', 200)}W EMA {prof['label']} (+{s1_pct:.0f}% / Trail -{tr_pct:.0f}%)")
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            submitted = st.form_submit_button("Save & Track in Habit D", type="primary", width="stretch")
        with b_col2:
            cancelled = st.form_submit_button("Cancel", width="stretch")
        if cancelled:
            st.rerun()
        if submitted and sym:
            try:
                add_trade(
                    symbol=sym,
                    buy_price=b_px,
                    initial_sl=sl_px,
                    buy_date=b_dt.isoformat(),
                    capital_inr=cap,
                    asset_type=preset.get("asset_type", "STOCK"),
                    ema_period=int(preset.get("ema_period", 200)),
                    industry=str(preset.get("industry", "")),
                    notes=notes,
                    playbook_key=pb_key,
                    step1_pct=s1_pct,
                    trail_pct=tr_pct,
                    idle_vehicle=idle_v,
                )
                st.toast(f"Added {sym} (₹{cap:,.0f}) under {prof['label']}!")
                st.rerun()
            except TradesFileCorruptedError as exc:
                st.error(f"Could not save trade because `data/my_trades.json` is damaged: {exc}")


def _render_alerts_table(
    alerts: list[dict[str, Any]],
    key_prefix: str,
    asset_type: str,
    default_clean_desk: bool = False,
    idle_vehicle: str = "NIFTYBEES",
) -> None:
    if not alerts:
        st.info("No setups matched inside the active zone/filters for this scan.")
        return

    df = pd.DataFrame(alerts)
    sniper_series = sniper_mask_df(df) & df["verdict"].isin(["CONFIRMED BUY", "LIVE WATCH"])
    sniper_cnt = int(sniper_series.sum())

    if default_clean_desk:
        clean_desk_on = st.toggle(
            f"Clean Sniper Execution Desk (CONFIRMED BUY & LIVE WATCH — {sniper_cnt} matched)",
            value=True,
            key=f"{key_prefix}_clean_desk",
            help=(
                "Shows ONLY Strict 200W Bull-Stack Sniper CONFIRMED BUY & LIVE WATCH setups with exact Slot Plan, "
                "Initial SL, 50% Target, and Trailing SL. Toggle OFF to inspect all non-Sniper 50W/100W dips and Profit Climax alerts."
            ),
        )
    else:
        clean_desk_on = False

    if clean_desk_on:
        filtered = df[sniper_series].copy()
        if "slot_priority_rank" in filtered.columns:
            filtered["_rank"] = filtered["slot_priority_rank"].fillna(999)
            filtered = filtered.sort_values(["_rank", "conviction_score"], ascending=[True, False]).drop(columns=["_rank"])
        else:
            filtered = filtered.sort_values(["conviction_score", "dist_pct"], ascending=[False, True])
        filtered = filtered.reset_index(drop=True)

        if filtered.empty:
            with st.container(border=True):
                st.markdown(f"#### :material/savings: 0 Confirmed Sniper Setups Today")
                st.caption(
                    f"Keep 100% idle cash parked in **{idle_vehicle}** — never force entries outside your locked rules. "
                    "Turn off the Clean Sniper Execution Desk toggle above only if you want to inspect raw 50W/100W dip setups."
                )
            return

        s1_col = float(filtered["habit_d_step1_pct"].iloc[0]) if "habit_d_step1_pct" in filtered.columns else HABIT_D_STEP1_PCT
        tr_col = float(filtered["habit_d_trail_pct"].iloc[0]) if "habit_d_trail_pct" in filtered.columns else HABIT_D_TRAIL_PCT
        slot_div_hdr = int(filtered["pool_divisor"].iloc[0]) if "pool_divisor" in filtered.columns else POOL_DIVISOR

        def _short_slot_label(rank_i: int, rec: str, verdict_txt: str = "") -> str:
            if "PRIORITY BUY" in rec and "Fresh Sector" in rec:
                return f"#{rank_i} · Fresh Sector"
            if "PRIORITY BUY" in rec and "Same Sector" in rec:
                return f"#{rank_i} · Same Sector"
            if "PARTIAL SLOT" in rec:
                return f"#{rank_i} · Partial Slot"
            if "ALREADY HELD" in rec:
                return "Already Held"
            if "WAITLIST" in rec:
                return "Waitlist (Full)"
            if verdict_txt == "LIVE WATCH" or "Not Confirmed Buy" in rec:
                return "LIVE WATCH (Wait Fri)"
            return f"Sniper #{rank_i}"

        summary_rows = []
        for idx, item in enumerate(filtered.to_dict("records"), start=1):
            _e_px = float(item["close"])
            _s_px = float(item["invalidation_px"])
            _i_s1 = float(item.get("habit_d_step1_pct") or s1_col)
            _i_tr = float(item.get("habit_d_trail_pct") or tr_col)
            _t_px = float(item.get("habit_d_step1_px") or round(_e_px * (1.0 + _i_s1 / 100.0), 2))
            _alloc = float(item.get("recommended_capital_inr") or 0.0)
            _win = str(item.get("rule_backtest_label") or "").replace(" Hit+12%", "").replace(" Hit+13%", "").replace(" Hit+15%", "")
            summary_rows.append(
                {
                    "symbol": item["symbol"],
                    "priority": _short_slot_label(idx, str(item.get("slot_recommendation") or ""), str(item.get("verdict") or "")),
                    "deploy_inr": _alloc,
                    "conviction_score": int(item["conviction_score"]),
                    "win_10y": _win,
                    "entry_px": _e_px,
                    "sl_px": _s_px,
                    "book50_px": _t_px,
                    "trail_rule": f"-{_i_tr:.0f}% Peak",
                }
            )
        summary_df = pd.DataFrame(summary_rows)

        hdr_l, hdr_r = st.columns([4.0, 1.0], vertical_alignment="center")
        with hdr_l:
            st.caption(
                f"Eligible Sniper Summary (Pool ÷ {slot_div_hdr}) — click any row to inspect chart, or execute via the Trade Tickets below."
            )
        with hdr_r:
            drop_cols = ["last_3_episodes", "last_5_episodes", "all_episodes", "simple_history_bullets", "eligible_emas", "score_breakdown", "guard_badges"]
            with st.popover("Export", icon=":material/download:", width="stretch"):
                csv_bytes = filtered.drop(columns=drop_cols, errors="ignore").to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download CSV",
                    data=csv_bytes,
                    file_name=f"{key_prefix}_sniper_desk.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
                xlsx_buf = io.BytesIO()
                filtered.drop(columns=drop_cols, errors="ignore").to_excel(xlsx_buf, index=False)
                st.download_button(
                    "Download Excel",
                    data=xlsx_buf.getvalue(),
                    file_name=f"{key_prefix}_sniper_desk.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    icon=":material/table_view:",
                    width="stretch",
                )

        event = st.dataframe(
            summary_df,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"{key_prefix}_table",
            column_config={
                "symbol": st.column_config.TextColumn("Symbol", pinned=True),
                "priority": st.column_config.TextColumn("Priority"),
                "deploy_inr": st.column_config.NumberColumn("Deploy (₹)", format="₹%,.0f"),
                "conviction_score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d%%"),
                "win_10y": st.column_config.TextColumn("10Y Win"),
                "entry_px": st.column_config.NumberColumn("Entry (₹)", format="₹%.2f"),
                "sl_px": st.column_config.NumberColumn("Initial SL (< ₹)", format="₹%.2f"),
                "book50_px": st.column_config.NumberColumn(f"Book 50% (+{s1_col:.0f}%)", format="₹%.2f"),
                "trail_rule": st.column_config.TextColumn("Trail SL"),
            },
        )
        if event and event.selection and event.selection.rows:
            chosen_row = filtered.iloc[event.selection.rows[0]]
            _set_deep_dive_target(
                chosen_row["symbol"],
                asset_type,
                int(chosen_row["ema_period"]),
                universe_name=str(chosen_row.get("source_universe") or st.session_state.get("scan_universe_select") or ""),
            )
            if asset_type == "STOCK":
                st.session_state["_stk_pending_subtab"] = "EMA · Volume · RSI Chart"
                st.rerun()
            else:
                st.toast(f"Selected {chosen_row['symbol']} ({chosen_row['ema_hit']}) — open Deep-Dive to view chart.")

        for idx, item in enumerate(filtered.to_dict("records"), start=1):
            _entry_px = float(item["close"])
            _ema_px = float(item.get("ema_value") or 0.0)
            _dist_pct = float(item.get("dist_pct") or 0.0)
            _sl_px = float(item["invalidation_px"])
            _sl_pct = ((_sl_px - _entry_px) / _entry_px * 100.0) if _entry_px > 0 else 0.0
            _i_s1 = float(item.get("habit_d_step1_pct") or s1_col)
            _i_tr = float(item.get("habit_d_trail_pct") or tr_col)
            _i_s1_px = float(item.get("habit_d_step1_px") or round(_entry_px * (1.0 + _i_s1 / 100.0), 2))
            _alloc_inr = float(item.get("recommended_capital_inr") or 0.0)
            _slot_rec = str(item.get("slot_recommendation") or "")
            _win_lbl = str(item.get("rule_backtest_label") or "")
            _sector = str(item.get("industry") or "")
            _verdict_txt = str(item.get("verdict") or "CONFIRMED BUY")
            _cat_pct = float(item.get("catastrophe_sl_pct") or (28.0 if item.get("playbook_key") == "MIDCAP_150" else 25.0))
            _cat_trig = float(item.get("cat_trigger_px") or round(_entry_px * (1.0 - _cat_pct / 100.0), 2))
            _cat_lim = float(item.get("cat_limit_px") or round(_cat_trig * 0.98, 2))
            _qty_est = int(_alloc_inr // _entry_px) if (_alloc_inr > 0 and _entry_px > 0) else 0
            _e_info = _cached_earnings_info(item["symbol"]) if asset_type == "STOCK" else {"earnings_within_7d": False}

            if "PRIORITY BUY" in _slot_rec and "Fresh Sector" in _slot_rec:
                _slot_badge = f":green-badge[PRIORITY #{idx} · Fresh Sector]"
            elif "PRIORITY BUY" in _slot_rec and "Same Sector" in _slot_rec:
                _slot_badge = f":orange-badge[PRIORITY #{idx} · Same Sector]"
            elif "PARTIAL SLOT" in _slot_rec:
                _slot_badge = f":blue-badge[PARTIAL SLOT #{idx}]"
            elif "ALREADY HELD" in _slot_rec:
                _slot_badge = ":violet-badge[ALREADY HELD]"
            elif "WAITLIST" in _slot_rec:
                _slot_badge = ":gray-badge[WAITLIST · Pool Full]"
            elif _verdict_txt == "LIVE WATCH" or "Not Confirmed Buy" in _slot_rec:
                _slot_badge = ":orange-badge[LIVE WATCH · Deploy ₹0 (Wait Fri)]"
            else:
                _slot_badge = f":green-badge[SNIPER #{idx}]"

            _verdict_badge = ":blue-badge[200W Sniper]" if _verdict_txt == "LIVE WATCH" else ":green-badge[200W Sniper]"

            with st.container(border=True):
                c_hdr, c_btns = st.columns([3.8, 1.5], vertical_alignment="center")
                with c_hdr:
                    st.markdown(f"### {item['symbol']}")
                    _badges = [_slot_badge, _verdict_badge, f":blue-badge[Score {item['conviction_score']}%]"]
                    if _win_lbl:
                        _badges.append(f":green-badge[{_win_lbl}]")
                    if _sector:
                        _badges.append(f":gray-badge[{_sector}]")
                    if _e_info.get("earnings_within_7d"):
                        _badges.append(f":orange-badge[⚠ EARNINGS IN {_e_info.get('days_away')}D ({_e_info.get('earnings_date')})]")
                    if item.get("warn_wide_sl"):
                        _badges.append(f":orange-badge[⚠ Wide SL ({float(item.get('entry_risk_pct') or 0.0):.1f}%)]")
                    if item.get("warn_gap_week"):
                        _badges.append(":red-badge[⚠ Gap Week]")
                    st.markdown(" ".join(_badges))
                with c_btns:
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Chart", key=f"{key_prefix}_open_{item['symbol']}", icon=":material/candlestick_chart:", width="stretch"):
                            _set_deep_dive_target(
                                item["symbol"],
                                asset_type,
                                int(item["ema_period"]),
                                universe_name=str(item.get("source_universe") or st.session_state.get("scan_universe_select") or ""),
                            )
                            if asset_type == "STOCK":
                                st.session_state["_stk_pending_subtab"] = "EMA · Volume · RSI Chart"
                                st.rerun()
                            else:
                                st.toast(f"Loaded {item['symbol']} — open Deep-Dive tab.")
                    with b2:
                        if st.button("Track Buy", key=f"{key_prefix}_track_{item['symbol']}", type="primary", icon=":material/add_task:", width="stretch"):
                            _track_trade_dialog(
                                {
                                    "symbol": item["symbol"],
                                    "buy_price": _entry_px,
                                    "initial_sl": _sl_px,
                                    "capital_inr": _alloc_inr,
                                    "industry": _sector,
                                    "asset_type": asset_type,
                                    "ema_period": int(item["ema_period"]),
                                    "playbook_key": str(item.get("playbook_key") or "LARGE_NEXT50"),
                                    "step1_pct": _i_s1,
                                    "trail_pct": _i_tr,
                                    "idle_vehicle": str(item.get("idle_vehicle") or idle_vehicle),
                                }
                            )

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.metric(
                        "Entry (Friday Close)",
                        f"₹{_entry_px:,.2f}",
                        f"Deploy ₹{_alloc_inr:,.0f}" if _alloc_inr > 0 else "No new cash slot",
                        delta_color="off",
                        delta_arrow="off",
                        border=True,
                    )
                with m2:
                    st.metric(
                        "Initial SL (Fri Close)",
                        f"< ₹{_sl_px:,.2f}",
                        f"{_sl_pct:+.1f}% stop risk",
                        border=True,
                    )
                with m3:
                    st.metric(
                        f"Book 50% (+{_i_s1:.0f}% GTT)",
                        f"₹{_i_s1_px:,.2f}",
                        f"+{_i_s1:.0f}% first half",
                        border=True,
                    )
                with m4:
                    st.metric(
                        "Trail Balance 50%",
                        f"-{_i_tr:.0f}% Peak",
                        f"Floor ₹{_entry_px:,.2f} (Cost)",
                        delta_color="off",
                        delta_arrow="off",
                        border=True,
                    )

                _cat_qty_lbl = f"{_qty_est} sh" if _qty_est > 0 else "100% qty"
                st.caption(
                    f"200W EMA ₹{_ema_px:,.2f} ({_dist_pct:+.1f}%) · {item['signal_status']} · {_slot_rec} · "
                    f"**Broker Catastrophe GTT (-{_cat_pct:.0f}% · {_cat_qty_lbl}):** Trigger ₹{_cat_trig:,.2f} / Limit ₹{_cat_lim:,.2f} (-2% buffer)"
                )
                _warn_notes: list[str] = []
                if _e_info.get("earnings_within_7d"):
                    _warn_notes.append(
                        f"**⚠ Earnings in {_e_info.get('days_away')}d ({_e_info.get('earnings_date')}):** Prioritize clean Fresh Sector first, or deploy 50% now & 50% next Friday."
                    )
                if item.get("warn_wide_sl"):
                    _warn_notes.append(
                        f"**⚠ Wide SL ({float(item.get('entry_risk_pct') or 0.0):.1f}%):** Strong bounce off EMA (Catastrophe GTT caps tail; use 75% size if rupee risk feels high)."
                    )
                if item.get("warn_gap_week"):
                    _warn_notes.append(
                        "**⚠ Gap Week:** Check NSE news for 60s — take broad selloffs normally, skip company-specific governance/fraud shocks."
                    )
                if _warn_notes:
                    st.warning(" | ".join(_warn_notes))

                with st.expander("Why it qualifies & past 200W bounces", icon=":material/insights:"):
                    _guards = item.get("guard_badges") or []
                    if _guards:
                        st.markdown(" ".join(_guard_badge_label(g) for g in _guards))
                    if item.get("simple_touch_line"):
                        st.markdown(f"- {item['simple_touch_line']}")
                    if item.get("simple_history_headline"):
                        st.markdown(f"- **{item['simple_history_headline']}**")
                    for b in (item.get("simple_history_bullets") or [])[:3]:
                        st.markdown(f"- {b}")
        return

    sniper_on = st.toggle(
        f"Sniper Mode (Strict Bullish Stack 50W>100W>200W + Rising 200W + Green/Close ≥50% + Not Trap) — {sniper_cnt} matched",
        value=False,
        key=f"{key_prefix}_sniper_mode",
        help=(
            "1-click filter for Strict Bullish Stack (50W > 100W > 200W) + Rising 200W EMA + "
            "Green weekly candle or close >= 50% of range + Not a VALUE TRAP."
        ),
    )

    # Filters row
    with st.container(horizontal=True):
        verdicts = sorted(df["verdict"].unique().tolist())
        sel_verdicts = st.pills(
            "Filter Verdicts",
            options=verdicts,
            default=verdicts,
            selection_mode="multi",
            key=f"{key_prefix}_verdicts",
        )
        ema_opts = sorted(df["ema_hit"].unique().tolist())
        sel_emas = st.pills(
            "EMA",
            options=ema_opts,
            default=ema_opts,
            selection_mode="multi",
            key=f"{key_prefix}_emas",
        )
        tier_opts = sorted(df["pattern_tier"].unique().tolist()) if "pattern_tier" in df.columns else []
        sel_tiers = (
            st.pills(
                "Pattern Tier",
                options=tier_opts,
                default=tier_opts,
                selection_mode="multi",
                key=f"{key_prefix}_tiers",
            )
            if tier_opts
            else []
        )
        sort_choice = st.selectbox(
            "Sort Order",
            options=["Conviction Score (High → Low)", "Conviction Score (Low → High)", "Closest to EMA (% Dist)"],
            key=f"{key_prefix}_sort",
        )

    filtered = df[df["verdict"].isin(sel_verdicts or verdicts) & df["ema_hit"].isin(sel_emas or ema_opts)].copy()
    if "pattern_tier" in filtered.columns and (sel_tiers or tier_opts):
        filtered = filtered[filtered["pattern_tier"].isin(sel_tiers or tier_opts)].copy()
    if sniper_on:
        filtered = filtered[sniper_mask_df(filtered)].copy()
        st.caption(
            "**Sniper Mode Active:** Showing only Strict Bullish Stack (`50W > 100W > 200W`) + rising `200W EMA` + "
            "Green weekly candle or Close in upper half (`≥ 50%`) + Not `VALUE TRAP`."
        )
    if sort_choice == "Conviction Score (High → Low)":
        filtered = filtered.sort_values(["conviction_score", "dist_pct"], ascending=[False, True])
    elif sort_choice == "Conviction Score (Low → High)":
        filtered = filtered.sort_values(["conviction_score", "dist_pct"], ascending=[True, True])
    else:
        filtered["abs_dist"] = filtered["dist_pct"].abs()
        filtered = filtered.sort_values(["abs_dist", "conviction_score"], ascending=[True, False]).drop(columns=["abs_dist"])

    filtered = filtered.reset_index(drop=True)
    if filtered.empty:
        if sniper_on:
            st.info(
                "No setups in this scan currently meet all **Sniper Mode** rules "
                "(Rising 200W EMA + Green/Strong Close ≥50% + Not Value Trap). "
                "Turn **Sniper Mode** off above to view all standard, 50W, and 100W setups."
            )
        else:
            st.info("No setups matched the selected verdict/EMA/tier filters.")
        return

    display_cols = [
        "symbol",
        "conviction_score",
        "rule_backtest_label",
        "verdict",
        "slot_recommendation",
        "execution_action",
        "pattern_tier",
        "ema_hit",
        "close",
        "ema_value",
        "dist_pct",
        "delivery_pct",
        "rs_label",
        "last_3_win_rate",
        "typical_rebound_range",
        "invalidation_px",
        "signal_status",
    ]
    view_df = filtered[[c for c in display_cols if c in filtered.columns]].copy()

    slot_div_hdr = int(filtered["pool_divisor"].iloc[0]) if ("pool_divisor" in filtered.columns and not filtered.empty) else POOL_DIVISOR
    st.caption("Click any row (or use **Open Chart** on a card below) to view the TradingView-style chart and past bounce arrows in **Deep-Dive**.")
    event = st.dataframe(
        view_df,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"{key_prefix}_table",
        column_config={
            "symbol": st.column_config.TextColumn("Symbol / Index", pinned=True),
            "conviction_score": st.column_config.ProgressColumn("Setup Score", min_value=0, max_value=100, format="%d%%"),
            "rule_backtest_label": st.column_config.TextColumn("10Y Rule Win %"),
            "verdict": st.column_config.TextColumn("Action Verdict"),
            "slot_recommendation": st.column_config.TextColumn(f"Slot Plan (Pool ÷ {slot_div_hdr})"),
            "execution_action": st.column_config.TextColumn("Trade Plan (Entry | SL | Target)"),
            "pattern_tier": st.column_config.TextColumn("Pattern Tier"),
            "ema_hit": st.column_config.TextColumn("EMA Line"),
            "close": st.column_config.NumberColumn("Price", format="%.2f"),
            "ema_value": st.column_config.NumberColumn("EMA Value", format="%.2f"),
            "dist_pct": st.column_config.NumberColumn("vs EMA %", format="%+.2f%%"),
            "delivery_pct": st.column_config.NumberColumn("Delivery %", format="%.1f%%"),
            "rs_label": st.column_config.TextColumn("vs NIFTY"),
            "last_3_win_rate": st.column_config.NumberColumn("Past Rebound %", format="%.0f%%"),
            "typical_rebound_range": st.column_config.TextColumn("Typical Bounce"),
            "invalidation_px": st.column_config.NumberColumn("Stop-Loss", format="%.2f"),
            "signal_status": st.column_config.TextColumn("Candle Status"),
        },
    )

    if event and event.selection and event.selection.rows:
        chosen_row = filtered.iloc[event.selection.rows[0]]
        _set_deep_dive_target(
            chosen_row["symbol"],
            asset_type,
            int(chosen_row["ema_period"]),
            universe_name=str(chosen_row.get("source_universe") or st.session_state.get("scan_universe_select") or ""),
        )
        if asset_type == "STOCK":
            st.session_state["_stk_pending_subtab"] = "EMA · Volume · RSI Chart"
            st.rerun()
        else:
            st.toast(f"Selected {chosen_row['symbol']} ({chosen_row['ema_hit']}) — open the Deep-Dive tab to see the chart.")

    # Export
    drop_cols = ["last_3_episodes", "last_5_episodes", "all_episodes", "simple_history_bullets", "eligible_emas", "score_breakdown", "guard_badges"]
    with st.container(horizontal=True):
        csv_bytes = filtered.drop(columns=drop_cols, errors="ignore").to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Alerts CSV",
            data=csv_bytes,
            file_name=f"{key_prefix}_alerts.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        xlsx_buf = io.BytesIO()
        filtered.drop(columns=drop_cols, errors="ignore").to_excel(xlsx_buf, index=False)
        st.download_button(
            "Download Excel",
            data=xlsx_buf.getvalue(),
            file_name=f"{key_prefix}_alerts.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/table_view:",
        )

    st.subheader("Clean Trade Execution Cards (Highest Probability First)")
    with st.expander("How Verdicts & Probability % Work (Layer-1 Primary + Execution Guards)"):
        st.markdown(
            """
* **Action Verdicts (Simple Layer-1 Rules):**
  * **`CONFIRMED BUY`:**
    * On **NIFTY 50 / Large-Caps:** `50W > 100W > 200W` Bullish Stack + Rising `100W/200W` EMA + Not `VALUE TRAP` *(~75% recent / ~66% 10Y)* — OR **Strict Bullish-Stack 200W Sniper (`50W > 100W > 200W + Rising 200W + Green/Strong Close ≥50% + Not Trap`)**.
    * On **NIFTY NEXT 50 / Midcaps:** **Strict Bullish-Stack 200W Sniper (`50W > 100W > 200W + Rising 200W + Green/Strong Close ≥50% + Not Trap`)**.
  * **`BUY ON DIP (Staggered)`:** Rising `50W` pullbacks, Next 50 `100W` / partial-stack `200W` dips, or `VALUE TRAP` caution — scale in `40–50%` or wait for green candle.
  * **`HOLD / TRAIL`:** Trend-holding `50W` touch or mixed/flat stack without a strong dip-buy edge.
  * **`PARTIAL` / `FULL PROFIT BOOK`:** Driven by the **50W Climax Radar** (`+25%` to `+42%+` stretch + RSI/wick climax) or overhead resistance.
* **Three Clear Numbers on Every Row:**
  * **`10Y Rule Win %`:** Knowable-live First-Touch Hit-`+12%`/`+13%` rate w/ Catastrophe GTT (`64.5%` Clean / `65.1%` Surv on NIFTY 50+Next 50; `61.3%` Clean / `61.9%` Surv on Midcap 150). *(Earlier episode-only backtest: `65.7%` Large-Cap, `68.8%` Midcap 150.)*
  * **`Setup Score` (0–100%):** Today's overall setup quality (`35` Layer-1 Trend + `25` Candle/R:R + `25` Guards [RSI, Vol/Delivery, vs NIFTY] + `15` Past Rebounds).
  * **`Past Rebound %`:** This single stock's own win rate across its last 3–5 EMA touches.
* **Two Auto-Locked Strategy Playbooks (Switched Automatically by Universe Dropdown — First-Touch-of-Cycle Sniper Only):**
  * **Playbook A — `NIFTY 50 / NIFTY NEXT 50 / Combined` (`NIFTYBEES`, `Pool ÷ 4` = `25%`):** Proximity `±2.0%`, Swing `≥10.0%`, book `50%` at `+12%` and trail `50%` at `-15%` from peak. **Live expectation:** `16.3%` Clean / `17.5%` Surv 10Y post-tax XIRR w/ `-25%` Catastrophe GTT & `0.24%` ETF cost (comparable to HDFC Flexi Cap `16.36%`).
  * **Playbook B — `NIFTY MIDCAP 150` (`MID150BEES`, `Pool ÷ 5` = `20%`):** Proximity `±3.0%`, Swing `≥18.0%`, book `50%` at `+13%` and trail `50%` at `-20%` from peak. **Live expectation:** `21.7%` Surv / `22.8%` Clean 10Y post-tax XIRR w/ `-28%` Catastrophe GTT & `0.24%` ETF cost (higher XIRR in backtest; not higher on every measure — 10Y survivorship lump-sum CAGR ~`18.9%` vs Edelweiss Mid Cap `19.02%`).
* **Initial Stop-Loss (Identical Across Both Systems):** Automatically set per stock as `min(EMA × 0.965, max(EMA - 1×ATR_14, Touch_Low × 0.99))` and checked **strictly on completed Friday Weekly Closes**—never intra-week wicks.
"""
        )

    for item in filtered.head(10).to_dict("records"):
        with st.container(border=True):
            col_hdr, col_btn = st.columns([4.5, 1.0], vertical_alignment="center")
            with col_hdr:
                with st.container(horizontal=True):
                    st.markdown(f"### {item['symbol']} · {item['ema_hit']} EMA")
                    st.markdown(_verdict_badge_label(item["verdict"]))
                    if item.get("pattern_tier"):
                        st.markdown(_pattern_badge_label(item["pattern_tier"]))
                    if item.get("is_sniper"):
                        st.markdown(":violet-badge[200W Bull-Stack Sniper]")
                    bt_lbl = item.get("rule_backtest_label")
                    bt_part = f" · 10Y Rule Win: **{bt_lbl}**" if bt_lbl else ""
                    st.markdown(f"**Score: {item['conviction_score']}%**{bt_part} · `{item['signal_status']}`")
            with col_btn:
                if st.button("Open Chart", key=f"{key_prefix}_open_{item['symbol']}", icon=":material/candlestick_chart:", width="stretch"):
                    _set_deep_dive_target(
                        item["symbol"],
                        asset_type,
                        int(item["ema_period"]),
                        universe_name=str(item.get("source_universe") or st.session_state.get("scan_universe_select") or ""),
                    )
                    if asset_type == "STOCK":
                        st.session_state["_stk_pending_subtab"] = "EMA · Volume · RSI Chart"
                        st.rerun()
                    else:
                        st.toast(f"Loaded {item['symbol']} ({item['ema_hit']}) — open Deep-Dive chart.")
                if ("BUY" in item["verdict"] or item["verdict"] == "LIVE WATCH") and st.button(
                    "Track Buy",
                    key=f"{key_prefix}_track_{item['symbol']}",
                    icon=":material/add_task:",
                    width="stretch",
                ):
                    _track_trade_dialog(
                        {
                            "symbol": item["symbol"],
                            "buy_price": float(item["close"]),
                            "initial_sl": float(item["invalidation_px"]),
                            "capital_inr": float(item.get("recommended_capital_inr") or 0.0),
                            "industry": str(item.get("industry") or ""),
                            "asset_type": asset_type,
                            "ema_period": int(item["ema_period"]),
                            "playbook_key": str(item.get("playbook_key") or "LARGE_NEXT50"),
                            "step1_pct": float(item.get("habit_d_step1_pct") or HABIT_D_STEP1_PCT),
                            "trail_pct": float(item.get("habit_d_trail_pct") or HABIT_D_TRAIL_PCT),
                            "idle_vehicle": str(item.get("idle_vehicle") or "NIFTYBEES"),
                        }
                    )

            _render_should_buy_box(item)

            c_now, c_past = st.columns(2)
            with c_now:
                st.markdown("**Chart Setup**")
                st.markdown(f"- {item.get('simple_touch_line', '')}")
                st.markdown(f"- **{item.get('expected_outcome_line', '')}**")
            with c_past:
                st.markdown(f"**Past Track Record ({item['ema_hit']} EMA)**")
                st.markdown(f"**{item.get('simple_history_headline', '')}**")
                bullets = item.get("simple_history_bullets") or []
                for b in bullets[:3]:
                    st.markdown(f"- {b}")

            with st.expander(f"Score Breakdown ({item['conviction_score']}%) & Full Numbers"):
                breakdown = item.get("score_breakdown") or []
                if breakdown:
                    st.dataframe(pd.DataFrame(breakdown), hide_index=True)
                rsi_s = f"{item['rsi_14']:.1f}" if item.get("rsi_14") is not None else "N/A"
                rvol_s = f"{item['rvol']:.2f}x" if item.get("rvol") is not None else "No-Vol Index Mode"
                deliv_s = f"{item['delivery_pct']:.1f}%" if item.get("delivery_pct") is not None else "N/A"
                rs_s = (
                    f"{item.get('rs_label', 'N/A')} ({item['rs_26w_vs_nifty']:+.1f}% 6M)"
                    if item.get("rs_26w_vs_nifty") is not None
                    else item.get("rs_label", "N/A")
                )
                rr_s = f"{item['rr_ratio']:.2f}:1" if item.get("rr_ratio") is not None else "Trailing"
                st.markdown(
                    f"14W RSI: **{rsi_s}** | Volume vs 20W Avg: **{rvol_s}** | NSE Delivery: **{deliv_s}** | "
                    f"vs NIFTY: **{rs_s}** | Target: **{item['target_px']:,.2f}** | R:R: **{rr_s}**"
                )
                if item.get("sector_tailwind"):
                    st.markdown(f"Sector Context: **{item['sector_tailwind']}**")
                if item.get("confluence"):
                    st.markdown(f"EMA Cluster: **{item['confluence']}**")
                st.caption(item.get("profit_guidance", ""))


# ---------------------------------------------------------------------------
# Sidebar Controls (Auto-Switched & Locked by Active Universe Playbook)
# ---------------------------------------------------------------------------

active_universe = st.session_state.get("scan_universe_select", PRIORITY_UNIVERSES[0])
active_profile = get_strategy_profile(active_universe)
_pb_key = str(active_profile["key"])
if st.session_state.get("_last_profile_key") != _pb_key or st.session_state.get("playbook_lock_on", True):
    st.session_state["zone_pct_slider"] = float(active_profile["zone_pct"])
    st.session_state["min_swing_slider"] = float(active_profile["min_swing_pct"])
    st.session_state["_last_profile_key"] = _pb_key

with st.sidebar:
    st.title("Triple EMA Controls")
    st.caption("Strictly **50W · 100W · 200W EMAs** (SMA-seeded)")

    playbook_lock = st.toggle(
        "Lock Active Playbook Rules",
        key="playbook_lock_on",
        help="Automatically sets and locks Proximity, Swing, Pool Divisor, and Exits whenever you switch between NIFTY 50/Next 50 and NIFTY MIDCAP 150.",
    )
    st.info(
        f"**{active_profile['label']}**\n\n"
        f"`±{active_profile['zone_pct']:.1f}%` · Swing `≥{active_profile['min_swing_pct']:.0f}%` · "
        f"`Pool ÷ {active_profile['pool_divisor']}` · `+{active_profile['step1_pct']:.0f}% / -{active_profile['trail_pct']:.0f}%`"
    )

    zone_pct = st.slider(
        "EMA Proximity Band (±%)",
        1.0,
        4.0,
        float(active_profile["zone_pct"]),
        0.25,
        key="zone_pct_slider",
        disabled=bool(playbook_lock),
    )
    min_swing_pct = st.slider(
        "Episode Separation Swing (≥%)",
        6.0,
        18.0,
        float(active_profile["min_swing_pct"]),
        1.0,
        key="min_swing_slider",
        disabled=bool(playbook_lock),
    )
    scan_mode = st.segmented_control(
        "Candle Confirmation Mode",
        options=["HYBRID", "CLOSED_ONLY"],
        default="HYBRID",
        help="HYBRID flags intra-week entries as LIVE WATCH and completed weeks as CONFIRMED.",
    )
    include_atr_near = st.toggle(
        "Include High-Beta ATR Near-Miss",
        value=False,
        help="Also surface high-ATR stocks within 0.55× Weekly ATR of an EMA (labeled ATR_NEAR_ZONE).",
    )
    enable_profit_radar = st.toggle(
        "Violent Extension Profit-Booking Radar",
        value=True,
        help="Flags overextended winners (+25%+ above 50W EMA with RSI >= 72 or climax volume) for partial/full booking.",
    )
    force_refresh = st.toggle("Force Refresh Market Data", value=False)

    st.divider()
    _pb_div = int(active_profile["pool_divisor"])
    _pb_idle = str(active_profile["idle_vehicle"])
    _saved_budget = load_portfolio_budget(playbook_key=_pb_key)
    _pool_in = st.number_input(
        f"{_pb_idle} Sniper Pool (₹)",
        min_value=100000.0,
        max_value=50000000.0,
        value=float(_saved_budget["total_pool_inr"]),
        step=100000.0,
        help=f"Separate {active_profile['label']} capital parked in {_pb_idle} (Pool ÷ {_pb_div} per Sniper trade). Saved per playbook.",
        key=f"sidebar_sniper_pool_{_pb_key}",
    )
    if abs(float(_pool_in) - float(_saved_budget["total_pool_inr"])) >= 1.0:
        try:
            save_portfolio_budget(float(_pool_in), pool_divisor=_pb_div, playbook_key=_pb_key)
        except PortfolioConfigCorruptedError as exc:
            st.error(f"Pool budget file error: {exc} Use 'Pull from GitHub' in Tab 5 or repair `data/portfolio_config.json`.")
    _trade_sz = round(float(_pool_in) / _pb_div, -3) if _pool_in >= 5000 else round(float(_pool_in) / _pb_div, 0)
    st.caption(
        f"Per-Trade (`Pool ÷ {_pb_div}`): **₹{_trade_sz:,.0f}** · "
        f"`+{active_profile['step1_pct']:.0f}%` / Trail `-{active_profile['trail_pct']:.0f}%` · Idle: `{_pb_idle}`"
    )

    st.divider()
    regime = _cached_nifty_regime()
    reg_label = regime.get("regime", "NEUTRAL")
    reg_color = "green" if reg_label == "BULLISH" else ("red" if reg_label == "BEARISH" else "orange")
    st.markdown(f"**NIFTY 50 Macro Regime:** :{reg_color}-badge[{reg_label}]")
    if regime.get("close"):
        st.caption(
            f"Close: {regime['close']:,.2f} | 50W EMA Dist: {regime.get('dist_50_pct', 0):+.2f}% | 14W RSI: {regime.get('rsi_14', 'NA')}"
        )


# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------

st.title("Triple Weekly EMA Scanner & NSE Index Radar")

tab_scan, tab_etf, tab_bt, tab_cfg = st.tabs(
    [
        ":material/trending_up: Stock Scanner (N50/NN50 & Mid150)",
        ":material/layers: ETF Rotation (All-32 · Pool ÷ 4)",
        ":material/analytics: Backtest & Accuracy Lab",
        ":material/settings: Sync, Cache & Alerts",
    ]
)


# ===========================================================================
# TAB 1: STOCK SCANNER (DHAN PERSONAL — MIRRORS ETF ROTATION 4 SUB-TABS)
# ===========================================================================
with tab_scan:
    _hol_notice = get_current_week_holiday_notice()
    if _hol_notice:
        st.warning(f"📅 **{_hol_notice}**")

    _locked_universes = [
        "NIFTY 50 + NIFTY NEXT 50 (Combined)",
        "NIFTY MIDCAP 150",
    ]
    if st.session_state.get("scan_universe_select") not in _locked_universes:
        st.session_state["scan_universe_select"] = _locked_universes[0]

    col_u, col_btn = st.columns([3.2, 1.0], vertical_alignment="bottom")
    with col_u:
        selected_universe = st.selectbox(
            "Select Locked Stock Playbook Universe (Dhan Personal)",
            options=_locked_universes,
            key="scan_universe_select",
        )
        _active_prof = get_strategy_profile(selected_universe)
        _active_pk = str(_active_prof["key"])
        if _active_pk != _pb_key:
            st.rerun()
    with col_btn:
        run_stock_btn = st.button("Scan Universe", type="primary", icon=":material/play_arrow:", width="stretch")

    # Strict Locked Rules Card (auto-updates for N50/NN50 vs MIDCAP 150 — mirrors ETF Rotation!)
    _stk_div = int(_active_prof["pool_divisor"])
    _stk_idle = str(_active_prof["idle_vehicle"])
    _stk_z = float(_active_prof["zone_pct"])
    _stk_sw = float(_active_prof["min_swing_pct"])
    _stk_s1 = float(_active_prof["step1_pct"])
    _stk_tr = float(_active_prof["trail_pct"])
    _stk_cat = float(_active_prof["catastrophe_sl_pct"])
    with st.container(border=True):
        st.markdown(
            f"**Strict Locked Rules — {_active_prof['label']} (Dhan Personal · `₹0` Brok · `0.1%` STT Both Sides · DP `₹14.75`)**"
        )
        c_sr1, c_sr2, c_sr3 = st.columns(3)
        with c_sr1:
            st.markdown(
                "**1. Entry (Friday Close)**\n"
                "- `BULLISH_STACK`: `50W > 100W > 200W`\n"
                f"- Touch `200W` EMA (`±{_stk_z:.1f}%` · Swing `≥{_stk_sw:.0f}%`)\n"
                "- Rising `200W` slope · Green / upper-half close · Not `VALUE TRAP`\n"
                f"- *Idle cash parked in **`{_stk_idle}`** (`0.001%` STT sell-only)*"
            )
        with c_sr2:
            st.markdown(
                f"**2. Sizing (`Pool ÷ {_stk_div}` Formula)**\n"
                f"- `Next Lot = (Idle {_stk_idle} + Open Stocks) ÷ {_stk_div}`\n"
                "- Never double-buy an already open stock\n"
                "- Prefer a **Fresh Sector** over held sectors\n"
                "- *Separate tax ledger from Zerodha HUF ETF Rotation*"
            )
        with c_sr3:
            st.markdown(
                "**3. Exit (Habit D · Friday Close)**\n"
                f"- **Phase 1:** Initial SL on **Friday Close** + Crash GTT `-{_stk_cat:.0f}%`\n"
                f"- **Step-1 (`+{_stk_s1:.0f}%`):** Book **50%**, rotate cash into `{_stk_idle}`, cancel old GTT\n"
                f"- **Phase 2:** Trail remaining 50% at `-{_stk_tr:.0f}%` peak (floor Cost)\n"
                "- Hold winners `>365d` for `20% STCG → 12.5% LTCG`"
            )

    # Always-visible Portfolio KPI Strip (mirrors ETF Rotation, with LIVE open stock MTM!)
    _stk_all_trades = _safe_load_trades_ui()
    _stk_open_raw = [
        t for t in _stk_all_trades
        if t.get("status") != "CLOSED" and str(t.get("playbook_key") or "LARGE_NEXT50").upper() == _active_pk
    ]
    _stk_open_cnt = len(_stk_open_raw)
    _stk_eval_open = []
    for _tr_k in _stk_open_raw:
        _ok_k, _ = validate_trade_record(_tr_k)
        if _ok_k:
            _stk_eval_open.append(evaluate_habit_d_trade(_tr_k, _cached_trade_weekly_df(_tr_k["symbol"], _tr_k.get("asset_type", "STOCK"))))
    _stk_pf = load_stock_portfolio(_active_pk)
    _stk_budget_fb = float(load_portfolio_budget(playbook_key=_active_pk).get("total_pool_inr") or 1000000.0)
    _stk_metrics = compute_stock_portfolio_metrics(
        _stk_pf,
        playbook_key=_active_pk,
        all_trades=_stk_all_trades,
        evaluated_open_trades=_stk_eval_open,
        fallback_pool_inr=_stk_budget_fb,
    )
    if _stk_metrics["tax_debt_inr"] > 0:
        st.warning(
            f"**FY Tax Reserve Alert ({_active_prof['label']}):** Est. unpaid tax = **₹{_stk_metrics['tax_debt_inr']:,.0f}** "
            f"— keep reserved in `{_stk_idle}` before buying the next stock lot!"
        )
    with st.container(border=True):
        with st.container(horizontal=True):
            st.metric("Total Pool (MTM)", f"₹{_stk_metrics['total_pool_inr']:,.0f}", f"Invested ₹{_stk_metrics['net_invested_inr']:,.0f} ({_stk_metrics['abs_ret_pct']:+.2f}%)", border=True)
            st.metric(f"Next New Lot (Pool ÷ {_stk_div})", f"₹{_stk_metrics['next_lot_inr']:,.0f}", f"{_stk_metrics['full_slots_free']} full slot(s) free", border=True)
            st.metric(f"Idle {_stk_idle}", f"₹{_stk_metrics['idle_cash_inr']:,.0f}", f"{_stk_metrics['open_count']} open · Cost ₹{_stk_metrics['open_cost_inr']:,.0f}", border=True)
            st.metric("Portfolio XIRR (Post / Pre)", f"{_stk_metrics['xirr_post_pct']:.2f}%" if _stk_metrics["has_cashflows"] else "Log Deposit", f"Pre {_stk_metrics['xirr_pre_pct']:.2f}%" if _stk_metrics["has_cashflows"] else "In Portfolio tab", border=True)
            st.metric("STT + Charges", f"₹{_stk_metrics['total_charges_inr']:,.0f}", f"STT ₹{_stk_metrics['total_stt_inr']:,.0f} · Brok ₹{_stk_metrics['total_brokerage_inr']:,.0f}", border=True)
            st.metric("Est. Tax Due / Paid", f"₹{_stk_metrics['tax_due_total_inr']:,.0f}", f"Paid ₹{_stk_metrics['tax_paid_total_inr']:,.0f} · Unr ₹{_stk_metrics['est_unr_tax_inr']:,.0f}", border=True)

    # Stateful 4 Sub-Tabs (supports ONE-CLICK jump to Chart!)
    _stk_nav_opts = [
        "Live Signals & Buy Guidance",
        "EMA · Volume · RSI Chart",
        "My Open Stock Trades (Habit D)",
        "Portfolio, XIRR, Tax & Brokerage",
    ]
    _stk_pending_sub = st.session_state.pop("_stk_pending_subtab", None)
    if _stk_pending_sub in _stk_nav_opts:
        st.session_state["stk_scan_subtab"] = _stk_pending_sub
    if st.session_state.get("stk_scan_subtab") not in _stk_nav_opts:
        st.session_state["stk_scan_subtab"] = _stk_nav_opts[0]
    _stk_open_lbl = f"My Open Stock Trades ({_stk_open_cnt})"
    _stk_subtab = st.segmented_control(
        "Stock Scanner View",
        options=_stk_nav_opts,
        format_func=lambda x: _stk_open_lbl if x == "My Open Stock Trades (Habit D)" else x,
        key="stk_scan_subtab",
        label_visibility="collapsed",
        width="stretch",
    ) or _stk_nav_opts[0]

    # SUB-TAB 1: LIVE SIGNALS & BUY GUIDANCE
    if _stk_subtab == "Live Signals & Buy Guidance":
        # (Universe selector & Scan button live in the top Stock Scanner bar above sub-tabs)

        is_all_nse = selected_universe == "ALL NSE + NEW IPOs (EQUITY_L)"
        min_turn = DEFAULT_MIN_WEEKLY_TURNOVER_CR
        min_px = DEFAULT_MIN_PRICE_INR
        apply_liq = True
        if is_all_nse:
            with st.container(horizontal=True):
                apply_liq = st.toggle("Apply Liquidity Filter (Recommended for All-NSE)", value=True)
                min_turn = st.number_input("Min 20W Avg Weekly Turnover (₹ Cr)", min_value=0.0, value=DEFAULT_MIN_WEEKLY_TURNOVER_CR, step=5.0)
                min_px = st.number_input("Min Price (₹)", min_value=0.0, value=DEFAULT_MIN_PRICE_INR, step=10.0)

        if run_stock_btn:
            prog = st.progress(0, text=f"Loading {selected_universe} constituents & weekly history...")

            def _on_prog(done: int, total: int, sym: str) -> None:
                prog.progress(min(done / max(total, 1), 1.0), text=f"Fetching/updating {sym} ({done}/{total})...")

            res = scan_stock_universe(
                universe_name=selected_universe,
                zone_pct=zone_pct,
                min_swing_away_pct=min_swing_pct,
                scan_mode=scan_mode or "HYBRID",
                include_atr_near_miss=include_atr_near,
                enable_profit_radar=enable_profit_radar,
                force_refresh=force_refresh,
                apply_liquidity_filter_all_nse=apply_liq,
                min_weekly_turnover_cr=min_turn,
                min_price_inr=min_px,
                progress_cb=_on_prog,
            )
            prog.empty()
            st.session_state["scan_result"] = res

        scan_res = st.session_state.get("scan_result")
        if scan_res:
            _scan_prof = get_strategy_profile(scan_res["universe"])
            _scan_pb_key = str(_scan_prof["key"])
            _cur_budget = load_portfolio_budget(playbook_key=_scan_pb_key)
            _all_trades = _safe_load_trades_ui()
            if st.session_state.get("trades_file_corrupted"):
                alerts = scan_res["alerts"]
                slot_summary = {
                    "pool_divisor": int(_scan_prof["pool_divisor"]),
                    "effective_pool_inr": 0.0,
                    "realized_pnl_inr": 0.0,
                    "held_sectors": [],
                    "idle_vehicle": str(_scan_prof["idle_vehicle"]),
                    "full_slots_free": 0,
                    "trade_size_inr": 0.0,
                    "available_cash_inr": 0.0,
                    "deployed_inr": 0.0,
                    "open_count": 0,
                }
                for _a in alerts:
                    _a["slot_recommendation"] = "BLOCKED (Corrupt my_trades.json)"
                    _a["recommended_capital_inr"] = 0.0
                    _a.pop("slot_priority_rank", None)
                st.warning("Position sizing is paused because `data/my_trades.json` is damaged. Restore it in Tab 5 before sizing new buys.")
            else:
                alerts, slot_summary = allocate_sniper_slots(
                    scan_res["alerts"],
                    open_trades=_all_trades,
                    total_pool_inr=float(_cur_budget["total_pool_inr"]),
                    universe_name=scan_res["universe"],
                    divisor=int(_scan_prof["pool_divisor"]),
                    sniper_only=True,
                    compound_realized_pnl=True,
                    playbook_key=_scan_pb_key,
                )
            st.session_state["scan_result"]["alerts"] = alerts
            _sniper_matches = [a for a in alerts if a.get("is_sniper") and a.get("verdict") in {"CONFIRMED BUY", "LIVE WATCH"}]
            _idle_lbl = slot_summary.get("idle_vehicle", "NIFTYBEES")
            held_sec_txt = ", ".join(slot_summary["held_sectors"]) if slot_summary["held_sectors"] else "None"
            pnl_part = f" · Realized P&L ₹{slot_summary['realized_pnl_inr']:+,.0f}" if slot_summary.get("realized_pnl_inr") else ""
            st.caption(
                f"Playbook: **{_scan_prof['label']}** (`Pool ÷ {slot_summary['pool_divisor']}`) · "
                f"Pool **₹{slot_summary['effective_pool_inr']:,.0f}**{pnl_part} · "
                f"Held Sectors: **{held_sec_txt}** · {scan_res['source_note']}"
            )
            _hol_fb, _hol_msg = get_holiday_source_status()
            if _hol_fb:
                st.warning(_hol_msg)
            _stale_cnt = int(scan_res.get("stale_count") or 0)
            if _stale_cnt > 0:
                _stale_preview = ", ".join((scan_res.get("stale_symbols") or [])[:8])
                _more = f" (+{_stale_cnt - 8} more)" if _stale_cnt > 8 else ""
                st.warning(f"Stale data guard: {_stale_cnt} symbol(s) skipped because the final week's closing bar hasn't arrived yet ({_stale_preview}{_more}).")
            with st.container(horizontal=True):
                st.metric("Stocks Scanned", scan_res["total_scanned"], f"{len(alerts)} zone alerts", delta_color="off", delta_arrow="off", border=True)
                st.metric("Sniper Confirmed Buys", len(_sniper_matches), f"+{_scan_prof['step1_pct']:.0f}% / -{_scan_prof['trail_pct']:.0f}% rules", delta_color="off", delta_arrow="off", border=True)
                if st.session_state.get("trades_file_corrupted"):
                    st.metric("Free Cash Slots", "PAUSED", "Corrupt my_trades.json", delta_color="off", delta_arrow="off", border=True)
                    st.metric(f"Idle in {_idle_lbl}", "PAUSED", "Restore in Tab 5", delta_color="off", delta_arrow="off", border=True)
                else:
                    st.metric("Free Cash Slots", slot_summary["full_slots_free"], f"₹{slot_summary['trade_size_inr']:,.0f} / slot", delta_color="off", delta_arrow="off", border=True)
                    st.metric(
                        f"Idle in {_idle_lbl}",
                        f"₹{slot_summary['available_cash_inr']:,.0f}",
                        f"{slot_summary['open_count']} open · ₹{slot_summary['deployed_inr']:,.0f} risk",
                        delta_color="off",
                        delta_arrow="off",
                        border=True,
                    )

            # Open Trade Exits (Initial SL / +12% or +15% Book 50% / Trailing SL) surfaced right here
            _pb_open_trades = [t for t in _all_trades if t.get("status") != "CLOSED" and str(t.get("playbook_key") or "LARGE_NEXT50") == _scan_pb_key]
            if _pb_open_trades:
                _action_alerts = []
                for _tr in _pb_open_trades:
                    _ev_o = evaluate_habit_d_trade(_tr, load_trade_weekly_df(_tr["symbol"], _tr.get("asset_type", "STOCK")))
                    if any(k in _ev_o["action_status"] for k in ("BOOK 50%", "EXIT", "WATCH FRIDAY", "STALE DATA", "INVALID TRADE")):
                        _action_alerts.append(_ev_o)
                if _action_alerts:
                    for _act in _action_alerts:
                        _msg = f"**{_act['symbol']} — {_act['action_status']}:** {_act['next_instruction']}"
                        if _act["status_tone"] == "green":
                            st.success(_msg)
                        elif _act["status_tone"] == "red":
                            st.error(_msg)
                        else:
                            st.warning(_msg)
                else:
                    st.caption(f"Open Trades Watch ({len(_pb_open_trades)} open in {_scan_prof['label']}): All clear — no SL, Step-1 Book, or Trail SL exit triggered today.")

            if alerts:
                with st.popover("Dispatch Alerts", icon=":material/send:"):
                    st.caption("Send filtered scan alerts to your configured channels.")
                    if st.button("Send to Telegram", icon=":material/send:", width="stretch"):
                        s = st.session_state["alert_settings"]
                        filtered_alerts = filter_alerts_for_dispatch(alerts, s)
                        ok, msg = send_telegram_alerts(scan_res["universe"], filtered_alerts, s, scan_res.get("nifty_regime"))
                        st.success(msg) if ok else st.error(msg)
                    if st.button("Send Email Digest", icon=":material/mail:", width="stretch"):
                        s = st.session_state["alert_settings"]
                        filtered_alerts = filter_alerts_for_dispatch(alerts, s)
                        ok, msg = send_email_alerts(scan_res["universe"], filtered_alerts, s, scan_res.get("nifty_regime"))
                        st.success(msg) if ok else st.error(msg)

            _render_alerts_table(
                alerts,
                key_prefix="stock_scan",
                asset_type="STOCK",
                default_clean_desk=True,
                idle_vehicle=_idle_lbl,
            )

            if scan_res.get("young_ipos"):
                with st.expander(f"Recent IPOs Building History (< 50 Weeks Listed): {len(scan_res['young_ipos'])}"):
                    st.dataframe(pd.DataFrame(scan_res["young_ipos"]), hide_index=True)


    # SUB-TAB 2: EMA · VOLUME · RSI CHART (DEEP-DIVE)
    elif _stk_subtab == "EMA · Volume · RSI Chart":
        c_type, c_sym, c_ema, c_lb, c_go = st.columns([1.15, 2.2, 0.9, 0.85, 0.95], vertical_alignment="bottom")
        with c_type:
            dd_type = st.segmented_control(
                "Asset Type",
                options=["STOCK", "INDEX"],
                default=st.session_state.get("selected_deep_dive_type", "STOCK"),
                key="dd_asset_type",
            )
        with c_sym:
            if dd_type == "INDEX":
                cat_df = _cached_index_catalog()
                idx_list = cat_df["index_name"].tolist() if not cat_df.empty else CORE_NSE_INDICES
                default_idx_val = st.session_state.get("selected_deep_dive_id", "NIFTY 50")
                if default_idx_val not in idx_list:
                    default_idx_val = idx_list[0]
                dd_identifier = st.selectbox(
                    "Select NSE Index",
                    options=idx_list,
                    index=idx_list.index(default_idx_val),
                    key="dd_index_select",
                )
            else:
                master_df = _cached_equity_master()
                def_sym = (
                    st.session_state.get("selected_deep_dive_id", "ASHOKLEY")
                    if st.session_state.get("selected_deep_dive_type") == "STOCK"
                    else "ASHOKLEY"
                )
                if not master_df.empty:
                    opts_df = master_df[["symbol", "company_name"]].drop_duplicates("symbol").sort_values("symbol")
                    labels = [f"{r['symbol']} — {r['company_name']}" for _, r in opts_df.iterrows()]
                    sym_list = opts_df["symbol"].tolist()
                    def_idx = sym_list.index(def_sym) if def_sym in sym_list else (sym_list.index("RELIANCE") if "RELIANCE" in sym_list else 0)
                    chosen_label = st.selectbox(
                        "Search NSE Stock (type name or symbol, e.g. Tata Steel, Ashok Leyland)",
                        options=labels,
                        index=def_idx,
                        key="dd_stock_select",
                    )
                    dd_identifier = chosen_label.split(" — ", 1)[0].strip()
                else:
                    dd_identifier = st.text_input(
                        "NSE Stock Symbol (e.g. RELIANCE, TATASTEEL, ASHOKLEY)",
                        value=def_sym,
                        key="dd_stock_input",
                    ).strip().upper().replace(".NS", "")
        with c_ema:
            ema_opts_dd = [50, 100, 200]
            def_ema_dd = st.session_state.get("selected_deep_dive_ema", 50)
            dd_ema_idx = ema_opts_dd.index(def_ema_dd) if def_ema_dd in ema_opts_dd else 0
            dd_ema = st.selectbox("Focus EMA Band", options=ema_opts_dd, index=dd_ema_idx, key="dd_ema_select")
        with c_lb:
            dd_lb_lbl = st.selectbox("History", options=["3Y", "5Y", "10Y", "Max"], index=1, key="dd_chart_lb_sel")
            dd_lb_bars = {"3Y": 156, "5Y": 260, "10Y": 520, "Max": 2000}[dd_lb_lbl]
        with c_go:
            load_dd = st.button("Analyze", type="primary", icon=":material/search:", width="stretch")

        if load_dd or dd_identifier:
            if dd_identifier:
                _dd_uni = str(st.session_state.get("selected_deep_dive_universe") or st.session_state.get("scan_universe_select") or "NIFTY 50")
                _dd_prof = get_strategy_profile(_dd_uni)
                _dd_zone = float(_dd_prof["zone_pct"]) if playbook_lock else zone_pct
                _dd_swing = float(_dd_prof["min_swing_pct"]) if playbook_lock else min_swing_pct
                with st.spinner(f"Loading weekly structure & touch history for {dd_identifier}..."):
                    if load_dd:
                        _cached_deep_dive.clear()
                    dd_data = _cached_deep_dive(
                        dd_identifier,
                        dd_type or "STOCK",
                        _dd_zone,
                        _dd_swing,
                        _dd_uni,
                    )

                if "error" in dd_data:
                    st.warning(dd_data["error"])
                else:
                    wdf = dd_data["weekly_df"]
                    meta = dd_data["meta"]
                    eligible = meta.get("eligible_emas", [])
                    last_row = wdf.iloc[-1]

                    with st.container(horizontal=True):
                        st.metric("Latest Close", f"{last_row['Close']:,.2f}", f"{last_row.get('Weekly_Ret_Pct', 0):+.2f}% (1W)", border=True)
                        for p in (50, 100, 200):
                            if p in eligible and pd.notna(last_row.get(f"EMA_{p}")):
                                st.metric(
                                    f"{p}W EMA",
                                    f"{last_row[f'EMA_{p}']:,.2f}",
                                    f"{last_row[f'Dist_{p}_Pct']:+.2f}% away",
                                    border=True,
                                )
                            else:
                                st.metric(f"{p}W EMA", "N/A", f"Need {p}W (has {meta['total_weeks']}W)", border=True)
                        rsi_disp = f"{last_row['RSI_14']:.1f}" if pd.notna(last_row.get("RSI_14")) else "NA"
                        rvol_disp = f"{last_row['RVOL_Adj']:.2f}x" if (meta["has_volume"] and pd.notna(last_row.get("RVOL_Adj"))) else "No-Vol Mode"
                        st.metric("14W RSI / RVOL", f"{rsi_disp} / {rvol_disp}", border=True)

                    # Plain-English Verdict & Story Card (when inside zone / extension / near-miss)
                    ev = dd_data.get("alert_eval")
                    if ev:
                        with st.container(border=True):
                            with st.container(horizontal=True):
                                st.subheader(f"{ev['symbol']} · {ev['ema_hit']} EMA")
                                st.markdown(_verdict_badge_label(ev["verdict"]))
                                if ev.get("pattern_tier"):
                                    st.markdown(_pattern_badge_label(ev["pattern_tier"]))
                                if ev.get("is_sniper"):
                                    st.markdown(":violet-badge[200W Bull-Stack Sniper]")
                                bt_lbl_dd = ev.get("rule_backtest_label")
                                bt_part_dd = f" · 10Y Rule Win: **{bt_lbl_dd}**" if bt_lbl_dd else ""
                                st.markdown(f"**Score: {ev['conviction_score']}%**{bt_part_dd} · `{ev['signal_status']}`")
                            _render_should_buy_box(ev)
                            c_dd1, c_dd2 = st.columns(2)
                            with c_dd1:
                                st.markdown("**What the Chart Shows Now**")
                                st.markdown(f"- {ev.get('simple_trend', '')}")
                                st.markdown(f"- {ev.get('simple_touch_line', '')}")
                                st.markdown(f"- **{ev.get('expected_outcome_line', '')}**")
                                st.markdown(f"- **Safe Stop-Loss:** Weekly close below `{ev['invalidation_px']:,.2f}`")
                            with c_dd2:
                                st.markdown(f"**Past Track Record on {ev['ema_hit']} EMA**")
                                st.markdown(f"**{ev.get('simple_history_headline', '')}**")
                                for b in (ev.get("simple_history_bullets") or [])[:5]:
                                    st.markdown(f"- {b}")
                            if ev.get("score_breakdown"):
                                with st.expander(f"Where the {ev['conviction_score']}% Score Comes From"):
                                    st.dataframe(pd.DataFrame(ev["score_breakdown"]), hide_index=True)
                            with st.container(horizontal=True):
                                st.caption(f"Execution Plan: {ev['profit_guidance']}")
                                if ("BUY" in ev["verdict"] or ev["verdict"] == "LIVE WATCH") and st.button(
                                    "Track Buy (Habit D)",
                                    key=f"dd_track_{ev['symbol']}",
                                    icon=":material/add_task:",
                                ):
                                    _track_trade_dialog(
                                        {
                                            "symbol": ev["symbol"],
                                            "buy_price": float(ev["close"]),
                                            "initial_sl": float(ev["invalidation_px"]),
                                            "asset_type": ev.get("asset_type", "STOCK"),
                                            "ema_period": int(ev["ema_period"]),
                                        }
                                    )
                    else:
                        st.info(
                            f"{dd_identifier} is currently outside ±{zone_pct:.1f}% of all eligible EMAs and not in a violent profit-booking climax. "
                            f"You can still inspect its full historical touch behavior below."
                        )

                    # Focus EMA check
                    focus_ema = dd_ema if dd_ema in eligible else (eligible[0] if eligible else 50)
                    ep_bundle = dd_data["episodes_by_ema"].get(focus_ema, {"last_3_episodes": [], "completed_episodes": [], "active_episode": None, "touch_fatigue_3y": 0})
                    completed_eps = [e.to_dict() for e in ep_bundle.get("completed_episodes", [])]
                    last_3_eps = [e.to_dict() for e in ep_bundle.get("last_3_episodes", [])]

                    # Habit D overlay lines from Open Tracked Trade (priority) or active Buy eval
                    hd_levels: dict[str, Any] | None = None
                    open_match = [t for t in _safe_load_trades_ui() if t.get("status") != "CLOSED" and t.get("symbol") == dd_identifier]
                    if open_match:
                        ev_tr = evaluate_habit_d_trade(open_match[-1], wdf)
                        hd_levels = {
                            "entry_px": ev_tr["buy_price"],
                            "step1_px": None if ev_tr.get("half_booked") else ev_tr["step1_target_px"],
                            "step1_pct": ev_tr.get("step1_pct", HABIT_D_STEP1_PCT),
                            "sl_px": ev_tr["active_sl"],
                            "sl_label": f"Trail SL (-{ev_tr.get('trail_pct', HABIT_D_TRAIL_PCT):.0f}%)" if ev_tr.get("half_booked") else "Initial SL",
                        }
                    elif ev and ("BUY" in ev["verdict"] or ev["verdict"] == "LIVE WATCH"):
                        hd_levels = {
                            "entry_px": ev["close"],
                            "step1_px": ev.get("habit_d_step1_px") or round(float(ev["close"]) * (1.0 + float(active_profile["step1_pct"]) / 100.0), 2),
                            "step1_pct": float(ev.get("habit_d_step1_pct") or active_profile["step1_pct"]),
                            "sl_px": ev["invalidation_px"],
                            "sl_label": "Planned SL",
                        }

                    _dd_tv_sym = f"NSE:{dd_identifier}" if (dd_type or "STOCK") == "STOCK" else f"NSE:{dd_identifier.replace(' ', '')}"
                    _dd_plot_df = wdf.tail(dd_lb_bars)
                    _dd_tools = render_chart_tools_bar(
                        f"dd_{dd_identifier}",
                        last_close=float(last_row["Close"]),
                        default_entry=(hd_levels or {}).get("entry_px"),
                        default_target=(hd_levels or {}).get("step1_px"),
                        default_sl=(hd_levels or {}).get("sl_px"),
                        tv_symbol=_dd_tv_sym,
                        plot_df=_dd_plot_df,
                    )
                    fig = _build_deep_dive_chart(dd_identifier, wdf, focus_ema, completed_eps, zone_pct, habit_d_levels=hd_levels, lookback_bars=dd_lb_bars)
                    apply_chart_overlays(fig, _dd_plot_df, _dd_tools, row=1, col=1)
                    st.plotly_chart(fig, width="stretch", config=PLOTLY_PRO_CONFIG)

                    # Conclusion 1 Table
                    st.subheader(f"What Happened Earlier Whenever {dd_identifier} Touched the {focus_ema}W EMA")
                    if ep_bundle.get("active_episode"):
                        act = ep_bundle["active_episode"]
                        st.info(
                            f"Ongoing touch started {act['start_date']} ({act['weeks_in_zone']} weeks ago) — "
                            f"Gain so far: {act['mfe_so_far_pct']:+.1f}%, Max dip so far: {act['mae_so_far_pct']:+.1f}%."
                        )
                    if last_3_eps:
                        ep_df = pd.DataFrame(completed_eps[::-1])
                        cols = [
                            "touch_date", "touch_close", "ema_at_touch", "prior_trend",
                            "mfe_pct", "mae_pct", "return_to_ema_pct", "retouch_date",
                            "weeks_elapsed", "rsi_at_touch", "rvol_at_touch", "outcome",
                        ]
                        st.dataframe(
                            ep_df[[c for c in cols if c in ep_df.columns]],
                            hide_index=True,
                            column_config={
                                "touch_date": "Touch Date",
                                "touch_close": st.column_config.NumberColumn("Price at Touch", format="%.2f"),
                                "ema_at_touch": st.column_config.NumberColumn(f"{focus_ema}W EMA", format="%.2f"),
                                "prior_trend": "Trend Before Touch",
                                "mfe_pct": st.column_config.NumberColumn("Max Rebound %", format="%+.1f%%"),
                                "mae_pct": st.column_config.NumberColumn("Worst Dip First %", format="%+.1f%%"),
                                "return_to_ema_pct": st.column_config.NumberColumn("Drop Back to EMA %", format="%+.1f%%"),
                                "retouch_date": "Next Touch Date",
                                "weeks_elapsed": "Weeks",
                                "rsi_at_touch": st.column_config.NumberColumn("14W RSI", format="%.1f"),
                                "rvol_at_touch": st.column_config.NumberColumn("Volume vs Avg", format="%.2fx"),
                                "outcome": "Result",
                            },
                        )
                    else:
                        st.caption(f"No completed touch cycles found yet on {focus_ema}W EMA for {dd_identifier}.")


    # SUB-TAB 3: MY OPEN STOCK TRADES (HABIT D)
    elif _stk_subtab == "My Open Stock Trades (Habit D)":
        _sleeve_opts = {
            "LARGE_NEXT50": "NIFTY 50 / Next 50 (NIFTYBEES · Pool ÷ 4 · +12% / -15%)",
            "MIDCAP_150": "NIFTY MIDCAP 150 (MID150BEES · Pool ÷ 5 · +13% / -20%)",
        }
        _tab_pb_choice = st.segmented_control(
            "Playbook Sleeve View",
            options=["LARGE_NEXT50", "MIDCAP_150", "ALL"],
            format_func=lambda k: _sleeve_opts.get(k, "All Open Trades"),
            default=_pb_key,
            key="tab_trades_sleeve_filter",
        )
        _view_pb = _tab_pb_choice if _tab_pb_choice in STRATEGY_PROFILES else _pb_key
        _view_prof = STRATEGY_PROFILES[_view_pb]
        _v_s1 = float(_view_prof["step1_pct"])
        _v_tr = float(_view_prof["trail_pct"])
        _v_div = int(_view_prof["pool_divisor"])
        _v_idle = str(_view_prof["idle_vehicle"])

        st.subheader(f"My Trades — {_view_prof['label']} (Book 50% at +{_v_s1:.0f}% · Trail -{_v_tr:.0f}% Peak · Pool ÷ {_v_div})")
        st.caption(
            "Log your actual buy price here (or click **Track Buy** on any scanner card). "
            f"Before `+{_v_s1:.0f}%` hits, Initial SL (`min(EMA × 0.965, max(EMA - 1×ATR_14, Touch_Low × 0.99))`) is checked **strictly on Friday Weekly Closes**. "
            f"Once `+{_v_s1:.0f}%` hits, book 50%, rotate half cash back into `{_v_idle}`, "
            f"raise your weekly-close trailing stop (`max(Buy Price, Peak × {1.0 - _v_tr / 100.0:.2f})`), "
            "and hold past `365` days for the `20% STCG → 12.5% LTCG` tax drop."
        )

        if is_github_sync_enabled():
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge("GitHub Cloud Sync ON", color="green", icon=":material/cloud_done:")
                if st.button("Pull from GitHub", key="tab4_gh_pull", icon=":material/cloud_download:"):
                    ok_gh, msg_gh = sync_all_from_github()
                    st.session_state["gh_last_sync_status"] = (ok_gh, msg_gh)
                    st.rerun()
                if st.button("Push to GitHub", key="tab4_gh_push", icon=":material/cloud_upload:"):
                    ok_gh, msg_gh = push_all_to_github()
                    st.session_state["gh_last_sync_status"] = (ok_gh, msg_gh)
                    st.rerun()
                _last_gh = st.session_state.get("gh_last_sync_status")
                if _last_gh:
                    st.caption(("✅ " if _last_gh[0] else "⚠️ ") + str(_last_gh[1]))
        else:
            st.caption(
                "Cloud Persistence: Local JSON mode. To auto-save edits across free Streamlit Cloud restarts and sync with your Friday Telegram bot, add your GitHub Repo + PAT in the **Sync, Cache & Alerts** tab."
            )

        _tab_budget = load_portfolio_budget(playbook_key=_view_pb)
        _all_trades_tmp = _safe_load_trades_ui()
        if st.session_state.get("trades_file_corrupted"):
            st.error("Portfolio summary and sizing are paused because `data/my_trades.json` is damaged. Use **Pull from GitHub** in Tab 5 or repair the file.")
            _open_tmp = []
            _tab_slot_summary = {
                "effective_pool_inr": 0.0,
                "realized_pnl_inr": 0.0,
                "trade_size_inr": 0.0,
                "deployed_inr": 0.0,
                "open_count": 0,
                "available_cash_inr": 0.0,
                "full_slots_free": 0,
                "held_sectors": [],
            }
        else:
            if _tab_pb_choice == "ALL":
                _open_tmp = [t for t in _all_trades_tmp if t.get("status") != "CLOSED"]
            else:
                _open_tmp = [t for t in _all_trades_tmp if t.get("status") != "CLOSED" and str(t.get("playbook_key") or "LARGE_NEXT50") == _view_pb]
            _, _tab_slot_summary = allocate_sniper_slots(
                [],
                _all_trades_tmp,
                float(_tab_budget["total_pool_inr"]),
                divisor=_v_div,
                sniper_only=True,
                compound_realized_pnl=True,
                playbook_key=_view_pb,
            )

        if not st.session_state.get("trades_file_corrupted"):
            _sec_held_list = ", ".join(_tab_slot_summary["held_sectors"]) if _tab_slot_summary["held_sectors"] else "None"
            st.caption(
                f"**4 Slot Priority Rules ({_view_prof['label']} · `{_v_idle}`):** "
                f"(1) Max `Pool ÷ {_v_div}` (`₹{_tab_slot_summary['trade_size_inr']:,.0f}`) per stock — rotate profits back to `{_v_idle}` when 50% books at `+{_v_s1:.0f}%` · "
                f"(2) Never double-buy an already open stock · "
                f"(3) Prefer a **Fresh Sector** over held sectors (`{_sec_held_list}`) · "
                f"(4) Tie-break by Setup Score + Delivery `≥50%`."
            )

        with st.expander(f"+ Log a New Trade Manually ({_view_prof['label']})"):
            master_df_tr = _cached_equity_master()
            _def_m_cap = float(_tab_slot_summary["trade_size_inr"] or 250000.0)
            with st.form("manual_add_trade_form"):
                c_m1, c_m2, c_m3, c_m4 = st.columns(4)
                with c_m1:
                    if not master_df_tr.empty:
                        syms_tr = sorted(master_df_tr["symbol"].dropna().unique().tolist())
                        m_sym = st.selectbox("Symbol", options=syms_tr, index=syms_tr.index("TATASTEEL") if "TATASTEEL" in syms_tr else 0)
                    else:
                        m_sym = st.text_input("Symbol", value="TATASTEEL").strip().upper()
                    m_ema = st.selectbox("Setup EMA", options=[200, 100, 50], index=0)
                with c_m2:
                    m_px = st.number_input("Buy Price (₹)", min_value=0.01, value=160.0, step=0.5)
                    m_dt = st.date_input("Buy Date", value=date.today())
                with c_m3:
                    m_sl = st.number_input("Initial SL (Weekly Close < ₹)", min_value=0.01, value=152.0, step=0.5)
                    m_cap = st.number_input("Capital Deployed (₹)", min_value=1000.0, value=_def_m_cap, step=10000.0)
                with c_m4:
                    m_pb = st.selectbox(
                        "Playbook Sleeve",
                        options=["LARGE_NEXT50", "MIDCAP_150"],
                        index=0 if _view_pb == "LARGE_NEXT50" else 1,
                        format_func=lambda k: STRATEGY_PROFILES[k]["label"],
                    )
                    m_note = st.text_input("Notes", value="")
                if st.form_submit_button("Add Trade to Tracker", type="primary", icon=":material/add_task:"):
                    _chosen_m_prof = STRATEGY_PROFILES[m_pb]
                    try:
                        add_trade(
                            symbol=m_sym,
                            buy_price=m_px,
                            initial_sl=m_sl,
                            buy_date=m_dt.isoformat(),
                            capital_inr=m_cap,
                            asset_type="STOCK",
                            ema_period=int(m_ema),
                            notes=m_note,
                            playbook_key=m_pb,
                            step1_pct=float(_chosen_m_prof["step1_pct"]),
                            trail_pct=float(_chosen_m_prof["trail_pct"]),
                            idle_vehicle=str(_chosen_m_prof["idle_vehicle"]),
                        )
                        st.success(f"Added {m_sym} at ₹{m_px:,.2f} (₹{m_cap:,.0f}) under {_chosen_m_prof['label']}.")
                        st.rerun()
                    except TradesFileCorruptedError as exc:
                        st.error(f"Could not save trade because `data/my_trades.json` is damaged: {exc}")

        all_trades = _all_trades_tmp
        open_trades = _open_tmp
        closed_trades = [t for t in all_trades if t.get("status") == "CLOSED"]

        if open_trades:
            evaluated_open: list[dict[str, Any]] = []
            for tr in open_trades:
                w_tr = _cached_trade_weekly_df(tr["symbol"], tr.get("asset_type", "STOCK"))
                evaluated_open.append(evaluate_habit_d_trade(tr, w_tr))

            phase1_cnt = sum(1 for x in evaluated_open if not x.get("half_booked"))
            phase2_cnt = sum(1 for x in evaluated_open if x.get("half_booked"))
            action_cnt = sum(
                1
                for x in evaluated_open
                if any(k in x["action_status"] for k in ("BOOK 50%", "EXIT", "WATCH FRIDAY", "STALE DATA", "INVALID TRADE"))
            )
            with st.container(horizontal=True):
                st.metric("Open Trades", len(evaluated_open), border=True)
                st.metric(f"Phase 1 (Waiting +{_v_s1:.0f}%)", phase1_cnt, border=True)
                st.metric("Phase 2 (Trailing Risk-Free)", phase2_cnt, border=True)
                st.metric("Action Needed Now", action_cnt, border=True)

            if st.button("Send Habit D Trade Alerts to Telegram", icon=":material/send:", key="send_habit_d_tg"):
                ok_hd, msg_hd = send_habit_d_telegram_alerts(evaluated_open, st.session_state["alert_settings"])
                st.success(msg_hd) if ok_hd else st.error(msg_hd)

            for ev_tr in evaluated_open:
                _tr_s1 = float(ev_tr.get("step1_pct") or _v_s1)
                _tr_tr = float(ev_tr.get("trail_pct") or _v_tr)
                _tr_pb_lbl = "Midcap 150" if ev_tr.get("playbook_key") == "MIDCAP_150" else "N50/Next50"
                with st.container(border=True):
                    c_th, c_tb = st.columns([4.2, 1.8], vertical_alignment="center")
                    with c_th:
                        with st.container(horizontal=True):
                            st.markdown(f"### {ev_tr['symbol']} · {ev_tr.get('ema_period', 200)}W Setup")
                            tone = ev_tr["status_tone"]
                            st.markdown(f":{tone}-badge[{ev_tr['action_status']}]")
                            st.markdown(f":blue-badge[{_tr_pb_lbl} · +{_tr_s1:.0f}%/-{_tr_tr:.0f}%]")
                            st.markdown(f":gray-badge[{ev_tr['tax_tier']} · {ev_tr['ltcg_progress']}]")
                            if not ev_tr.get("invalid_trade") and not ev_tr.get("half_booked") and ev_tr.get("asset_type", "STOCK") == "STOCK":
                                _tr_earn = _cached_earnings_info(ev_tr["symbol"])
                                if _tr_earn.get("earnings_within_7d"):
                                    st.markdown(f":orange-badge[⚠ EARNINGS IN {_tr_earn.get('days_away')}D ({_tr_earn.get('earnings_date')})]")
                    with c_tb:
                        with st.container(horizontal=True):
                            if st.button("Chart", key=f"tr_chart_{ev_tr['id']}", icon=":material/candlestick_chart:"):
                                _set_deep_dive_target(
                                    ev_tr["symbol"],
                                    ev_tr.get("asset_type", "STOCK"),
                                    int(ev_tr.get("ema_period", 200)),
                                )
                                st.session_state["_stk_pending_subtab"] = "EMA · Volume · RSI Chart"
                                st.rerun()
                            if st.button("Delete", key=f"tr_del_{ev_tr['id']}", icon=":material/delete:"):
                                try:
                                    delete_trade(ev_tr["id"])
                                    st.rerun()
                                except TradesFileCorruptedError as exc:
                                    st.error(f"Could not delete trade because `data/my_trades.json` is damaged: {exc}")

                    if ev_tr["status_tone"] == "green":
                        st.success(f"**Next Action:** {ev_tr['next_instruction']}")
                    elif ev_tr["status_tone"] == "red":
                        st.error(f"**Next Action:** {ev_tr['next_instruction']}")
                    elif ev_tr["status_tone"] == "orange":
                        st.warning(f"**Next Action:** {ev_tr['next_instruction']}")
                    else:
                        st.info(f"**Next Action:** {ev_tr['next_instruction']}")

                    _tr_bp = float(ev_tr.get("buy_price") or 0.0)
                    _tr_cap = float(ev_tr.get("capital_inr") or 250000.0)
                    _tr_tot_qty = int(ev_tr.get("total_qty") or (int(_tr_cap // _tr_bp) if (_tr_cap > 0 and _tr_bp > 0) else 0))
                    _tr_half_qty = int(ev_tr.get("half_qty") or (max(1, _tr_tot_qty // 2) if _tr_tot_qty > 0 else 0))
                    _tr_rem_qty = int(ev_tr.get("rem_qty") or max(0, _tr_tot_qty - _tr_half_qty))
                    _tr_cat_pct = float(ev_tr.get("cat_sl_pct") or (28.0 if ev_tr.get("playbook_key") == "MIDCAP_150" else 25.0))
                    _tr_cat_trig = float(ev_tr.get("cat_trigger_px") or round(_tr_bp * (1.0 - _tr_cat_pct / 100.0), 2))
                    _tr_cat_lim = float(ev_tr.get("cat_limit_px") or round(_tr_cat_trig * 0.98, 2))
                    with st.container(horizontal=True):
                        st.metric("Buy Price", f"₹{_tr_bp:,.2f}", f"Date: {ev_tr.get('buy_date', '')}", border=True)
                        st.metric("Latest Close", f"₹{float(ev_tr.get('current_px') or _tr_bp):,.2f}", f"{float(ev_tr.get('unrealized_pct') or 0.0):+.2f}%", border=True)
                        st.metric("Peak Since Buy", f"₹{float(ev_tr.get('peak_high') or _tr_bp):,.2f}", border=True)
                        if not ev_tr.get("half_booked"):
                            st.metric(f"Step 1 Target (+{_tr_s1:.0f}%)", f"₹{float(ev_tr.get('step1_target_px') or 0.0):,.2f}", f"GTT Sell {_tr_half_qty} sh", border=True)
                            st.metric("Initial SL (Fri Close)", f"< ₹{float(ev_tr.get('active_sl') or 0.0):,.2f}", "NOT broker intraday", border=True)
                            st.metric(
                                f"Catastrophe GTT (-{_tr_cat_pct:.0f}%)",
                                f"₹{_tr_cat_trig:,.2f}",
                                f"Lim ₹{_tr_cat_lim:,.2f} · {_tr_tot_qty} sh",
                                delta_color="off",
                                delta_arrow="off",
                                border=True,
                            )
                        else:
                            st.metric("50% Booked At", f"₹{float(ev_tr.get('half_booked_price') or ev_tr.get('step1_target_px') or 0.0):,.2f}", f"Cancel old {_tr_tot_qty}-sh GTT", border=True)
                            st.metric(f"Trail SL (-{_tr_tr:.0f}% Peak)", f"< ₹{float(ev_tr.get('active_sl') or _tr_bp):,.2f}", f"Floor ₹{_tr_bp:,.2f} · {_tr_rem_qty} sh", border=True)
                        st.metric("Est. Post-Tax P&L", f"₹{float(ev_tr.get('est_net_inr') or 0.0):+,.0f}", f"{float(ev_tr.get('post_tax_pct') or 0.0):+.2f}%", border=True)

                    if ev_tr.get("cat_gtt_status") == "CANCEL_OR_HALVE":
                        st.warning(f"**Broker GTT Action Required:** {ev_tr['cat_gtt_guide']}")
                    elif ev_tr.get("cat_gtt_guide"):
                        st.caption(f"🛡️ **{ev_tr['cat_gtt_guide']}**")

                    if not ev_tr.get("invalid_trade"):
                        with st.container(horizontal=True):
                            if not ev_tr.get("half_booked"):
                                with st.popover(f"Mark 50% Booked (+{_tr_s1:.0f}%)", icon=":material/check_circle:"):
                                    b1_px_in = st.number_input(
                                        "Sell Price for First 50% (₹)",
                                        min_value=0.01,
                                        value=max(0.01, float(ev_tr["current_px"] if ev_tr["current_px"] >= ev_tr["step1_target_px"] else ev_tr["step1_target_px"])),
                                        key=f"b1_px_{ev_tr['id']}",
                                    )
                                    if st.button("Confirm 50% Booked", type="primary", key=f"b1_go_{ev_tr['id']}"):
                                        try:
                                            mark_half_booked(ev_tr["id"], booked_price=b1_px_in)
                                            st.toast(f"Moved {ev_tr['symbol']} to Phase 2 (Risk-Free Trailing)!")
                                            st.rerun()
                                        except TradesFileCorruptedError as exc:
                                            st.error(f"Could not update trade because `data/my_trades.json` is damaged: {exc}")
                            with st.popover("Close Remaining / Full Trade", icon=":material/done_all:"):
                                ex_px_in = st.number_input(
                                    "Final Exit Price (₹)",
                                    min_value=0.01,
                                    value=max(0.01, float(ev_tr["current_px"])),
                                    key=f"ex_px_{ev_tr['id']}",
                                )
                                if st.button("Confirm Exit", type="primary", key=f"ex_go_{ev_tr['id']}"):
                                    try:
                                        close_trade(ev_tr["id"], exit_price=ex_px_in)
                                        st.toast(f"Closed {ev_tr['symbol']} trade.")
                                        st.rerun()
                                    except TradesFileCorruptedError as exc:
                                        st.error(f"Could not close trade because `data/my_trades.json` is damaged: {exc}")
        else:
            st.info("No open Habit D trades tracked yet. Click **Track Buy** on any scanner card or use **+ Log a New Trade Manually** above.")

        if closed_trades:
            with st.expander(f"Closed Trades History ({len(closed_trades)})"):
                closed_eval = [evaluate_habit_d_trade(t, pd.DataFrame()) for t in closed_trades]
                c_df = pd.DataFrame(closed_eval)
                show_c = ["symbol", "buy_date", "buy_price", "half_booked", "half_booked_price", "exit_date", "exit_price", "unrealized_pct", "post_tax_pct", "est_net_inr", "tax_tier"]
                st.dataframe(c_df[[c for c in show_c if c in c_df.columns]], hide_index=True)

        with st.expander("Broker GTT, Limit Buffer & Warning Badge Playbook (Zerodha / Dhan)", icon=":material/shield:"):
            st.markdown(
                "- **Catastrophe GTT (`-25%` Large-Cap / `-28%` Midcap 150):** Your normal Initial SL is checked **only on Friday close** (`3:15–3:25 PM`). Place an emergency Catastrophe Sell GTT (`100%` shares) at `-25%` (`N50/Next50`) or `-28%` (`Midcap 150`) to cap black-swan mid-week crashes without causing whipsaws.\n"
                "- **Use `-2%` Limit Buffer (or Market MPP):** Never set `Trigger = Limit` on a Sell GTT—during a fast 9:15 AM gap-down, set `Limit = Trigger × 0.98` (~2% below Trigger) so NSE fills at the best available price instead of leaving the order unexecuted.\n"
                "- **Cancel / Halve Immediately After Step-1 (`+12% / +13%`):** Brokers do not reduce your separate 100% Catastrophe GTT when your 50% Step-1 GTT fills. As soon as you click **Mark 50% Booked**, **cancel** the old 100% Catastrophe GTT (your remaining 50% is now trailing risk-free at `Cost`), preventing short-delivery auction penalties.\n"
                "- **Corporate Actions (Splits / Bonuses / Demergers):** Zerodha & Dhan auto-cancel GTTs on ex-date—re-place your adjusted Step-1 GTT (`qty × split ratio`, `target ÷ ratio`).\n"
                "- **Informational Warning Badges (Do NOT Blindly Block):** `⚠ EARNINGS IN ≤7D` → prefer clean Fresh Sector first or deploy 50% now + 50% next Friday · `⚠ Wide SL (>15%)` → strong EMA bounces (use 75% size only if uncomfortable) · `⚠ Gap Week` → check NSE news for 60s (take broad market panic normally, skip fraud/auditor shocks)."
            )


    # SUB-TAB 4: PORTFOLIO, XIRR, TAX & BROKERAGE (DHAN PERSONAL)
    elif _stk_subtab == "Portfolio, XIRR, Tax & Brokerage":
        render_stock_portfolio_subtab(
            playbook_key=_active_pk,
            all_trades=_stk_all_trades,
            evaluated_open_trades=_stk_eval_open,
            fallback_pool_inr=_stk_budget_fb,
            show_kpi_strip=False,
        )


# ===========================================================================
# TAB 2: ETF ROTATION PLAYBOOK (ZERODHA HUF — ALL-32 · POOL / 4 · RIDE 50W)
# ===========================================================================
with tab_etf:
    render_etf_rotation_tab()


# ===========================================================================
# TAB 3: BACKTEST & ACCURACY LAB (+ LEGACY RESEARCH INDEX RADAR)
# ===========================================================================
with tab_bt:
    st.subheader("Empirical Strategy Accuracy Lab (Full Technical 5-Pillar Backtest)")
    st.caption(
        "Point-in-time test across closed weekly episodes (supports 15Y OHLC fetch for up to 10Y active 200W EMA history; "
        "tests EMA Stack, Candle Close, RSI, RVOL, RS vs NIFTY, R:R, and Probability Score — excluding NSE Delivery % which has live history only)."
    )

    with st.container(horizontal=True):
        bt_target = st.selectbox("Validation Universe", options=["NSE INDICES (CORE)"] + PRIORITY_UNIVERSES[:-2], index=1)
        run_bt_btn = st.button("Run Historical Validation", type="primary", icon=":material/analytics:")

    _bt_prof = get_strategy_profile(bt_target)
    _bt_zone = float(_bt_prof["zone_pct"]) if playbook_lock else zone_pct
    _bt_swing = float(_bt_prof["min_swing_pct"]) if playbook_lock else min_swing_pct
    if bt_target != "NSE INDICES (CORE)":
        st.caption(f"Using **{_bt_prof['label']}**: Proximity `±{_bt_zone:.1f}%`, Separation Swing `≥{_bt_swing:.0f}%`.")

    if run_bt_btn:
        with st.spinner(f"Running full point-in-time historical validation on {bt_target}..."):
            bt_df = run_historical_backtest(
                universe_name=bt_target,
                is_index_radar=(bt_target == "NSE INDICES (CORE)"),
                zone_pct=_bt_zone,
                min_swing_away_pct=_bt_swing,
            )
            st.session_state["backtest_df"] = bt_df
            st.session_state["backtest_universe"] = bt_target

    bt_df = st.session_state.get("backtest_df")
    _bt_res_uni = str(st.session_state.get("backtest_universe") or bt_target)
    _bt_res_prof = get_strategy_profile(_bt_res_uni)
    _bt_target_pct = float(_bt_res_prof["step1_pct"])
    if bt_df is not None and not bt_df.empty:
        # Summary Comparison by Score Tier
        if "hist_score" in bt_df.columns:
            with st.expander("Quick Accuracy Comparison: All Touches vs. High-Probability Setups"):
                comp_rows = []
                for lbl, sub in [
                    ("All Historical Touches", bt_df),
                    ("Probability Score ≥ 65%", bt_df[bt_df["hist_score"] >= 65]),
                    ("Probability Score ≥ 75%", bt_df[bt_df["hist_score"] >= 75]),
                    ("CONFIRMED BUY Verdict", bt_df[bt_df["hist_verdict"] == "CONFIRMED BUY"]),
                    ("CONFIRMED BUY or BUY ON DIP", bt_df[bt_df["hist_verdict"].isin(["CONFIRMED BUY", "BUY ON DIP (Staggered)"])]),
                    ("Sniper Mode (Rising 200W + Green/Strong Close + Not Trap)", bt_df[sniper_mask_df(bt_df)]),
                ]:
                    if len(sub) > 0:
                        clean_hit = (
                            (sub["hit_10_cleanly"] == True)  # noqa: E712
                            if "hit_10_cleanly" in sub.columns
                            else (sub["mfe_pct"] >= 10.0)
                        )
                        comp_rows.append(
                            {
                                "Filter": lbl,
                                "Touches": len(sub),
                                "Path-Clean +10% (Before -10% Dip)": f"{clean_hit.mean() * 100:.1f}%",
                                "Raw MFE ≥+10%": f"{(sub['mfe_pct'] >= 10.0).mean() * 100:.1f}%",
                                f"Target ≥+{_bt_target_pct:.0f}%": f"{(sub['mfe_pct'] >= _bt_target_pct).mean() * 100:.1f}%",
                                "Big Rebound ≥+20%": f"{(sub['mfe_pct'] >= 20.0).mean() * 100:.1f}%",
                                "Median Gain": f"{sub['mfe_pct'].median():+.1f}%",
                                "Median Dip": f"{sub['mae_pct'].median():+.1f}%",
                            }
                        )
                if comp_rows:
                    st.dataframe(pd.DataFrame(comp_rows), hide_index=True)

        bt_sniper_cnt = int(sniper_mask_df(bt_df).sum())
        _bt_win_hint = (
            f"61.3%–61.9% Live 1st-Touch Hit+{_bt_target_pct:.0f}% (68.8% episode-only)"
            if _bt_res_prof["key"] == "MIDCAP_150"
            else "64.5%–65.1% Live 1st-Touch Hit+12% (65.7% episode-only)"
        )
        bt_sniper_on = st.toggle(
            f"Sniper Mode (Strict BullStack 200W + Green/Close ≥50% + RSI ≤60 + Not Trap · {_bt_win_hint}) — {bt_sniper_cnt} historical episodes",
            value=False,
            key="bt_sniper_mode",
            help="Locks the backtest metrics, risk/reward chart, and episode table below to Strict BullStack Rising 200W EMA + Green/Strong Close (≥50%) + RSI ≤ 60 + Not Value Trap.",
        )

        with st.container(horizontal=True):
            bt_ema = st.pills("EMA Period", options=[50, 100, 200], default=[50, 100, 200], selection_mode="multi")
            bt_min_score = st.slider("Min Probability Score (%)", 0, 90, 0, 5)
            verdict_opts = sorted(bt_df["hist_verdict"].dropna().unique().tolist()) if "hist_verdict" in bt_df.columns else []
            bt_verdicts = st.pills("Historical Verdict", options=verdict_opts, default=verdict_opts, selection_mode="multi")

        with st.container(horizontal=True):
            bt_rsi = st.selectbox("14W RSI Bucket", options=["ALL", "< 30", "30 - 45", "45 - 55", "55 - 70", "> 70"], index=0)
            bt_rvol = st.selectbox("20W RVOL Bucket", options=["ALL", "> 1.2x (High)", "0.8x - 1.2x", "< 0.8x (Low)"], index=0)
            bt_candle = st.selectbox("Candle Strength", options=["ALL", "Strong / Green (Close ≥50% or Green)", "Weak Close (<50%)"], index=0)
            stack_opts = sorted(bt_df["ema_stack"].dropna().unique().tolist()) if "ema_stack" in bt_df.columns else []
            bt_stacks = st.pills("EMA Stack", options=stack_opts, default=stack_opts, selection_mode="multi")

        fdf = bt_df[bt_df["ema_period"].isin(bt_ema or [50, 100, 200])].copy()
        if "hist_score" in fdf.columns and bt_min_score > 0:
            fdf = fdf[fdf["hist_score"] >= bt_min_score]
        if "hist_verdict" in fdf.columns and bt_verdicts:
            fdf = fdf[fdf["hist_verdict"].isin(bt_verdicts)]
        if "ema_stack" in fdf.columns and bt_stacks:
            fdf = fdf[fdf["ema_stack"].isin(bt_stacks)]
        if bt_candle == "Strong / Green (Close ≥50% or Green)" and "close_pos" in fdf.columns:
            fdf = fdf[(fdf["close_pos"] >= 0.50) | (fdf["is_green_candle"] == True)]  # noqa: E712
        elif bt_candle == "Weak Close (<50%)" and "close_pos" in fdf.columns:
            fdf = fdf[fdf["close_pos"] < 0.50]

        if bt_rsi == "< 30":
            fdf = fdf[fdf["rsi_at_touch"] < 30]
        elif bt_rsi == "30 - 45":
            fdf = fdf[(fdf["rsi_at_touch"] >= 30) & (fdf["rsi_at_touch"] <= 45)]
        elif bt_rsi == "45 - 55":
            fdf = fdf[(fdf["rsi_at_touch"] > 45) & (fdf["rsi_at_touch"] <= 55)]
        elif bt_rsi == "55 - 70":
            fdf = fdf[(fdf["rsi_at_touch"] > 55) & (fdf["rsi_at_touch"] <= 70)]
        elif bt_rsi == "> 70":
            fdf = fdf[fdf["rsi_at_touch"] > 70]

        if bt_rvol == "> 1.2x (High)":
            fdf = fdf[fdf["rvol_at_touch"] >= 1.2]
        elif bt_rvol == "0.8x - 1.2x":
            fdf = fdf[(fdf["rvol_at_touch"] >= 0.8) & (fdf["rvol_at_touch"] < 1.2)]
        elif bt_rvol == "< 0.8x (Low)":
            fdf = fdf[fdf["rvol_at_touch"] < 0.8]

        if bt_sniper_on:
            fdf = fdf[sniper_mask_df(fdf)]

        if not fdf.empty:
            win_rate = (fdf["mfe_pct"] >= _bt_target_pct).mean() * 100.0
            path_clean_rate = (
                (fdf["hit_10_cleanly"] == True).mean() * 100.0  # noqa: E712
                if "hit_10_cleanly" in fdf.columns
                else ((fdf["mfe_pct"] >= 10.0) & (fdf["mae_pct"] > -10.0)).mean() * 100.0
            )
            med_mfe = fdf["mfe_pct"].median()
            med_mae = fdf["mae_pct"].median()
            med_wks = fdf["weeks_elapsed"].median()

            with st.container(horizontal=True):
                st.metric("Episodes Matched", len(fdf), border=True)
                st.metric("Path-Clean +10% (Before -10% Dip)", f"{path_clean_rate:.1f}%", border=True)
                st.metric(f"Raw MFE Rebound (≥+{_bt_target_pct:.0f}%)", f"{win_rate:.1f}%", border=True)
                st.metric("Median Max Gain", f"{med_mfe:+.1f}%", border=True)
                st.metric("Median Worst Dip", f"{med_mae:+.1f}%", border=True)
                st.metric("Median Cycle Weeks", f"{med_wks:.0f}W", border=True)

            fig_bt = go.Figure(
                data=go.Scatter(
                    x=fdf["mae_pct"],
                    y=fdf["mfe_pct"],
                    mode="markers",
                    text=fdf["symbol"] + " (" + fdf["touch_date"] + ")",
                    marker={"size": 7, "color": fdf["ema_period"], "colorscale": "Viridis", "showscale": True},
                )
            )
            fig_bt.update_layout(
                title="Historical Episode Risk vs. Reward (MAE % vs. MFE %)",
                xaxis_title="Worst Adverse Dip Before Resolution (MAE %)",
                yaxis_title="Max Favorable Rise (MFE %)",
                template="plotly_dark",
                paper_bgcolor="#0F172A",
                plot_bgcolor="#0F172A",
                height=420,
            )
            st.plotly_chart(fig_bt)
            st.dataframe(fdf.sort_values("touch_date", ascending=False), hide_index=True)
        else:
            st.info("No historical episodes matched the selected RSI/RVOL/Trend filters.")


    with st.expander("Legacy NSE Indices Radar (Research Explorer — separate from ETF Rotation)", icon=":material/explore:"):
        st.caption("Note: For actual ETF trading & alerts, use the **ETF Rotation (All-32 · Pool ÷ 4)** tab (which runs strictly on your locked Ride 50W rules).")
        # NSE INDICES RADAR
        col_i1, col_i2 = st.columns([3, 1], vertical_alignment="bottom")
        with col_i1:
            idx_scope = st.segmented_control(
                "NSE Index Universe",
                options=["CORE (~34 Broad + Sector + Thematic)", "ALL (~139 Listed NSE Indices)"],
                default="CORE (~34 Broad + Sector + Thematic)",
            )
        with col_i2:
            run_idx_btn = st.button("Scan NSE Indices", type="primary", icon=":material/play_arrow:", width="stretch")

        if run_idx_btn:
            scope_key = "ALL" if (idx_scope and idx_scope.startswith("ALL")) else "CORE"
            prog = st.progress(0, text="Fetching NSE Indices historical OHLC & turnover...")

            def _on_idx_prog(done: int, total: int, name: str) -> None:
                prog.progress(min(done / max(total, 1), 1.0), text=f"Analyzing {name} ({done}/{total})...")

            idx_res = scan_nse_indices(
                index_scope=scope_key,
                zone_pct=zone_pct,
                min_swing_away_pct=min_swing_pct,
                scan_mode=scan_mode or "HYBRID",
                include_atr_near_miss=include_atr_near,
                enable_profit_radar=enable_profit_radar,
                force_refresh=force_refresh,
                progress_cb=_on_idx_prog,
            )
            prog.empty()
            st.session_state["index_scan_result"] = idx_res

        idx_res = st.session_state.get("index_scan_result")
        if idx_res:
            idx_alerts = idx_res["alerts"]
            with st.container(horizontal=True):
                st.metric("Indices Scanned", idx_res["total_scanned"], border=True)
                st.metric("Indices at EMA / Climax", len(idx_alerts), border=True)
                st.metric(
                    "Bullish Index Setups",
                    sum(1 for a in idx_alerts if "BUY" in a["verdict"] or a["verdict"] == "LIVE WATCH"),
                    border=True,
                )

            if idx_alerts:
                with st.container(horizontal=True):
                    if st.button("Send Index Alerts to Telegram", icon=":material/send:"):
                        s = st.session_state["alert_settings"]
                        ok, msg = send_telegram_alerts("NSE INDICES RADAR", filter_alerts_for_dispatch(idx_alerts, s), s, idx_res.get("nifty_regime"))
                        st.success(msg) if ok else st.error(msg)
                    if st.button("Send Index Digest Email", icon=":material/mail:"):
                        s = st.session_state["alert_settings"]
                        ok, msg = send_email_alerts("NSE INDICES RADAR", filter_alerts_for_dispatch(idx_alerts, s), s, idx_res.get("nifty_regime"))
                        st.success(msg) if ok else st.error(msg)

            _render_alerts_table(idx_alerts, key_prefix="index_scan", asset_type="INDEX")

            if idx_res.get("all_snapshots"):
                with st.expander("All Scanned NSE Indices Distance Overview"):
                    snap_df = pd.DataFrame(idx_res["all_snapshots"])
                    st.dataframe(
                        snap_df,
                        hide_index=True,
                        column_config={
                            "dist_50_pct": st.column_config.NumberColumn("50W Dist%", format="%+.2f%%"),
                            "dist_100_pct": st.column_config.NumberColumn("100W Dist%", format="%+.2f%%"),
                            "dist_200_pct": st.column_config.NumberColumn("200W Dist%", format="%+.2f%%"),
                            "rsi_14": st.column_config.NumberColumn("14W RSI", format="%.1f"),
                            "rvol": st.column_config.NumberColumn("RVOL", format="%.2fx"),
                        },
                    )



# ===========================================================================
# TAB 4: SYNC, CACHE & ALERTS
# ===========================================================================
with tab_cfg:
    col_l, col_r = st.columns(2)

    with col_l:
        with st.container(border=True):
            st.subheader("Data Cache & Auto IPO Sync")
            stats = get_cache_stats()
            with st.container(horizontal=True):
                st.metric("Cached Stocks", stats["cached_stocks"], border=True)
                st.metric("Cached Indices", stats["cached_indices"], border=True)
                st.metric("Cache Size", f"{stats['cache_size_mb']} MB", border=True)
            st.caption(f"Last Cache Sync: {stats['last_updated']}")

            if st.button("Sync NSE EQUITY_L (New IPOs) & All Indices Catalog", icon=":material/sync:"):
                with st.spinner("Syncing NSE master lists..."):
                    master_df = fetch_equity_master(force_refresh=True)
                    idx_df = fetch_all_nse_indices_catalog(force_refresh=True)
                st.success(f"Synced {len(master_df)} NSE equities and {len(idx_df)} NSE indices.")

            recent_ipos = get_recent_ipos(days=365, force_refresh=False)
            if not recent_ipos.empty:
                with st.expander(f"Newly Listed NSE IPOs (Last 365 Days): {len(recent_ipos)}"):
                    st.dataframe(recent_ipos[["symbol", "company_name", "listing_date", "series"]], hide_index=True)

        with st.container(border=True):
            st.subheader("Custom Watchlist & Manual Index CSV Fallback")
            wl_text = st.text_area(
                "Custom Watchlist Symbols (comma or newline separated, without .NS)",
                value=", ".join(load_watchlist()),
                height=100,
            )
            if st.button("Save Custom Watchlist", icon=":material/bookmark:"):
                raw_syms = [s.strip() for s in wl_text.replace("\n", ",").split(",") if s.strip()]
                saved_wl = save_watchlist(raw_syms)
                st.success(f"Saved {len(saved_wl)} symbols to Custom Watchlist.")

            st.divider()
            csv_idx_name = st.text_input("Target Index Name for CSV Override", value="NIFTY INDIA DIGITAL")
            uploaded = st.file_uploader("Upload Official NiftyIndices Constituent CSV (Fallback)", type=["csv"])
            if uploaded is not None:
                try:
                    parsed = save_custom_constituent_csv(csv_idx_name, uploaded.getvalue())
                    st.success(f"Saved {len(parsed)} symbols for {csv_idx_name}.")
                except Exception as exc:
                    st.error(str(exc))

    with col_r:
        with st.container(border=True):
            st.subheader("Telegram Bot & Email Alert Settings")
            s = load_alert_settings()
            st.session_state["alert_settings"] = s
            with st.form("alert_settings_form"):
                st.markdown("**Alert Filters**")
                min_conv = st.slider("Minimum Conviction Score for Dispatch", 0, 100, int(s.get("min_conviction", 60)), 5)
                inc_live = st.checkbox("Include Mid-Week LIVE WATCH Alerts", value=bool(s.get("include_live_watch", True)))
                inc_pb = st.checkbox("Include Violent Profit-Booking Alerts", value=bool(s.get("include_profit_booking", True)))

                st.divider()
                st.markdown("**Telegram Bot**")
                tg_en = st.checkbox("Enable Telegram Alerts", value=bool(s.get("telegram_enabled", False)))
                tg_token = st.text_input("Telegram Bot Token", value=s.get("telegram_bot_token", ""), type="password")
                tg_chat = st.text_input("Telegram Chat ID", value=s.get("telegram_chat_id", ""))

                st.divider()
                st.markdown("**SMTP Email Digest**")
                em_en = st.checkbox("Enable Email Alerts", value=bool(s.get("email_enabled", False)))
                smtp_host = st.text_input("SMTP Host", value=s.get("smtp_host", "smtp.gmail.com"))
                smtp_port = st.number_input("SMTP Port", value=int(s.get("smtp_port", 587)), min_value=1, max_value=65535)
                smtp_user = st.text_input("SMTP Username / Sender Email", value=s.get("smtp_user", ""))
                smtp_pass = st.text_input("SMTP App Password", value=s.get("smtp_password", ""), type="password")
                email_to = st.text_input("Recipient Email", value=s.get("email_to", ""))

                st.divider()
                st.markdown("**GitHub Private-Repo Cloud Sync (Free Streamlit Cloud Persistence)**")
                gh_repo = st.text_input(
                    "GitHub Repo (owner/repo)",
                    value=s.get("github_sync_repo", ""),
                    placeholder="e.g. myuser/triple-ema-scanner",
                )
                gh_branch = st.text_input("GitHub Branch", value=s.get("github_sync_branch", "main"))
                gh_token = st.text_input(
                    "GitHub Fine-Grained PAT (Contents: Read & Write)",
                    value=s.get("github_sync_token", ""),
                    type="password",
                )

                saved_btn = st.form_submit_button("Save Alert Settings", type="primary", icon=":material/save:")
                if saved_btn:
                    updated = {
                        "min_conviction": min_conv,
                        "include_live_watch": inc_live,
                        "include_profit_booking": inc_pb,
                        "telegram_enabled": tg_en,
                        "telegram_bot_token": tg_token,
                        "telegram_chat_id": tg_chat,
                        "email_enabled": em_en,
                        "smtp_host": smtp_host,
                        "smtp_port": int(smtp_port),
                        "smtp_user": smtp_user,
                        "smtp_password": smtp_pass,
                        "email_to": email_to,
                        "github_sync_repo": gh_repo.strip(),
                        "github_sync_branch": gh_branch.strip() or "main",
                        "github_sync_token": gh_token.strip(),
                    }
                    save_alert_settings(updated)
                    st.session_state["alert_settings"] = updated
                    st.success("Alert & Cloud Sync settings saved locally. Click **Push GitHub Sync** or **Pull GitHub Sync** below to test.")

            # Test Buttons
            sample_alert = [
                {
                    "symbol": "TEST_RELIANCE",
                    "name": "Test Alert",
                    "conviction_score": 88,
                    "verdict": "CONFIRMED BUY",
                    "signal_status": "CONFIRMED",
                    "radar": "EMA_ZONE",
                    "ema_hit": "50W",
                    "close": 1450.0,
                    "ema_value": 1442.0,
                    "dist_pct": 0.55,
                    "rsi_14": 39.4,
                    "rvol": 1.38,
                    "last_3_win_rate": 100.0,
                    "last_3_avg_mfe": 24.5,
                    "last_3_avg_mae": -3.8,
                    "invalidation_px": 1391.5,
                    "target_px": 1680.0,
                    "rr_ratio": 3.9,
                    "profit_guidance": "Test profit guidance.",
                    "conclusion_1_summary": "T-1: RISE +24.5% (MAE -3.8%, -19.0% back to EMA)",
                }
            ]
            st.markdown("**Test Dispatch & Manual GitHub Sync**")
            with st.container(horizontal=True):
                if st.button("Send Test Telegram", icon=":material/send:"):
                    ok, msg = send_telegram_alerts("TEST", sample_alert, st.session_state["alert_settings"])
                    st.success(msg) if ok else st.error(msg)
                if st.button("Send Test Email", icon=":material/mail:"):
                    ok, msg = send_email_alerts("TEST", sample_alert, st.session_state["alert_settings"])
                    st.success(msg) if ok else st.error(msg)
            with st.container(horizontal=True):
                if st.button("Pull GitHub Sync", icon=":material/cloud_download:"):
                    ok, msg = sync_all_from_github()
                    st.session_state["gh_last_sync_status"] = (ok, msg)
                    st.success(msg) if ok else st.error(msg)
                if st.button("Push GitHub Sync", type="primary", icon=":material/cloud_upload:"):
                    ok, msg = push_all_to_github()
                    st.session_state["gh_last_sync_status"] = (ok, msg)
                    st.success(msg) if ok else st.error(msg)
