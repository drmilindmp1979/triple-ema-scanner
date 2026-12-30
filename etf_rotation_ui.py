"""Streamlit UI for the audited ETF Rotation Playbook (All-32 · MTM Pool / 4 · Ride 50W EMA).
Designed so the user never has to memorize any rule — every entry, sizing, trailing SL,
charge, FY tax, and XIRR step is guided directly inside the app.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from alerts import load_alert_settings
from chart_tools import PLOTLY_PRO_CONFIG, apply_chart_overlays, render_chart_tools_bar
from cloud_sync import is_github_sync_enabled, push_all_to_github, sync_all_from_github
from config import ETF_DISPLAY_TO_PROXY, ETF_ROTATION_WATCHLIST, ETF_SECTOR_GROUP_MAP
from episode_engine import find_touch_episodes
from etf_rotation import (
    ARM_50W_PCT,
    CAT_SL_PCT,
    EtfPortfolioCorruptedError,
    IDLE_ETF,
    MIN_PARTIAL_RATIO,
    ZONE_PCT,
    allocate_etf_slots,
    calc_etf_side_charges,
    close_etf_position,
    compute_etf_portfolio_metrics,
    delete_etf_position,
    evaluate_etf_position,
    fetch_etf_weekly_chart_df,
    fetch_latest_etf_price,
    fy_label,
    import_index_history_csv,
    load_etf_portfolio,
    mark_etf_armed_50w,
    record_etf_buy,
    record_etf_deposit_or_withdrawal,
    record_etf_tax_payment,
    scan_etf_rotation_watchlist,
    send_etf_rotation_telegram_alerts,
    update_etf_settings,
)


def _build_etf_3panel_chart(
    title: str,
    weekly_df: pd.DataFrame,
    selected_ema: int = 100,
    zone_pct: float = ZONE_PCT,
    pos_levels: dict[str, Any] | None = None,
    lookback_bars: int = 260,
) -> go.Figure:
    """3-row dark TradingView-style Plotly chart: Price+50W/100W/200W EMAs+±2% Band, 14W RSI, Volume/Turnover."""
    plot_df = weekly_df.tail(lookback_bars).copy()
    dates = plot_df.index

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.58, 0.21, 0.21],
        subplot_titles=(
            f"{title} — Weekly Price & 50W / 100W / 200W EMAs (±{zone_pct:.1f}% Band around {selected_ema}W)",
            "14-Week Wilder RSI (Entry Cap ≤ 60)",
            "Weekly Volume / Turnover vs. 20W SMA",
        ),
    )

    # Row 1: Candlesticks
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

    # ±2% Band around selected EMA
    ema_col = f"EMA_{selected_ema}"
    if ema_col in plot_df.columns and plot_df[ema_col].notna().any():
        upper_b = plot_df[ema_col] * (1.0 + zone_pct / 100.0)
        lower_b = plot_df[ema_col] * (1.0 - zone_pct / 100.0)
        fig.add_trace(go.Scatter(x=dates, y=upper_b, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(
            go.Scatter(
                x=dates, y=lower_b, mode="lines", line={"width": 0},
                fill="tonexty", fillcolor="rgba(96, 165, 250, 0.14)",
                name=f"±{zone_pct:.1f}% Zone ({selected_ema}W)", hoverinfo="skip",
            ),
            row=1, col=1,
        )

    ema_colors = {50: "#22C55E", 100: "#3B82F6", 200: "#EF4444"}
    for p in (50, 100, 200):
        col = f"EMA_{p}"
        if col in plot_df.columns and plot_df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=dates, y=plot_df[col], mode="lines", name=f"{p}W EMA",
                    line={"color": ema_colors[p], "width": 2.4 if p == selected_ema else 1.6},
                ),
                row=1, col=1,
            )

    # Past touch pins (last 5 completed episodes on selected EMA)
    if ema_col in weekly_df.columns and weekly_df[ema_col].notna().any():
        eps = find_touch_episodes(weekly_df, ema_period=selected_ema, zone_pct=zone_pct, min_swing_away_pct=10.0).get("completed_episodes") or []
        vis_start = dates.min().strftime("%Y-%m-%d")
        px_l, py_l, pt_l, ph_l = [], [], [], []
        for ep in eps[-5:]:
            if ep.touch_date >= vis_start:
                ts = pd.Timestamp(ep.touch_date)
                lo_y = float(plot_df.loc[ts, "Low"]) * 0.97 if ts in plot_df.index else ep.touch_close * 0.97
                gl = f"+{ep.mfe_pct:.0f}%" if ep.mfe_pct >= 10 else f"{ep.mae_pct:.0f}%"
                px_l.append(ts); py_l.append(lo_y)
                pt_l.append(f"{ts.strftime('%b %y')} ({gl})")
                ph_l.append(
                    f"<b>Touch: {ts.strftime('%d %b %Y')}</b><br>Close: {ep.touch_close:,.2f} (EMA {ep.ema_at_touch:,.2f})<br>"
                    f"Max Rebound: {ep.mfe_pct:+.1f}% | Dip: {ep.mae_pct:+.1f}% | RSI: {ep.rsi_at_touch}"
                )
        if px_l:
            fig.add_trace(
                go.Scatter(
                    x=px_l, y=py_l, mode="markers+text", text=pt_l, textposition="bottom center",
                    textfont={"color": "#FBBF24", "size": 10}, hovertext=ph_l, hoverinfo="text",
                    marker={"size": 11, "color": "#FBBF24", "symbol": "triangle-up"},
                    name="Past EMA Touches",
                ),
                row=1, col=1,
            )

    # Active trade overlay lines (Entry, +15% Arm, -25% SL)
    if pos_levels:
        if pos_levels.get("entry_px"):
            fig.add_hline(y=float(pos_levels["entry_px"]), line_dash="dot", line_color="#38BDF8",
                          annotation_text=f"Entry: {float(pos_levels['entry_px']):,.2f}", annotation_position="top left", row=1, col=1)
        if pos_levels.get("arm_px") and not pos_levels.get("armed"):
            fig.add_hline(y=float(pos_levels["arm_px"]), line_dash="dash", line_color="#22C55E",
                          annotation_text=f"+15% Arm 50W: {float(pos_levels['arm_px']):,.2f}", annotation_position="top right", row=1, col=1)
        if pos_levels.get("sl_px") and not pos_levels.get("armed"):
            fig.add_hline(y=float(pos_levels["sl_px"]), line_dash="dash", line_color="#EF4444",
                          annotation_text=f"-25% Fri-Close SL: {float(pos_levels['sl_px']):,.2f}", annotation_position="bottom right", row=1, col=1)

    # Row 2: 14W Wilder RSI
    if "RSI_14" in plot_df.columns:
        fig.add_trace(
            go.Scatter(x=dates, y=plot_df["RSI_14"], mode="lines", name="14W RSI", line={"color": "#38BDF8", "width": 1.8}),
            row=2, col=1,
        )
        fig.add_hline(y=60, line_dash="dash", line_color="#FBBF24", annotation_text="Entry ≤60", annotation_position="top right", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#34D399", row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="#F87171", row=2, col=1)
        fig.update_yaxes(range=[10, 95], row=2, col=1)

    # Row 3: Volume / Turnover vs 20W SMA
    vol_col = "Turnover" if ("Turnover" in plot_df.columns and (plot_df["Turnover"] > 0).sum() >= max(5, len(plot_df) // 3)) else "Volume"
    if vol_col in plot_df.columns:
        vol_vals = pd.to_numeric(plot_df[vol_col], errors="coerce").fillna(0.0)
        bar_colors = ["#34D399" if c >= o else "#F87171" for o, c in zip(plot_df["Open"], plot_df["Close"])]
        fig.add_trace(
            go.Bar(x=dates, y=vol_vals, name=f"Weekly {vol_col}", marker_color=bar_colors, opacity=0.75),
            row=3, col=1,
        )
        if "Vol_SMA_20" in plot_df.columns and plot_df["Vol_SMA_20"].notna().any():
            fig.add_trace(
                go.Scatter(x=dates, y=plot_df["Vol_SMA_20"], mode="lines", name="20W Avg", line={"color": "#FBBF24", "width": 1.4}),
                row=3, col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        dragmode="pan",
        height=760,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    return fig


@st.cache_data(ttl=300, show_spinner=False)
def _cached_etf_price(ticker: str) -> float | None:
    return fetch_latest_etf_price(ticker)


def _get_live_niftybees_px(scan_wmap: dict[str, pd.DataFrame], fallback: float = 270.0) -> float:
    cached = st.session_state.get("etf_rot_nb_px")
    if cached and float(cached) > 0:
        return float(cached)
    px = _cached_etf_price(IDLE_ETF)
    if px and px > 0:
        st.session_state["etf_rot_nb_px"] = float(px)
        return float(px)
    # Fallback to last lot buy price if offline
    try:
        lots = load_etf_portfolio().get("niftybees_lots", [])
        if lots:
            return float(lots[-1].get("buy_price") or fallback)
    except Exception:
        pass
    return fallback


def render_etf_rotation_tab() -> None:
    st.subheader("ETF Rotation Playbook — All-32 · MTM Pool ÷ 4 · Ride 50W EMA")

    # Strict Rules Card — always visible so user never has to remember anything
    with st.container(border=True):
        st.markdown(
            "**Strict Locked Rules (Audited 10Y · Zerodha HUF: `15.04%` Post-Tax XIRR · `15.79%` Pre-Tax · `82.1%` Win Rate · `DIFF = ₹0.00`)**"
        )
        c_r1, c_r2, c_r3 = st.columns(3)
        with c_r1:
            st.markdown(
                "**1. Entry (INDEX VALUE ONLY · Fri Close → Mon Open)**\n"
                "- Alerts run strictly on **NSE Index OHLC**, **NOT** ETF prices\n"
                "- `BULLISH_STACK`: `50W > 100W > 200W` (`≥200W` history)\n"
                "- **Touch `100W` or `200W` EMA** (`±2%` close or wick dip)\n"
                "- Touched EMA **6W slope > 0%** · `RSI 14 ≤ 60` · Not `VALUE TRAP`\n"
                "- *(No green-candle gate · NO mid-week blind GTT buys!)*"
            )
        with c_r2:
            st.markdown(
                "**2. Sizing (MTM `Pool ÷ 4` Formula)**\n"
                "- `Next Lot = (NIFTYBEES + Open ETFs) ÷ 4` *(nearest ₹1,000)*\n"
                "- **Lump-sum per slot** *(no 2-tranche averaging)*\n"
                "- **Max 1 open ETF per Sector Group**\n"
                "- Free cash `≥40%` of lot → partial buy; `<40%` → skip\n"
                "- **ETF ticker is only for execution, MTM, XIRR, tax & charges**"
            )
        with c_r3:
            st.markdown(
                "**3. Exit (INDEX VALUE ONLY · Fri Close)**\n"
                f"- **Phase 1 (Before Index `+{ARM_50W_PCT:.0f}%`):** Exit **ONLY** if **Index** Fri Close `< -{CAT_SL_PCT:.0f}%` SL\n"
                f"- **Arming (Index `+{ARM_50W_PCT:.0f}%` Weekly High):** **SELL 0%!** Click *Mark 50W EMA Armed*\n"
                "- **Phase 2 (After Armed):** Ride **100%** until **Index** Fri Close `< Index 50W EMA`\n"
                f"- On Exit → Sell Monday iNAV limit → rotate into `{IDLE_ETF}`"
            )

    # Load portfolio safely
    try:
        pf = load_etf_portfolio()
    except EtfPortfolioCorruptedError as exc:
        st.error(f"Could not read `data/etf_portfolio.json`: {exc}")
        return

    settings = pf["settings"]
    scan_res = st.session_state.get("etf_rot_scan_result")
    wmap: dict[str, pd.DataFrame] = (scan_res or {}).get("weekly_map") or {}
    nb_px = _get_live_niftybees_px(wmap)

    # Evaluate open positions
    open_pos_raw = [p for p in pf.get("positions", []) if p.get("status") == "OPEN"]
    etf_px_cache: dict[str, float] = st.session_state.setdefault("etf_rot_px_cache", {})
    eval_open = [
        evaluate_etf_position(
            p,
            wmap.get(str(p.get("index_name", "")).upper()),
            etf_px_cache.get(str(p.get("etf_ticker", "")).upper()),
        )
        for p in open_pos_raw
    ]

    metrics = compute_etf_portfolio_metrics(
        pf,
        niftybees_live_px=nb_px,
        evaluated_open_positions=eval_open,
    )

    # Action bar: Scan + Refresh NIFTYBEES + Telegram + GitHub Sync
    with st.container(horizontal=True, vertical_alignment="center"):
        run_scan = st.button("Scan All 32 ETF Indices", type="primary", icon=":material/radar:", key="etf_rot_scan_btn")
        refresh_px = st.button("Refresh ETF Prices", icon=":material/refresh:", key="etf_rot_px_btn")
        send_tg = st.button("Send ETF Alerts to Telegram", icon=":material/send:", key="etf_rot_tg_btn")
        force_ref = st.checkbox("Force NSE Refresh", value=False, key="etf_rot_force_ref")
        if is_github_sync_enabled():
            if st.button("Pull GH", key="etf_gh_pull", icon=":material/cloud_download:"):
                ok, msg = sync_all_from_github()
                st.toast(("✅ " if ok else "⚠️ ") + msg)
                st.rerun()
            if st.button("Push GH", key="etf_gh_push", icon=":material/cloud_upload:"):
                ok, msg = push_all_to_github()
                st.toast(("✅ " if ok else "⚠️ ") + msg)
                st.rerun()
        if scan_res:
            st.caption(f"Last scan: {scan_res.get('scanned_at')} · {scan_res.get('ready_count', 0)} active / {scan_res.get('maturing_count', 0)} maturing")

    if send_tg:
        if not scan_res:
            st.warning("Click **Scan All 32 ETF Indices** first so latest Index closes & 50W EMAs are loaded before sending to Telegram.")
        else:
            tg_settings = load_alert_settings()
            with st.spinner("Sending ETF Rotation alerts to Telegram..."):
                ok_tg, msg_tg = send_etf_rotation_telegram_alerts(
                    scan_res,
                    eval_open,
                    metrics,
                    tg_settings,
                    max_inav_spread_pct=float(settings.get("max_inav_spread_pct", 0.25)),
                )
            if ok_tg:
                st.success(msg_tg)
            else:
                st.error(msg_tg)

    if refresh_px:
        with st.spinner("Fetching latest NSE ETF closes..."):
            new_nb = fetch_latest_etf_price(IDLE_ETF)
            if new_nb:
                st.session_state["etf_rot_nb_px"] = new_nb
            for p in open_pos_raw:
                tk = str(p.get("etf_ticker", "")).upper()
                px_l = fetch_latest_etf_price(tk)
                if px_l:
                    etf_px_cache[tk] = px_l
        st.rerun()

    if run_scan:
        prog = st.progress(0, text="Scanning all 32 ETF indices...")
        def _cb(done: int, total: int, nm: str) -> None:
            prog.progress(min(1.0, done / max(total, 1)), text=f"Scanning {nm} ({done}/{total})...")
        res = scan_etf_rotation_watchlist(force_refresh=force_ref, progress_cb=_cb)
        prog.empty()
        st.session_state["etf_rot_scan_result"] = res
        new_nb = fetch_latest_etf_price(IDLE_ETF)
        if new_nb:
            st.session_state["etf_rot_nb_px"] = new_nb
        for p in open_pos_raw:
            tk = str(p.get("etf_ticker", "")).upper()
            px_l = fetch_latest_etf_price(tk)
            if px_l:
                etf_px_cache[tk] = px_l
        st.rerun()

    # Built-in Portfolio Live KPI Strip (always visible)
    if metrics["tax_debt_inr"] > 0:
        st.warning(
            f"**FY Tax Reserve Alert:** Est. unpaid tax balance = **₹{metrics['tax_debt_inr']:,.0f}** "
            f"(Total due ₹{metrics['tax_due_total_inr']:,.0f} − Paid ₹{metrics['tax_paid_total_inr']:,.0f}). "
            f"This amount is automatically **held back** from new slot sizing so you never miss tax cash!"
        )

    with st.container(border=True):
        with st.container(horizontal=True):
            st.metric(
                "Total Live Pool (MTM)",
                f"₹{metrics['total_pool_inr']:,.0f}",
                f"Invested ₹{metrics['net_invested_inr']:,.0f} ({metrics['abs_ret_pct']:+.2f}%)",
                border=True,
            )
            st.metric(
                f"Next New Lot (Pool ÷ {metrics['divisor']})",
                f"₹{metrics['next_lot_inr']:,.0f}",
                f"(NB ₹{metrics['niftybees_mtm_inr']:,.0f} + Open ₹{metrics['open_etf_mtm_inr']:,.0f}) ÷ {metrics['divisor']}",
                border=True,
            )
            st.metric(
                f"Idle {IDLE_ETF}",
                f"₹{metrics['niftybees_mtm_inr']:,.0f}",
                f"{metrics['full_slots_free']} full slot(s)" + (" + 1 partial" if metrics["partial_slot_ok"] else ""),
                border=True,
            )
            st.metric(
                "Portfolio XIRR (Pre / Post-Tax)",
                f"{metrics['xirr_post_pct']:.2f}%",
                f"Pre-tax {metrics['xirr_pre_pct']:.2f}%",
                border=True,
            )
            st.metric(
                "Brokerage & Charges",
                f"₹{metrics['total_charges_inr']:,.0f}",
                f"Brok ₹{metrics['total_brokerage_inr']:,.0f}",
                border=True,
            )
            st.metric(
                "Est. Tax Due / Paid",
                f"₹{metrics['tax_due_total_inr']:,.0f}",
                f"Paid ₹{metrics['tax_paid_total_inr']:,.0f} · Unr ₹{metrics['est_unr_tax_inr']:,.0f}",
                border=True,
            )
        st.caption(
            f"**Formula:** `Next New Lot = (NIFTYBEES ₹{metrics['niftybees_mtm_inr']:,.0f} + Open ETFs ₹{metrics['open_etf_mtm_inr']:,.0f}) ÷ {metrics['divisor']} = ₹{metrics['next_lot_inr']:,.0f}` "
            f"(rounded to ₹1,000) · **Held Sector Groups:** {', '.join(f'{g} ({t})' for g, t in sorted(metrics['held_groups'].items())) or 'None'} · "
            f"**Closed Win Rate:** {metrics['closed_win_pct']:.1f}% ({metrics['closed_count']} closed)"
        )

    _etf_open_lbl = f"My Open ETF Trades ({len(eval_open)})"
    _etf_nav_opts = [
        "Live Signals & Buy Guidance (32)",
        "EMA · Volume · RSI Chart",
        "My Open ETF Trades",
        "Portfolio, XIRR, Tax & Brokerage",
    ]
    _pending_sub = st.session_state.pop("_etf_pending_subtab", None)
    if _pending_sub in _etf_nav_opts:
        st.session_state["etf_rot_subtab"] = _pending_sub
    _pending_idx = st.session_state.pop("_etf_pending_chart_idx", None)
    if _pending_idx:
        st.session_state["etf_chart_selected_idx"] = _pending_idx
        st.session_state["etf_chart_idx_sel"] = _pending_idx
    if st.session_state.get("etf_rot_subtab") not in _etf_nav_opts:
        st.session_state["etf_rot_subtab"] = _etf_nav_opts[0]
    _etf_subtab = st.segmented_control(
        "ETF Rotation View",
        options=_etf_nav_opts,
        format_func=lambda x: _etf_open_lbl if x == "My Open ETF Trades" else x,
        key="etf_rot_subtab",
        label_visibility="collapsed",
        width="stretch",
    ) or _etf_nav_opts[0]

    # -----------------------------------------------------------------------
    # SUB-TAB 1: LIVE SIGNALS & BUY GUIDANCE
    # -----------------------------------------------------------------------
    if _etf_subtab == "Live Signals & Buy Guidance (32)":
        if not scan_res:
            st.info("Click **Scan All 32 ETF Indices** above to run the strict Friday-close check and see exact buy/skip rupee guidance.")
        else:
            alloc_rows = allocate_etf_slots(scan_res["rows"], metrics)
            buy_rows = [r for r in alloc_rows if r["signal_state"] == "BUY NOW"]

            if buy_rows:
                st.markdown(f"### ✅ {len(buy_rows)} Qualified `BUY NOW` Signal(s)")
                for r in buy_rows:
                    rec_amt = float(r.get("recommended_inr") or 0.0)
                    with st.container(border=True):
                        c_l, c_r = st.columns([4, 1.6], vertical_alignment="center")
                        with c_l:
                            st.markdown(
                                f"#### {r['index_name']} → **`{r['suggested_etf']}`** · `{r['ema_hit']}W EMA` "
                                f":green-badge[BUY NOW] :blue-badge[{r['sector_group']}]"
                            )
                            if rec_amt > 0:
                                st.success(f"**Action:** {r['slot_action']} — Place limit order **Monday morning** within `≤ {settings.get('max_inav_spread_pct', 0.25)}%` of live iNAV.")
                            else:
                                st.warning(f"**Action:** {r['slot_action']}")
                            st.caption(
                                f"{r['checks']} | Index Close: `{r['close']:,.2f}` ({r['dist_pct']:+.2f}% vs {r['ema_hit']}W) | "
                                f"50W EMA: `{r['ema_50']:,.2f}` | RSI: `{r['rsi_14']}` | RS: `{r['rs_label']}` | "
                                f"**+15% Arm:** `{r['close']*1.15:,.2f}` | **-25% Fri-Close SL:** `< {r['close']*0.75:,.2f}`"
                            )
                        with c_r:
                            if st.button("Chart", key=f"eb_ch_{r['index_name']}", icon=":material/candlestick_chart:", width="stretch"):
                                st.session_state["_etf_pending_chart_idx"] = r["index_name"]
                                st.session_state["_etf_pending_subtab"] = "EMA · Volume · RSI Chart"
                                st.rerun()
                            with st.popover("Log This Buy", icon=":material/add_shopping_cart:", width="stretch"):
                                def_tk = str(r["suggested_etf"])
                                live_def_px = etf_px_cache.get(def_tk) or fetch_latest_etf_price(def_tk) or 100.0
                                etf_px_cache[def_tk] = live_def_px
                                buy_tk = st.text_input("Actual ETF Ticker", value=def_tk, key=f"eb_tk_{r['index_name']}").strip().upper()
                                buy_px = st.number_input("ETF Buy Price (₹)", min_value=0.01, value=float(live_def_px), step=0.1, key=f"eb_px_{r['index_name']}")
                                def_cap = rec_amt if rec_amt > 0 else float(metrics["next_lot_inr"] or 250000.0)
                                def_qty = max(1, int(def_cap // max(buy_px, 0.01)))
                                buy_qty = st.number_input("ETF Quantity", min_value=1, value=def_qty, step=1, key=f"eb_q_{r['index_name']}")
                                buy_dt = st.date_input("Buy Date", value=date.today(), key=f"eb_dt_{r['index_name']}")
                                fund_nb = st.checkbox(f"Auto-sell {IDLE_ETF} FIFO to fund", value=True, key=f"eb_fnb_{r['index_name']}")
                                nb_fill_px = st.number_input(f"{IDLE_ETF} Price (₹)", min_value=0.01, value=float(nb_px), step=0.1, key=f"eb_nbp_{r['index_name']}")
                                est_val = buy_px * buy_qty
                                est_chg = calc_etf_side_charges(
                                    est_val, "BUY",
                                    brokerage_flat=float(settings.get("brokerage_flat_per_order", 20.0)),
                                    brokerage_pct=float(settings.get("brokerage_pct", 0.1)),
                                    brokerage_is_lower_of=bool(settings.get("brokerage_is_lower_of", True)),
                                    dp_charge_on_sell=float(settings.get("dp_charge_on_sell", 15.34)),
                                    is_equity_etf=bool(settings.get("is_equity_etf", True)),
                                )
                                st.caption(f"Est. Value: **₹{est_val:,.0f}** | Buy Charges: **₹{est_chg['total']:,.2f}** (Brok ₹{est_chg['brokerage']:.2f}, Stamp ₹{est_chg['stamp']:.2f})")
                                if st.button("Confirm Buy", type="primary", key=f"eb_go_{r['index_name']}"):
                                    record_etf_buy(
                                        index_name=r["index_name"],
                                        etf_ticker=buy_tk,
                                        buy_price=float(buy_px),
                                        qty=float(buy_qty),
                                        index_entry_px=float(r["close"]),
                                        ema_period=int(r["ema_hit"] or 100),
                                        buy_date=buy_dt.isoformat(),
                                        fund_from_niftybees=bool(fund_nb),
                                        niftybees_px=float(nb_fill_px),
                                    )
                                    st.success(f"Logged {buy_qty} × {buy_tk} @ ₹{buy_px:,.2f}!")
                                    st.rerun()
            else:
                st.info("No `BUY NOW` signals on the latest completed Friday close. Stay parked in **`NIFTYBEES`** and check again next Friday.")

            flt = st.segmented_control(
                "Filter Watchlist (32)",
                options=["ALL", "BUY NOW", "BLOCKED", "NEAR ZONE", "WAIT", "MATURING (<200W)"],
                default="ALL",
                key="etf_rot_filter",
            )
            disp_rows = [r for r in alloc_rows if (flt == "ALL" or r["signal_state"] == flt)]
            if disp_rows:
                df_disp = pd.DataFrame([
                    {
                        "Status": r["signal_state"],
                        "Index": r["index_name"],
                        "ETF Proxy": r["suggested_etf"],
                        "Group": r["sector_group"],
                        "Wks": r.get("weeks", 0),
                        "Close": r.get("close"),
                        "EMA": f"{r['ema_hit']}W" if r.get("ema_hit") else "—",
                        "Dist%": r.get("dist_pct"),
                        "50W EMA": r.get("ema_50"),
                        "RSI": r.get("rsi_14"),
                        "RS": r.get("rs_label"),
                        "Rule Checklist": r.get("checks", ""),
                        "Action / Reason": r["slot_action"] if r["signal_state"] == "BUY NOW" else r.get("reasons", ""),
                    }
                    for r in disp_rows
                ])
                st.dataframe(df_disp, hide_index=True, width="stretch")

        with st.expander("Unlock Full 200W EMA for Newer Thematic Indices (Upload CSV from niftyindices.com / TradingView)", icon=":material/upload_file:"):
            st.caption(
                "NSE's free public API only serves history from each index's live launch date (`Nov 2024` / `Dec 2024` / `Nov 2025`), "
                "whereas Kite/TradingView show licensed backfilled history. "
                "Download the historical CSV once from `niftyindices.com/reports/historical-data` (or TradingView chart export) "
                "for `DEFENCE`, `CAPITAL MKT`, `TOURISM`, `INTERNET`, or `NEW CONSUMP` and drop it here to unlock full **200W EMA** permanently."
            )
            idx_opts_up = [d for d, n, _, _, _ in ETF_ROTATION_WATCHLIST if not n.startswith("ETF:")]
            up_idx = st.selectbox("Target Index", options=idx_opts_up, index=idx_opts_up.index("NIFTY IND DEFENCE") if "NIFTY IND DEFENCE" in idx_opts_up else 0, key="etf_csv_idx")
            up_file = st.file_uploader("Upload Historical OHLC CSV", type=["csv"], key="etf_csv_file")
            if up_file is not None and st.button("Import & Merge History", type="primary", key="etf_csv_go"):
                try:
                    nrows, d1, d2 = import_index_history_csv(up_idx, up_file.getvalue())
                    st.success(f"Merged **{up_idx}** → **{nrows}** daily rows (`{d1}` to `{d2}`). Click **Scan All 32 ETF Indices** to refresh 200W EMA!")
                except Exception as exc:
                    st.error(f"CSV import failed: {exc}")

    # -----------------------------------------------------------------------
    # SUB-TAB 2: INTERACTIVE WEEKLY CHART (50W/100W/200W EMA + VOLUME + RSI)
    # -----------------------------------------------------------------------
    elif _etf_subtab == "EMA · Volume · RSI Chart":
        idx_names_all = [d for d, _, _, _, _ in ETF_ROTATION_WATCHLIST]
        default_sel = st.session_state.get("etf_chart_selected_idx", "NIFTY AUTO")
        if default_sel not in idx_names_all:
            default_sel = idx_names_all[0]

        c_ch1, c_ch2, c_ch3, c_ch4 = st.columns([2.2, 1.5, 1.0, 1.0], vertical_alignment="bottom")
        with c_ch1:
            sel_idx = st.selectbox("Select Watchlist Index", options=idx_names_all, index=idx_names_all.index(default_sel), key="etf_chart_idx_sel")
            st.session_state["etf_chart_selected_idx"] = sel_idx
        with c_ch2:
            proxy_tk = ETF_DISPLAY_TO_PROXY.get(sel_idx, "")
            ch_src = st.segmented_control(
                "Chart Source",
                options=["Index (Signals)", f"ETF ({proxy_tk})"],
                default="Index (Signals)",
                key="etf_chart_source_tog",
            )
        with c_ch3:
            sel_ema = st.selectbox("Highlight EMA", options=[50, 100, 200], index=1, key="etf_chart_ema_sel")
        with c_ch4:
            lb_yrs = st.selectbox("History", options=["3Y", "5Y", "10Y", "Max"], index=1, key="etf_chart_lb_sel")
        lb_bars = {"3Y": 156, "5Y": 260, "10Y": 520, "Max": 2000}[lb_yrs]

        chart_df = pd.DataFrame()
        chart_title = sel_idx
        if ch_src and ch_src.startswith("ETF") and proxy_tk:
            etf_df_key = f"etf_wdf_{proxy_tk}"
            if etf_df_key not in st.session_state:
                with st.spinner(f"Loading weekly OHLC, EMAs, Volume & RSI for {proxy_tk}.NS..."):
                    edf, _ = fetch_etf_weekly_chart_df(proxy_tk, years=10)
                    st.session_state[etf_df_key] = edf
            chart_df = st.session_state.get(etf_df_key, pd.DataFrame())
            chart_title = f"{proxy_tk} (Actual ETF)"
        else:
            if sel_idx in wmap:
                chart_df = wmap[sel_idx]
            else:
                st.info(f"Click **Scan All 32 ETF Indices** above to load `{sel_idx}` weekly data — or switch to **ETF ({proxy_tk})** to view live ETF Volume & RSI immediately.")

        if not chart_df.empty:
            # Show open position overlay lines if user holds this index
            open_match = next((p for p in eval_open if str(p.get("index_name", "")).upper() == sel_idx.upper()), None)
            pos_lvls = None
            if open_match:
                if ch_src and ch_src.startswith("ETF"):
                    pos_lvls = {"entry_px": open_match["buy_price"], "arm_px": open_match["arm_target_etf"], "sl_px": open_match["cat_sl_etf"], "armed": bool(open_match.get("armed_50w"))}
                else:
                    pos_lvls = {"entry_px": open_match["index_entry_px"], "arm_px": open_match["arm_target_idx"], "sl_px": open_match["cat_sl_idx"], "armed": bool(open_match.get("armed_50w"))}

            last_r = chart_df.iloc[-1]
            with st.container(horizontal=True):
                st.metric("Last Close", f"{float(last_r['Close']):,.2f}", f"{len(chart_df)} wks", border=True)
                for p_m in (50, 100, 200):
                    ev_m = last_r.get(f"EMA_{p_m}")
                    dv_m = last_r.get(f"Dist_{p_m}_Pct")
                    st.metric(
                        f"{p_m}W EMA",
                        f"{float(ev_m):,.2f}" if pd.notna(ev_m) else "Pending",
                        f"{float(dv_m):+.2f}%" if pd.notna(dv_m) else f"{len(chart_df)}/{p_m}W",
                        border=True,
                    )
                rsi_m = last_r.get("RSI_14")
                rvol_m = last_r.get("RVOL_Adj")
                st.metric("14W RSI", f"{float(rsi_m):.1f}" if pd.notna(rsi_m) else "N/A", "Cap ≤ 60", border=True)
                st.metric("Pace RVOL", f"{float(rvol_m):.2f}x" if pd.notna(rvol_m) else "N/A", border=True)

            _etf_tv_sym = f"NSE:{proxy_tk}" if (ch_src and ch_src.startswith("ETF") and proxy_tk) else f"NSE:{sel_idx.replace(' ', '')}"
            _etf_tools = render_chart_tools_bar(
                f"etf_{sel_idx}_{ch_src or 'idx'}",
                last_close=float(last_r["Close"]),
                default_entry=(pos_lvls or {}).get("entry_px"),
                default_target=(pos_lvls or {}).get("arm_px"),
                default_sl=(pos_lvls or {}).get("sl_px"),
                tv_symbol=_etf_tv_sym,
                plot_df=chart_df.tail(lb_bars),
            )
            fig = _build_etf_3panel_chart(chart_title, chart_df, selected_ema=int(sel_ema), zone_pct=ZONE_PCT, pos_levels=pos_lvls, lookback_bars=lb_bars)
            apply_chart_overlays(fig, chart_df.tail(lb_bars), _etf_tools, row=1, col=1)
            st.plotly_chart(fig, width="stretch", config=PLOTLY_PRO_CONFIG)

            # Also show quick side-by-side comparison caption if ETF has fewer weeks than Index
            if ch_src and ch_src.startswith("ETF"):
                st.caption(f"💡 **Note:** Use **Index (Signals)** for official `100W/200W` entry and `50W EMA` exit triggers (cleaner, no tracking drift). Use **ETF (`{proxy_tk}`)** to inspect actual ETF trading **Volume** and **RSI**.")

    # -----------------------------------------------------------------------
    # SUB-TAB 3: OPEN POSITIONS (ZERO-MEMORY STEP-BY-STEP GUIDE)
    # -----------------------------------------------------------------------
    elif _etf_subtab == "My Open ETF Trades":
        with st.expander("+ Log an Existing Open ETF Trade Manually"):
            idx_names = [d for d, _, _, _, _ in ETF_ROTATION_WATCHLIST]
            with st.form("etf_manual_buy_form"):
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    m_idx = st.selectbox("Underlying Index", options=idx_names, index=0)
                    m_tk = st.text_input("ETF Ticker", value=ETF_DISPLAY_TO_PROXY.get(m_idx, "NIFTYBEES")).strip().upper()
                with c2:
                    m_px = st.number_input("ETF Buy Price (₹)", min_value=0.01, value=100.0, step=0.5)
                    m_qty = st.number_input("Quantity", min_value=1, value=1000, step=10)
                with c3:
                    m_idx_px = st.number_input("Index Level at Buy", min_value=0.01, value=25000.0, step=50.0)
                    m_ema = st.selectbox("Entry EMA", options=[200, 100], index=1)
                with c4:
                    m_dt = st.date_input("Buy Date", value=date.today())
                    m_fund = st.checkbox(f"Deduct from {IDLE_ETF}", value=False)
                m_note = st.text_input("Notes (optional)", value="")
                if st.form_submit_button("Add ETF Trade", type="primary"):
                    record_etf_buy(
                        index_name=m_idx,
                        etf_ticker=m_tk,
                        buy_price=float(m_px),
                        qty=float(m_qty),
                        index_entry_px=float(m_idx_px),
                        ema_period=int(m_ema),
                        buy_date=m_dt.isoformat(),
                        fund_from_niftybees=bool(m_fund),
                        niftybees_px=float(nb_px),
                        notes=m_note,
                    )
                    st.success(f"Added {m_qty} × {m_tk} ({m_idx}).")
                    st.rerun()

        if not eval_open:
            st.info(f"No open sector ETF trades. Capital sits safely in **`{IDLE_ETF}`** until a Friday `BUY NOW` alert fires.")
        else:
            for p in eval_open:
                with st.container(border=True):
                    ch, cb = st.columns([4.2, 1.8], vertical_alignment="center")
                    with ch:
                        st.markdown(f"### {p['etf_ticker']} · {p['index_name']} (`{p.get('ema_period', 100)}W`)")
                        tone = p["status_tone"]
                        st.markdown(
                            f":{tone}-badge[{p['action_status']}]  :blue-badge[{p['phase_label']}]  "
                            f":gray-badge[{p.get('sector_group', '')}]  :gray-badge[{p['tax_tier']} · {p['ltcg_progress']}]"
                        )
                    with cb:
                        with st.container(horizontal=True):
                            if st.button("Chart", key=f"ep_ch_{p['id']}", icon=":material/candlestick_chart:"):
                                st.session_state["_etf_pending_chart_idx"] = p["index_name"]
                                st.session_state["_etf_pending_subtab"] = "EMA · Volume · RSI Chart"
                                st.rerun()
                            if st.button("Delete", key=f"ep_del_{p['id']}", icon=":material/delete:"):
                                delete_etf_position(p["id"])
                                st.rerun()

                    if p["status_tone"] == "green":
                        st.success(f"**Next Action:** {p['next_instruction']}")
                    elif p["status_tone"] == "red":
                        st.error(f"**Next Action:** {p['next_instruction']}")
                    elif p["status_tone"] == "orange":
                        st.warning(f"**Next Action:** {p['next_instruction']}")
                    else:
                        st.info(f"**Next Action:** {p['next_instruction']}")

                    with st.container(horizontal=True):
                        st.metric("ETF Buy / Qty", f"₹{float(p['buy_price']):,.2f}", f"{float(p['qty']):g} units · {p['buy_date']}", border=True)
                        st.metric("Est. ETF MTM", f"₹{float(p['current_etf_px']):,.2f}", f"Val ₹{float(p['mtm_value_inr']):,.0f}", border=True)
                        st.metric("Unrealized P&L", f"₹{float(p['unrealized_pnl_inr']):+,.0f}", f"{float(p['unrealized_pct']):+.2f}%", border=True)
                        st.metric("Index Now / Peak", f"{float(p['current_idx_px']):,.1f}", f"Peak {float(p['peak_idx_high']):,.1f}", border=True)
                        if not p.get("armed_50w"):
                            st.metric("Index +15% Arm", f"{float(p['arm_target_idx']):,.1f}", "Official trigger (sell 0%)", border=True)
                            st.metric("Index -25% SL (Fri)", f"< {float(p['cat_sl_idx']):,.1f}", "Official exit trigger", border=True)
                        else:
                            e50_str = f"< {float(p['ema_50_idx']):,.1f}" if p.get("ema_50_idx") else "Refresh"
                            st.metric("Index 50W EMA (Fri)", e50_str, "Official 100% exit", border=True)

                    with st.container(horizontal=True):
                        if not p.get("armed_50w"):
                            with st.popover("Mark 50W EMA Armed (+15%)", icon=":material/verified:"):
                                a_dt = st.date_input("Armed Date", value=date.today(), key=f"arm_dt_{p['id']}")
                                a_hi = st.number_input("Index High Reached", min_value=0.01, value=float(p["peak_idx_high"]), key=f"arm_hi_{p['id']}")
                                st.caption("Remember: **SELL 0%!** Now hold 100% until Friday Close < 50W EMA.")
                                if st.button("Confirm Armed", type="primary", key=f"arm_go_{p['id']}"):
                                    mark_etf_armed_50w(p["id"], armed_date=a_dt.isoformat(), armed_index_high=float(a_hi))
                                    st.rerun()
                        with st.popover("Close Trade (Rotate to NIFTYBEES)", icon=":material/done_all:"):
                            ex_px = st.number_input("ETF Sell Price (₹)", min_value=0.01, value=max(0.01, float(p["current_etf_px"])), key=f"ec_px_{p['id']}")
                            ex_idx = st.number_input("Index Exit Level", min_value=0.0, value=float(p["current_idx_px"]), key=f"ec_idx_{p['id']}")
                            ex_dt = st.date_input("Exit Date", value=date.today(), key=f"ec_dt_{p['id']}")
                            rot_nb = st.checkbox(f"Auto-rotate net proceeds into {IDLE_ETF}", value=True, key=f"ec_rot_{p['id']}")
                            nb_ex = st.number_input(f"{IDLE_ETF} Buy Price (₹)", min_value=0.01, value=float(nb_px), key=f"ec_nb_{p['id']}")
                            sv = ex_px * float(p["qty"])
                            schg = calc_etf_side_charges(
                                sv, "SELL",
                                brokerage_flat=float(settings.get("brokerage_flat_per_order", 20.0)),
                                brokerage_pct=float(settings.get("brokerage_pct", 0.1)),
                                brokerage_is_lower_of=bool(settings.get("brokerage_is_lower_of", True)),
                                dp_charge_on_sell=float(settings.get("dp_charge_on_sell", 15.34)),
                                is_equity_etf=bool(settings.get("is_equity_etf", True)),
                            )
                            st.caption(f"Sell Charges: **₹{schg['total']:,.2f}** (STT ₹{schg['stt']:.2f}, DP ₹{schg['dp']:.2f}, Brok ₹{schg['brokerage']:.2f})")
                            if st.button("Confirm Exit", type="primary", key=f"ec_go_{p['id']}"):
                                close_etf_position(
                                    p["id"],
                                    exit_price=float(ex_px),
                                    exit_date=ex_dt.isoformat(),
                                    index_exit_px=float(ex_idx),
                                    rotate_to_niftybees=bool(rot_nb),
                                    niftybees_px=float(nb_ex),
                                )
                                st.rerun()

    # -----------------------------------------------------------------------
    # SUB-TAB 3: PORTFOLIO LEDGER, XIRR, TAX & BROKERAGE
    # -----------------------------------------------------------------------
    elif _etf_subtab == "Portfolio, XIRR, Tax & Brokerage":
        st.markdown("#### Consolidated Holdings & Return Statement")
        _nb_qty_s = float(metrics.get("niftybees_qty") or 0.0)
        _nb_mtm_s = float(metrics.get("niftybees_mtm_inr") or 0.0)
        _nb_unr_s = float(metrics.get("niftybees_unreal_inr") or 0.0)
        _nb_cost_s = _nb_mtm_s - _nb_unr_s
        _nb_avg_s = (_nb_cost_s / _nb_qty_s) if _nb_qty_s > 0 else 0.0
        _nb_ret_s = (_nb_unr_s / _nb_cost_s * 100.0) if _nb_cost_s > 0 else 0.0
        _etf_hrows: list[dict[str, Any]] = [
            {
                "Holding": f"{IDLE_ETF} (Idle Cash)",
                "Type": "ETF (Idle)",
                "Qty": f"{_nb_qty_s:,.2f}" if _nb_qty_s > 0 else "—",
                "Avg Buy ₹": f"₹{_nb_avg_s:,.2f}" if _nb_avg_s > 0 else "—",
                "Live ₹": f"₹{nb_px:,.2f}",
                "Cost ₹": round(_nb_cost_s, 0),
                "Live MTM ₹": round(_nb_mtm_s, 0),
                "Gain / Loss ₹": round(_nb_unr_s, 0),
                "Return %": f"{_nb_ret_s:+.2f}%",
                "Tax Tier": "ETF (0.001% STT sell)",
            }
        ]
        for _ep in eval_open:
            _ep_cost = float(_ep.get("total_cost") or _ep.get("buy_value") or 0.0)
            _etf_hrows.append({
                "Holding": f"{_ep.get('etf_ticker', '')} ({_ep.get('index_name', '')})",
                "Type": "ETF (Open)",
                "Qty": f"{float(_ep.get('qty') or 0.0):,.2f}",
                "Avg Buy ₹": f"₹{float(_ep.get('buy_price') or 0.0):,.2f}",
                "Live ₹": f"₹{float(_ep.get('current_etf_px') or 0.0):,.2f}",
                "Cost ₹": round(_ep_cost, 0),
                "Live MTM ₹": round(float(_ep.get("mtm_value_inr") or 0.0), 0),
                "Gain / Loss ₹": round(float(_ep.get("unrealized_pnl_inr") or 0.0), 0),
                "Return %": f"{float(_ep.get('unrealized_pct') or 0.0):+.2f}%",
                "Tax Tier": str(_ep.get("tax_tier") or "STCG (20%)"),
            })
        if int(metrics.get("closed_count") or 0) > 0:
            _etf_hrows.append({
                "Holding": f"Realized ({metrics['closed_count']} closed)",
                "Type": "CLOSED",
                "Qty": "—",
                "Avg Buy ₹": "—",
                "Live ₹": "—",
                "Cost ₹": 0.0,
                "Live MTM ₹": 0.0,
                "Gain / Loss ₹": round(float(metrics.get("realized_sector_pnl_inr") or 0.0) + float(metrics.get("realized_nb_pnl_inr") or 0.0), 0),
                "Return %": "—",
                "Tax Tier": "Settled in FY Ledger",
            })
        _etf_hrows.append({
            "Holding": "TOTAL PORTFOLIO",
            "Type": "SUMMARY",
            "Qty": "—",
            "Avg Buy ₹": "—",
            "Live ₹": "—",
            "Cost ₹": round(float(metrics.get("net_invested_inr") or 0.0), 0),
            "Live MTM ₹": round(float(metrics.get("total_pool_inr") or 0.0), 0),
            "Gain / Loss ₹": round(float(metrics.get("abs_pnl_pre_inr") or 0.0), 0),
            "Return %": f"{float(metrics.get('abs_ret_pct') or 0.0):+.2f}% (XIRR {float(metrics.get('xirr_post_pct') or 0.0):.2f}%)",
            "Tax Tier": "Post-Tax XIRR",
        })
        st.dataframe(
            pd.DataFrame(_etf_hrows),
            hide_index=True,
            width="stretch",
            column_config={
                "Cost ₹": st.column_config.NumberColumn(format="₹%,.0f"),
                "Live MTM ₹": st.column_config.NumberColumn(format="₹%,.0f"),
                "Gain / Loss ₹": st.column_config.NumberColumn(format="%+,.0f"),
            },
        )

        c_a, c_b, c_c = st.columns(3)
        with c_a:
            with st.container(border=True):
                st.markdown("**Deposit / Withdraw Capital**")
                with st.form("etf_cf_form"):
                    cf_kind = st.selectbox("Type", ["DEPOSIT", "WITHDRAWAL"])
                    cf_amt = st.number_input("Amount (₹)", min_value=100.0, value=1000000.0, step=50000.0)
                    cf_dt = st.date_input("Date", value=date.today())
                    cf_nbp = st.number_input(f"{IDLE_ETF} Price (₹)", min_value=0.01, value=float(nb_px), step=0.1)
                    cf_note = st.text_input("Note", value="Initial capital" if not pf["cashflows"] else "")
                    if st.form_submit_button("Save Cashflow", type="primary"):
                        record_etf_deposit_or_withdrawal(
                            kind=cf_kind, amount_inr=float(cf_amt), tx_date=cf_dt.isoformat(),
                            niftybees_px=float(cf_nbp), note=cf_note,
                        )
                        st.success(f"Recorded {cf_kind} ₹{cf_amt:,.0f} in {IDLE_ETF}.")
                        st.rerun()

        with c_b:
            with st.container(border=True):
                st.markdown("**Log FY Tax Paid**")
                with st.form("etf_tax_form"):
                    t_fy = st.text_input("Financial Year", value=fy_label(date.today()))
                    t_amt = st.number_input("Tax Paid (₹)", min_value=1.0, value=max(1.0, float(metrics["tax_debt_inr"] or 1000.0)), step=500.0)
                    t_dt = st.date_input("Payment Date", value=date.today())
                    t_fnb = st.checkbox(f"Sell {IDLE_ETF} to pay tax", value=True)
                    t_note = st.text_input("Note", value="Advance / Self-assessment tax")
                    if st.form_submit_button("Record Tax Payment"):
                        record_etf_tax_payment(
                            fy=t_fy, amount_inr=float(t_amt), paid_date=t_dt.isoformat(),
                            fund_from_niftybees=bool(t_fnb), niftybees_px=float(nb_px), note=t_note,
                        )
                        st.success(f"Recorded ₹{t_amt:,.0f} tax for {t_fy}.")
                        st.rerun()

        with c_c:
            with st.container(border=True):
                st.markdown("**Brokerage, Charges & Tax Settings**")
                broker_presets = {
                    "Zerodha HUF": (20.0, 0.1, 15.34, True),
                    "Zerodha Individual": (0.0, 0.0, 15.34, False),
                    "Zerodha Female": (0.0, 0.0, 15.05, False),
                    "Dhan": (0.0, 0.0, 14.75, False),
                    "Custom": None,
                }
                cur_preset = str(settings.get("broker_preset", "Zerodha HUF"))
                if cur_preset not in broker_presets:
                    cur_preset = "Zerodha HUF"
                with st.form("etf_cfg_form"):
                    sel_preset = st.selectbox(
                        "Broker Preset (Equity ETF Delivery)",
                        options=list(broker_presets.keys()),
                        index=list(broker_presets.keys()).index(cur_preset),
                        help="Zerodha HUF / Trust / Corporate: lower of ₹20 or 0.1% per executed order + DP ₹15.34 on sell. Switching preset applies exact rates.",
                    )
                    s_brok_f = st.number_input("Brokerage Flat / Order (₹)", min_value=0.0, value=float(settings.get("brokerage_flat_per_order", 20.0)), step=5.0)
                    s_brok_p = st.number_input("Brokerage (%)", min_value=0.0, value=float(settings.get("brokerage_pct", 0.1)), step=0.01, format="%.3f")
                    s_lower = st.checkbox(
                        "Lower of Flat ₹ / % (Zerodha HUF rule)",
                        value=bool(settings.get("brokerage_is_lower_of", True)),
                        help="If checked, brokerage = min(Flat ₹, % of order value). Unchecked = Flat + %.",
                    )
                    s_dp = st.number_input("DP Charge on Sell (₹ incl. GST)", min_value=0.0, value=float(settings.get("dp_charge_on_sell", 15.34)), step=0.5, format="%.2f")
                    s_ltcg = st.number_input("Annual LTCG Exemption (₹)", min_value=0.0, value=float(settings.get("ltcg_exemption_inr", 125000.0)), step=25000.0)
                    s_inav = st.number_input("Max iNAV Spread Alert (%)", min_value=0.05, value=float(settings.get("max_inav_spread_pct", 0.25)), step=0.05)
                    st.caption(
                        "Auto-applied NSE Equity ETF taxes: **STT** `0.001%` SELL only · **Stamp** `0.015%` BUY only · "
                        "**NSE Tx** `0.00297%` · **SEBI+IPFT** `0.0002%` · **GST** `18%` on (Brok+Tx+SEBI)"
                    )
                    if st.form_submit_button("Save Rules & Charge Settings"):
                        pvals = broker_presets.get(sel_preset)
                        if pvals is not None and sel_preset != cur_preset:
                            s_brok_f, s_brok_p, s_dp, s_lower = pvals
                        update_etf_settings({
                            "broker_preset": sel_preset,
                            "brokerage_flat_per_order": float(s_brok_f),
                            "brokerage_pct": float(s_brok_p),
                            "brokerage_is_lower_of": bool(s_lower),
                            "dp_charge_on_sell": float(s_dp),
                            "ltcg_exemption_inr": float(s_ltcg),
                            "max_inav_spread_pct": float(s_inav),
                        })
                        mode_s = "min" if s_lower else "+"
                        st.success(f"Saved {sel_preset} settings (Brokerage {mode_s}(₹{s_brok_f:.2f}, {s_brok_p:.3f}%), DP ₹{s_dp:.2f}).")
                        st.rerun()

        st.markdown("#### FY-by-FY Capital Gains Tax Ledger (STCG 20% · LTCG 12.5%)")
        if metrics["fy_tax_rows"]:
            fy_df = pd.DataFrame(metrics["fy_tax_rows"])
            st.dataframe(fy_df, hide_index=True, width="stretch")
            st.download_button("Download FY Tax Ledger CSV", fy_df.to_csv(index=False), file_name="etf_fy_tax_ledger.csv", mime="text/csv")
        else:
            st.caption("No realized exits yet — FY tax ledger populates automatically as ETFs or NIFTYBEES lots are sold.")

        closed_list = [p for p in pf.get("positions", []) if p.get("status") == "CLOSED"]
        st.markdown(f"#### Closed Sector ETF Trades ({len(closed_list)})")
        if closed_list:
            cdf = pd.DataFrame(closed_list)[[
                "etf_ticker", "index_name", "buy_date", "buy_price", "qty",
                "exit_date", "exit_price", "charges_buy", "charges_sell", "net_pnl_inr",
            ]]
            st.dataframe(cdf, hide_index=True, width="stretch")
            st.download_button("Download Closed Trades CSV", cdf.to_csv(index=False), file_name="etf_closed_trades.csv", mime="text/csv")
        else:
            st.caption("No closed sector ETF trades yet.")

        with st.expander(f"Idle {IDLE_ETF} FIFO Lots ({len(pf['niftybees_lots'])}) & Cashflows ({len(pf['cashflows'])})"):
            if pf["niftybees_lots"]:
                st.markdown(f"**{IDLE_ETF} FIFO Lots** (live ₹{nb_px:,.2f}/unit · Qty {metrics['niftybees_qty']:,.4f} · MTM ₹{metrics['niftybees_mtm_inr']:,.0f})")
                st.dataframe(pd.DataFrame(pf["niftybees_lots"]), hide_index=True, width="stretch")
            if pf["cashflows"]:
                st.markdown("**Capital Cashflows (Used for Exact XIRR)**")
                st.dataframe(pd.DataFrame(pf["cashflows"]), hide_index=True, width="stretch")
