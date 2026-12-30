"""Streamlit UI for the Dhan Personal Stock Portfolio, XIRR, Tax & Brokerage sub-tab.
Mirrors etf_rotation_ui.py's Portfolio sub-tab cleanly for both stock sleeves
(LARGE_NEXT50 -> NIFTYBEES Pool ÷ 4, MIDCAP_150 -> MID150BEES Pool ÷ 5).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

from config import STRATEGY_PROFILES


def _profile_by_key(playbook_key: str | None = None) -> dict[str, object]:
    pk = (playbook_key or "LARGE_NEXT50").upper().strip()
    return dict(STRATEGY_PROFILES.get(pk, STRATEGY_PROFILES["LARGE_NEXT50"]))
from etf_rotation import fy_label
from stock_portfolio import (
    STOCK_BROKER_PRESETS,
    calc_stock_side_charges,
    compute_stock_portfolio_metrics,
    load_stock_portfolio,
    record_stock_cashflow,
    record_stock_tax_payment,
    update_stock_portfolio_settings,
)


def render_stock_portfolio_subtab(
    *,
    playbook_key: str,
    all_trades: list[dict[str, Any]],
    evaluated_open_trades: list[dict[str, Any]] | None = None,
    fallback_pool_inr: float = 0.0,
    show_kpi_strip: bool = False,
) -> dict[str, Any]:
    """Render the complete Dhan Personal Portfolio, XIRR, Tax & Brokerage sub-tab and return computed metrics."""
    prof = _profile_by_key(playbook_key)
    pk = str(prof["key"])
    pf = load_stock_portfolio(pk)
    settings = pf["settings"]
    metrics = compute_stock_portfolio_metrics(
        pf,
        playbook_key=pk,
        all_trades=all_trades,
        evaluated_open_trades=evaluated_open_trades,
        fallback_pool_inr=fallback_pool_inr,
    )

    if metrics["tax_debt_inr"] > 0:
        st.warning(
            f"**FY Tax Reserve Alert ({prof['label']}):** Est. unpaid tax balance = **₹{metrics['tax_debt_inr']:,.0f}** "
            f"(Total due ₹{metrics['tax_due_total_inr']:,.0f} − Paid ₹{metrics['tax_paid_total_inr']:,.0f}). "
            f"Keep this reserved in `{metrics['idle_etf']}` before deploying the next stock lot!"
        )

    if not metrics["has_cashflows"]:
        st.info(
            f"Currently showing pool fallback **₹{fallback_pool_inr:,.0f}** from Sidebar. "
            f"Log your real **DEPOSIT** below (e.g. `1000000`) to unlock exact **Pre/Post-Tax XIRR** for **{prof['label']}**."
        )

    if show_kpi_strip:
        with st.container(border=True):
            with st.container(horizontal=True):
                st.metric("Total Live Pool (MTM)", f"₹{metrics['total_pool_inr']:,.0f}", f"Invested ₹{metrics['net_invested_inr']:,.0f} ({metrics['abs_ret_pct']:+.2f}%)", border=True)
                st.metric(f"Next New Lot (Pool ÷ {metrics['divisor']})", f"₹{metrics['next_lot_inr']:,.0f}", f"{metrics['full_slots_free']} full slot(s) free", border=True)
                st.metric(f"Idle {metrics['idle_etf']}", f"₹{metrics['idle_cash_inr']:,.0f}", f"Open MTM ₹{metrics['open_mtm_inr']:,.0f}", border=True)
                st.metric("Portfolio XIRR (Post / Pre)", f"{metrics['xirr_post_pct']:.2f}%" if metrics["has_cashflows"] else "Log Deposit", f"Pre-tax {metrics['xirr_pre_pct']:.2f}%" if metrics["has_cashflows"] else "Needs cashflow date", border=True)
                st.metric("STT + Brok + DP + Charges", f"₹{metrics['total_charges_inr']:,.0f}", f"STT ₹{metrics['total_stt_inr']:,.0f} · Brok ₹{metrics['total_brokerage_inr']:,.0f}", border=True)
                st.metric("Est. Tax Due / Paid", f"₹{metrics['tax_due_total_inr']:,.0f}", f"Paid ₹{metrics['tax_paid_total_inr']:,.0f} · Unr ₹{metrics['est_unr_tax_inr']:,.0f}", border=True)

    st.markdown("#### Consolidated Holdings & Return Statement")
    if metrics.get("holdings_rows"):
        st.dataframe(
            pd.DataFrame(metrics["holdings_rows"]),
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
            st.markdown("**Deposit / Withdraw Capital** *(External Bank Only)*")
            with st.form(f"stk_cf_form_{pk}"):
                cf_kind = st.selectbox("Type", ["DEPOSIT", "WITHDRAWAL"])
                cf_amt = st.number_input("Amount (₹)", min_value=100.0, value=max(100000.0, float(fallback_pool_inr or 1000000.0)), step=50000.0)
                cf_dt = st.date_input("Date", value=date.today())
                cf_note = st.text_input("Note", value="Initial capital" if not pf["cashflows"] else "")
                if st.form_submit_button("Save Cashflow", type="primary"):
                    record_stock_cashflow(pk, kind=cf_kind, amount_inr=float(cf_amt), tx_date=cf_dt.isoformat(), note=cf_note)
                    st.success(f"Recorded {cf_kind} ₹{cf_amt:,.0f} for {prof['label']}.")
                    st.rerun()

    with c_b:
        with st.container(border=True):
            st.markdown("**Log FY Tax Paid**")
            with st.form(f"stk_tax_form_{pk}"):
                t_fy = st.text_input("Financial Year", value=fy_label(date.today()))
                t_amt = st.number_input("Tax Paid (₹)", min_value=1.0, value=max(1.0, float(metrics["tax_debt_inr"] or 1000.0)), step=500.0)
                t_dt = st.date_input("Payment Date", value=date.today())
                t_note = st.text_input("Note", value="Advance / Self-assessment tax")
                if st.form_submit_button("Record Tax Payment"):
                    record_stock_tax_payment(pk, fy=t_fy, amount_inr=float(t_amt), paid_date=t_dt.isoformat(), note=t_note)
                    st.success(f"Recorded ₹{t_amt:,.0f} tax for {t_fy}.")
                    st.rerun()

    with c_c:
        with st.container(border=True):
            st.markdown("**Brokerage, Charges & Tax Settings**")
            cur_preset = str(settings.get("broker_preset", "Dhan Personal"))
            if cur_preset not in STOCK_BROKER_PRESETS:
                cur_preset = "Dhan Personal"
            with st.form(f"stk_cfg_form_{pk}"):
                sel_preset = st.selectbox(
                    "Broker Preset (Equity Stock Delivery)",
                    options=list(STOCK_BROKER_PRESETS.keys()),
                    index=list(STOCK_BROKER_PRESETS.keys()).index(cur_preset),
                    help="Dhan Personal default: ₹0 brokerage, ₹14.75 DP on sell (₹12.50 + 18% GST). Stocks ALWAYS carry 0.1% STT on BOTH Buy & Sell.",
                )
                s_brok_f = st.number_input("Brokerage Flat / Order (₹)", min_value=0.0, value=float(settings.get("brokerage_flat_per_order", 0.0)), step=5.0)
                s_brok_p = st.number_input("Brokerage (%)", min_value=0.0, value=float(settings.get("brokerage_pct", 0.0)), step=0.01, format="%.3f")
                s_lower = st.checkbox("Lower of Flat ₹ / % (Zerodha HUF rule)", value=bool(settings.get("brokerage_is_lower_of", False)))
                s_dp = st.number_input("DP Charge on Sell (₹ incl. GST)", min_value=0.0, value=float(settings.get("dp_charge_on_sell", 14.75)), step=0.5, format="%.2f")
                s_ltcg = st.number_input("Annual LTCG Exemption (₹)", min_value=0.0, value=float(settings.get("ltcg_exemption_inr", 125000.0)), step=25000.0)
                st.caption(
                    "Auto-applied NSE **Stock Delivery** taxes: **STT** `0.1%` **BOTH Buy & Sell** · "
                    "**Stamp** `0.015%` BUY only · **NSE Tx** `0.00297%` · **SEBI+IPFT** `0.0002%` · **GST** `18%` on (Brok+Tx+SEBI)"
                )
                if st.form_submit_button("Save Charge Settings"):
                    pvals = STOCK_BROKER_PRESETS.get(sel_preset)
                    if pvals is not None and sel_preset != cur_preset:
                        s_brok_f, s_brok_p, s_dp, s_lower = pvals
                    update_stock_portfolio_settings(pk, {
                        "broker_preset": sel_preset,
                        "brokerage_flat_per_order": float(s_brok_f),
                        "brokerage_pct": float(s_brok_p),
                        "brokerage_is_lower_of": bool(s_lower),
                        "dp_charge_on_sell": float(s_dp),
                        "ltcg_exemption_inr": float(s_ltcg),
                    })
                    st.success(f"Saved {sel_preset} settings for {prof['label']}.")
                    st.rerun()

    # Quick live charge preview for 1 typical stock lot
    if metrics["next_lot_inr"] > 0:
        ck = {
            "brokerage_flat": float(settings.get("brokerage_flat_per_order", 0.0)),
            "brokerage_pct": float(settings.get("brokerage_pct", 0.0)),
            "brokerage_is_lower_of": bool(settings.get("brokerage_is_lower_of", False)),
            "dp_charge_on_sell": float(settings.get("dp_charge_on_sell", 14.75)),
        }
        sb = calc_stock_side_charges(metrics["next_lot_inr"], "BUY", **ck)
        ss = calc_stock_side_charges(metrics["next_lot_inr"], "SELL", **ck)
        st.caption(
            f"**Est. Charges per `₹{metrics['next_lot_inr']:,.0f}` Stock Lot ({settings.get('broker_preset', 'Dhan Personal')}):** "
            f"BUY `₹{sb['total']:,.2f}` (STT `₹{sb['stt']:,.0f}`, Stamp `₹{sb['stamp']:,.1f}`) · "
            f"SELL `₹{ss['total']:,.2f}` (STT `₹{ss['stt']:,.0f}`, DP `₹{ss['dp']:,.2f}`) · "
            f"Idle `{metrics['idle_etf']}` ETF Buy `₹{metrics['idle_etf_sample_buy_chg']:,.2f}` (`0.001%` STT sell-only)"
        )

    st.markdown("#### FY-by-FY Capital Gains Tax Ledger (STCG 20% · LTCG 12.5%)")
    if metrics["fy_tax_rows"]:
        fy_df = pd.DataFrame(metrics["fy_tax_rows"])
        st.dataframe(fy_df, hide_index=True, width="stretch")
        st.download_button("Download FY Tax Ledger CSV", fy_df.to_csv(index=False), file_name=f"{pk.lower()}_fy_tax_ledger.csv", mime="text/csv", key=f"stk_fy_dl_{pk}")
    else:
        st.caption("No realized exits yet — FY tax ledger populates automatically as stocks are partially booked (50%) or closed in `My Open Stock Trades`.")

    st.markdown(f"#### Closed Stock Trades ({metrics['closed_count']} · Win Rate {metrics['closed_win_pct']:.1f}%)")
    if metrics["closed_rows"]:
        cdf = pd.DataFrame(metrics["closed_rows"])
        st.dataframe(cdf, hide_index=True, width="stretch")
        st.download_button("Download Closed Trades CSV", cdf.to_csv(index=False), file_name=f"{pk.lower()}_closed_trades.csv", mime="text/csv", key=f"stk_cl_dl_{pk}")
    else:
        st.caption("No closed stock trades yet for this playbook.")

    with st.expander(f"Capital Cashflows ({len(pf['cashflows'])}) & Tax Payments ({len(pf['tax_payments'])})"):
        if pf["cashflows"]:
            st.dataframe(pd.DataFrame(pf["cashflows"]), hide_index=True, width="stretch")
        if pf["tax_payments"]:
            st.dataframe(pd.DataFrame(pf["tax_payments"]), hide_index=True, width="stretch")
    return metrics
