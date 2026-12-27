"""Telegram Bot and SMTP Email alert dispatcher for Triple EMA Scanner."""

from __future__ import annotations

import html
import io
import json
import math
import os
import smtplib
from email.message import EmailMessage
from typing import Any

import pandas as pd
import requests
import yfinance as yf

from config import SETTINGS_FILE
from data_manager import fetch_upcoming_earnings_info


DEFAULT_ALERT_SETTINGS: dict[str, Any] = {
    "telegram_enabled": False,
    "telegram_bot_token": "",
    "telegram_chat_id": "",
    "email_enabled": False,
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
    "smtp_user": "",
    "smtp_password": "",
    "email_to": "",
    "min_conviction": 60,
    "include_live_watch": True,
    "include_profit_booking": True,
    "github_sync_repo": "",
    "github_sync_branch": "main",
    "github_sync_token": "",
}


def load_alert_settings() -> dict[str, Any]:
    settings = dict(DEFAULT_ALERT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                settings.update(saved)
        except Exception:
            pass
    # Allow environment variable and Streamlit Cloud st.secrets overrides
    env_map = {
        "telegram_bot_token": "TELEGRAM_BOT_TOKEN",
        "telegram_chat_id": "TELEGRAM_CHAT_ID",
        "smtp_host": "SMTP_HOST",
        "smtp_user": "SMTP_USER",
        "smtp_password": "SMTP_PASSWORD",
        "email_to": "ALERT_EMAIL_TO",
        "github_sync_repo": "GITHUB_SYNC_REPO",
        "github_sync_branch": "GITHUB_SYNC_BRANCH",
        "github_sync_token": "GITHUB_SYNC_TOKEN",
    }
    for k, env_k in env_map.items():
        if not settings.get(k) and os.getenv(env_k):
            settings[k] = os.getenv(env_k, "")
    try:
        import streamlit as st

        for k, env_k in env_map.items():
            if not settings.get(k) and env_k in st.secrets:
                settings[k] = str(st.secrets[env_k])
        if settings.get("telegram_bot_token") and settings.get("telegram_chat_id"):
            settings["telegram_enabled"] = True
        if settings.get("smtp_user") and settings.get("smtp_password") and settings.get("email_to"):
            settings["email_enabled"] = True
    except Exception:
        pass
    return settings


def save_alert_settings(settings: dict[str, Any]) -> None:
    merged = dict(DEFAULT_ALERT_SETTINGS)
    merged.update(settings)
    SETTINGS_FILE.write_text(json.dumps(merged, indent=2), encoding="utf-8")


def filter_alerts_for_dispatch(alerts: list[dict[str, Any]], settings: dict[str, Any]) -> list[dict[str, Any]]:
    min_score = int(settings.get("min_conviction", 60))
    inc_live = bool(settings.get("include_live_watch", True))
    inc_profit = bool(settings.get("include_profit_booking", True))

    filtered: list[dict[str, Any]] = []
    for a in alerts:
        if a.get("conviction_score", 0) < min_score:
            continue
        verdict = a.get("verdict", "")
        if not inc_live and verdict == "LIVE WATCH":
            continue
        if not inc_profit and "PROFIT BOOK" in verdict:
            continue
        filtered.append(a)
    return filtered


def fetch_etf_live_price(etf_symbol: str) -> float | None:
    """Fetch latest NSE market/close price for NIFTYBEES or MID150BEES."""
    clean = str(etf_symbol or "").strip().upper().replace(".NS", "")
    if not clean:
        return None
    try:
        t = yf.Ticker(f"{clean}.NS")
        lp = getattr(t.fast_info, "last_price", None)
        if lp is not None and pd.notna(lp) and float(lp) > 0:
            return round(float(lp), 2)
        hist = t.history(period="5d", auto_adjust=False)
        if not hist.empty and "Close" in hist.columns:
            c = hist["Close"].dropna()
            if not c.empty:
                return round(float(c.iloc[-1]), 2)
    except Exception:
        pass
    return None


def compute_order_execution_ticket(
    alert: dict[str, Any],
    etf_price: float | None = None,
) -> dict[str, Any]:
    """Compute exact stock shares to buy, 50% GTT qty, and ETF units to sell for Zerodha/Dhan."""
    alloc_inr = float(alert.get("recommended_capital_inr") or 0.0)
    close_px = float(alert.get("close") or 0.0)
    step1_pct = float(alert.get("habit_d_step1_pct") or 12.0)
    trail_pct = float(alert.get("habit_d_trail_pct") or 15.0)
    step1_px = float(alert.get("habit_d_step1_px") or (round(close_px * (1.0 + step1_pct / 100.0), 2) if close_px > 0 else 0.0))
    etf_sym = str(alert.get("idle_vehicle") or "NIFTYBEES").upper()
    cat_pct = float(alert.get("catastrophe_sl_pct") or (28.0 if etf_sym == "MID150BEES" else 25.0))
    cat_trigger_px = float(alert.get("cat_trigger_px") or (round(close_px * (1.0 - cat_pct / 100.0), 2) if close_px > 0 else 0.0))
    cat_limit_px = float(alert.get("cat_limit_px") or (round(cat_trigger_px * 0.98, 2) if cat_trigger_px > 0 else 0.0))

    buy_qty = int(alloc_inr // close_px) if (alloc_inr > 0 and close_px > 0) else 0
    order_val = round(buy_qty * close_px, 2)
    half_qty = max(1, buy_qty // 2) if buy_qty > 0 else 0
    etf_units = int(math.ceil(order_val / etf_price)) if (order_val > 0 and etf_price and etf_price > 0) else 0

    return {
        "buy_qty": buy_qty,
        "order_val": order_val,
        "half_qty": half_qty,
        "step1_pct": step1_pct,
        "trail_pct": trail_pct,
        "step1_px": step1_px,
        "cat_pct": cat_pct,
        "cat_trigger_px": cat_trigger_px,
        "cat_limit_px": cat_limit_px,
        "etf_sym": etf_sym,
        "etf_price": etf_price,
        "etf_units": etf_units,
    }


def format_telegram_messages(
    universe_label: str,
    alerts: list[dict[str, Any]],
    nifty_regime: dict[str, Any] | None = None,
    etf_prices: dict[str, float | None] | None = None,
) -> list[str]:
    short_uni = (
        universe_label.replace(" (Combined)", "")
        .replace("NIFTY 50 + NIFTY NEXT 50", "NIFTY 50 + NEXT 50")
    )
    idle_default = "MID150BEES" if "MIDCAP" in universe_label.upper() else "NIFTYBEES"
    regime_txt = (
        f"📊 NIFTY 50: <b>{nifty_regime.get('close', 'NA')}</b> ({nifty_regime.get('regime', 'NEUTRAL')} · RSI {nifty_regime.get('rsi_14', 'NA')})"
        if nifty_regime
        else ""
    )
    header = f"🎯 <b>{html.escape(short_uni)} · SNIPER DESK</b>\n"
    if regime_txt:
        header += f"{regime_txt}\n"

    if not alerts:
        return [
            header
            + f"\n✅ <b>0 Setups Today</b>\n"
            + f"Keep 100% idle cash parked in <b>{idle_default}</b>."
        ]

    price_cache: dict[str, float | None] = dict(etf_prices or {})
    prepared: list[tuple[dict[str, Any], dict[str, Any]]] = []
    total_etf_units: dict[str, int] = {}
    total_deploy_inr: float = 0.0
    order_lines: list[str] = []

    for a in alerts:
        etf_sym = str(a.get("idle_vehicle") or idle_default).upper()
        if etf_sym not in price_cache:
            price_cache[etf_sym] = fetch_etf_live_price(etf_sym)
        ticket = compute_order_execution_ticket(a, etf_price=price_cache.get(etf_sym))
        prepared.append((a, ticket))

        if ticket["buy_qty"] > 0 and ("BUY" in a.get("verdict", "") or a.get("verdict") == "LIVE WATCH"):
            total_deploy_inr += ticket["order_val"]
            if ticket["etf_units"] > 0:
                total_etf_units[ticket["etf_sym"]] = total_etf_units.get(ticket["etf_sym"], 0) + ticket["etf_units"]
            order_lines.append(
                f"🟢 BUY <b>{ticket['buy_qty']} sh</b> <b>{html.escape(a['symbol'])}</b> @ ₹{a['close']:,.2f}\n"
                f"   🎯 GTT 50%: SELL <b>{ticket['half_qty']} sh</b> @ ₹{ticket['step1_px']:,.2f}\n"
                f"   🆘 Crash GTT (-{ticket['cat_pct']:.0f}%): Trig ₹{ticket['cat_trigger_px']:,.2f} / Lim ₹{ticket['cat_limit_px']:,.2f}"
            )

    if total_etf_units and order_lines:
        etf_tot_str = " + ".join(f"<b>{u} {sym}</b>" for sym, u in total_etf_units.items())
        header += (
            f"\n⚡ <b>ZERODHA / DHAN ORDER TICKET</b>\n"
            f"<blockquote>🔴 SELL {etf_tot_str} (~₹{total_deploy_inr:,.0f})\n"
            + "\n".join(order_lines)
            + "</blockquote>\n"
        )
    else:
        header += f"\nMatched: <b>{len(alerts)}</b> (No new BUY order today)\n"

    header += "\n━━━━━━━━━━━━━━━━━━━━\n\n"

    chunks: list[str] = []
    current = header
    for idx, (a, ticket) in enumerate(prepared, start=1):
        rsi_s = f"{a['rsi_14']:.1f}" if a.get("rsi_14") is not None else "NA"
        rvol_s = f"{a['rvol']:.2f}x" if a.get("rvol") is not None else "NoVol"
        past_s = (
            f"{a['last_3_win_rate']:.0f}% Win ({a['last_3_avg_mfe']:+.0f}% / {a['last_3_avg_mae']:+.1f}%)"
            if a.get("last_3_win_rate") is not None
            else "No prior touch"
        )
        verdict = str(a.get("verdict") or "")
        is_confirmed = "CONFIRMED BUY" in verdict
        icon = "🟢" if is_confirmed else ("🟡" if "WATCH" in verdict else "🔵")
        sniper_lbl = "200W Sniper" if a.get("is_sniper") else f"{a['ema_hit']} Setup"
        slot_short = ""
        if a.get("slot_recommendation"):
            sr = str(a["slot_recommendation"])
            if "PRIORITY BUY" in sr:
                slot_short = f" · {sr.split('—')[0].strip()}"
                if "Fresh Sector" in sr:
                    slot_short += " (Fresh Sector ✓)"
                elif "Same Sector" in sr:
                    slot_short += " (Same Sector)"

        if is_confirmed and ticket["buy_qty"] > 0:
            warn_tags: list[str] = []
            if a.get("asset_type", "STOCK") == "STOCK" and a.get("is_sniper") and a.get("earnings_within_7d") is None:
                try:
                    einfo = fetch_upcoming_earnings_info(str(a["symbol"]))
                except Exception:
                    einfo = {}
            else:
                einfo = {
                    "earnings_within_7d": bool(a.get("earnings_within_7d")),
                    "days_away": a.get("earnings_days_away"),
                    "earnings_date": a.get("earnings_date"),
                }
            if einfo.get("earnings_within_7d"):
                warn_tags.append(f"⚠️ EARNINGS {einfo.get('days_away')}d ({einfo.get('earnings_date')})")
            if a.get("warn_wide_sl"):
                warn_tags.append(f"⚠️ Wide SL ({float(a.get('entry_risk_pct') or 0.0):.1f}%)")
            if a.get("warn_gap_week"):
                warn_tags.append("⚠️ Gap Week")
            warn_line = f"\n• <b>Heads-Up:</b> {' · '.join(warn_tags)}" if warn_tags else ""

            etf_line = (
                f"\n• <b>Fund:</b> SELL <b>{ticket['etf_units']} {ticket['etf_sym']}</b> (~₹{ticket['etf_price']:,.2f})"
                if ticket["etf_units"] > 0 and ticket["etf_price"]
                else f"\n• <b>Fund:</b> Rotate from {ticket['etf_sym']}"
            )
            block = (
                f"{icon} <b>{idx}. {html.escape(a['symbol'])}</b>  ·  <code>{html.escape(verdict)}</code>\n"
                f"Score <b>{a['conviction_score']}/100</b>  ·  {sniper_lbl} ({a['dist_pct']:+.2f}%){html.escape(slot_short)}\n\n"
                f"• <b>Buy Now:</b> ₹{a['close']:,.2f}  (<b>{ticket['buy_qty']} sh</b> ≈ ₹{ticket['order_val']:,.0f})"
                f"{etf_line}\n"
                f"• <b>Initial SL (Fri Close):</b> &lt; ₹{a['invalidation_px']:,.2f}\n"
                f"• <b>Book 50% (+{ticket['step1_pct']:.0f}% GTT):</b> SELL <b>{ticket['half_qty']} sh</b> @ ₹{ticket['step1_px']:,.2f}\n"
                f"• <b>Crash GTT (-{ticket['cat_pct']:.0f}% · {ticket['buy_qty']} sh):</b> Trig ₹{ticket['cat_trigger_px']:,.2f} / Lim ₹{ticket['cat_limit_px']:,.2f}\n"
                f"• <b>Trail Balance 50%:</b> -{ticket['trail_pct']:.0f}% Peak{warn_line}\n"
                f"• <i>RSI {rsi_s} · RVOL {rvol_s} · Past 3: {html.escape(past_s)}</i>\n\n"
            )
        else:
            step1_val = f"₹{ticket['step1_px']:,.2f}" if ticket["step1_px"] > 0 else "NA"
            block = (
                f"{icon} <b>{idx}. {html.escape(a['symbol'])}</b>  ·  <code>{html.escape(verdict)}</code>\n"
                f"Score <b>{a['conviction_score']}/100</b>  ·  {sniper_lbl} ({a['dist_pct']:+.2f}%)\n"
                f"• <b>CMP:</b> ₹{a['close']:,.2f}  ·  <b>SL:</b> &lt; ₹{a['invalidation_px']:,.2f}  ·  <b>+{ticket['step1_pct']:.0f}%:</b> {step1_val}\n"
                f"• <i>RSI {rsi_s} · Past 3: {html.escape(past_s)} — Wait for Friday confirmation</i>\n\n"
            )

        if len(current) + len(block) > 3700:
            chunks.append(current)
            current = block
        else:
            current += block

    if current.strip():
        chunks.append(current)
    return chunks


def _post_telegram_messages(messages: list[str], settings: dict[str, Any], item_count: int) -> tuple[bool, str]:
    token = str(settings.get("telegram_bot_token", "")).strip()
    chat_id = str(settings.get("telegram_chat_id", "")).strip()
    if not token or not chat_id:
        return False, "Missing Telegram Bot Token or Chat ID."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        for msg in messages:
            resp = requests.post(
                url,
                json={"chat_id": chat_id, "text": msg, "parse_mode": "HTML", "disable_web_page_preview": True},
                timeout=15,
            )
            if resp.status_code != 200:
                return False, f"Telegram API error ({resp.status_code}): {resp.text[:200]}"
        return True, f"Sent {len(messages)} Telegram message(s) covering {item_count} item(s)."
    except requests.RequestException as exc:
        return False, f"Telegram request failed: {exc}"


def send_telegram_text(text: str, settings: dict[str, Any]) -> tuple[bool, str]:
    """Send a plain warning/status message to Telegram (without Sniper Desk '0 setups' boilerplate)."""
    import html as _html

    return _post_telegram_messages([_html.escape(str(text))], settings, 1)


def send_telegram_alerts(
    universe_label: str,
    alerts: list[dict[str, Any]],
    settings: dict[str, Any],
    nifty_regime: dict[str, Any] | None = None,
    etf_prices: dict[str, float | None] | None = None,
) -> tuple[bool, str]:
    messages = format_telegram_messages(universe_label, alerts, nifty_regime=nifty_regime, etf_prices=etf_prices)
    return _post_telegram_messages(messages, settings, len(alerts))


def format_habit_d_telegram_messages(evaluated_trades: list[dict[str, Any]]) -> list[str]:
    """Format open Habit D positions (Step-1 booking & Peak trailing SL alerts) for Telegram."""
    header = f"💼 <b>OPEN POSITIONS · HABIT D ({len(evaluated_trades)})</b>\n\n"
    if not evaluated_trades:
        return [header + "No open Habit D trades currently tracked."]

    chunks: list[str] = []
    current = header
    for idx, t in enumerate(evaluated_trades, start=1):
        s1_pct = float(t.get("step1_pct") or 12.0)
        tr_pct = float(t.get("trail_pct") or 15.0)
        idle_sym = str(t.get("idle_vehicle") or ("MID150BEES" if t.get("playbook_key") == "MIDCAP_150" else "NIFTYBEES"))
        sl_lbl = f"Trail SL (-{tr_pct:.0f}% Peak)" if t.get("half_booked") else "Initial SL"
        phase = "Phase 2 (50% Booked)" if t.get("half_booked") else f"Phase 1 (+{s1_pct:.0f}% Target: ₹{t['step1_target_px']:,.2f})"
        cap = float(t.get("capital_inr") or 0.0)
        bp = float(t.get("buy_price") or 0.0)
        est_sh = int(cap // bp) if (cap > 0 and bp > 0) else 0
        rem_sh = (est_sh - max(1, est_sh // 2)) if (est_sh > 0 and t.get("half_booked")) else est_sh
        qty_txt = f"~{rem_sh} sh → Park in <b>{idle_sym}</b>" if rem_sh > 0 else f"Park exits in <b>{idle_sym}</b>"
        st_txt = str(t.get("action_status") or "")
        st_icon = "🚨" if any(k in st_txt.upper() for k in ("BOOK", "EXIT", "STOP", "SL")) else "🟢"
        cat_pct = float(t.get("cat_sl_pct") or (28.0 if t.get("playbook_key") == "MIDCAP_150" else 25.0))
        cat_trig = float(t.get("cat_trigger_px") or round(bp * (1.0 - cat_pct / 100.0), 2))
        cat_lim = float(t.get("cat_limit_px") or round(cat_trig * 0.98, 2))
        gtt_line = (
            f"• <b>Broker GTT:</b> ⚠️ Cancel old {est_sh}-sh Crash GTT (now trailing risk-free!)\n"
            if t.get("half_booked")
            else f"• <b>Crash GTT (-{cat_pct:.0f}%):</b> SELL {est_sh} sh · Trig ₹{cat_trig:,.2f} / Lim ₹{cat_lim:,.2f}\n"
        )
        block = (
            f"{st_icon} <b>{idx}. {html.escape(t['symbol'])}</b>  ·  <code>{html.escape(st_txt)}</code>\n"
            f"• <b>Buy:</b> ₹{t['buy_price']:,.2f}  ·  <b>CMP:</b> ₹{t['current_px']:,.2f} (<b>{t['unrealized_pct']:+.1f}%</b>)  ·  <b>Peak:</b> ₹{t['peak_high']:,.2f}\n"
            f"• <b>{phase}</b>\n"
            f"• <b>{sl_lbl}:</b> ₹{t['active_sl']:,.2f}  ({qty_txt})\n"
            f"{gtt_line}"
            f"• <b>Tax:</b> {html.escape(t['ltcg_progress'])} ({html.escape(t['tax_tier'])})\n"
            f"<blockquote><i>{html.escape(t['next_instruction'])}</i></blockquote>\n\n"
        )
        if len(current) + len(block) > 3800:
            chunks.append(current)
            current = block
        else:
            current += block
    if current.strip():
        chunks.append(current)
    return chunks


def send_habit_d_telegram_alerts(
    evaluated_trades: list[dict[str, Any]],
    settings: dict[str, Any],
) -> tuple[bool, str]:
    messages = format_habit_d_telegram_messages(evaluated_trades)
    return _post_telegram_messages(messages, settings, len(evaluated_trades))


def send_email_alerts(
    universe_label: str,
    alerts: list[dict[str, Any]],
    settings: dict[str, Any],
    nifty_regime: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    host = str(settings.get("smtp_host", "")).strip()
    port = int(settings.get("smtp_port", 587))
    user = str(settings.get("smtp_user", "")).strip()
    password = str(settings.get("smtp_password", "")).strip()
    recipient = str(settings.get("email_to", "")).strip()

    if not all([host, user, password, recipient]):
        return False, "Missing SMTP host, username, app password, or recipient email."

    msg = EmailMessage()
    msg["Subject"] = f"Triple EMA Scanner [{universe_label}] — {len(alerts)} Alert(s)"
    msg["From"] = user
    msg["To"] = recipient

    regime_line = ""
    if nifty_regime:
        regime_line = (
            f"<p><strong>Market Regime (NIFTY 50):</strong> {nifty_regime.get('close', 'NA')} | "
            f"{nifty_regime.get('regime', 'NEUTRAL')} | 14W RSI: {nifty_regime.get('rsi_14', 'NA')}</p>"
        )

    if not alerts:
        html_body = f"<h3>Triple Weekly EMA Scanner — {html.escape(universe_label)}</h3>{regime_line}<p>No alerts met your filter criteria.</p>"
    else:
        etf_cache: dict[str, float | None] = {}
        rows_html = ""
        for a in alerts:
            rsi_s = f"{a['rsi_14']:.1f}" if a.get("rsi_14") is not None else "NA"
            rvol_s = f"{a['rvol']:.2f}x" if a.get("rvol") is not None else "NoVol"
            win_s = f"{a['last_3_win_rate']:.0f}%" if a.get("last_3_win_rate") is not None else "NA"
            etf_sym = str(a.get("idle_vehicle") or "NIFTYBEES").upper()
            if etf_sym not in etf_cache:
                etf_cache[etf_sym] = fetch_etf_live_price(etf_sym)
            tk = compute_order_execution_ticket(a, etf_price=etf_cache.get(etf_sym))
            order_cell = (
                f"BUY {tk['buy_qty']} sh · GTT {tk['half_qty']} @ ₹{tk['step1_px']:,.2f} · SELL {tk['etf_units']} {tk['etf_sym']}"
                if tk["buy_qty"] > 0
                else "—"
            )
            rows_html += (
                f"<tr>"
                f"<td><b>{html.escape(a['symbol'])}</b></td>"
                f"<td>{a['conviction_score']}</td>"
                f"<td><b>{html.escape(a['verdict'])}</b></td>"
                f"<td>{html.escape(a['signal_status'])}</td>"
                f"<td>{a['ema_hit']} ({a['dist_pct']:+.2f}%)</td>"
                f"<td>₹{a['close']:,.2f}</td>"
                f"<td>{rsi_s}</td>"
                f"<td>{rvol_s}</td>"
                f"<td>{win_s}</td>"
                f"<td>₹{a['invalidation_px']:,.2f}</td>"
                f"<td>{html.escape(order_cell)}</td>"
                f"<td>{html.escape(a['conclusion_1_summary'])}</td>"
                f"</tr>"
            )
        html_body = f"""
        <html><body style="font-family:Segoe UI,Arial,sans-serif;font-size:13px;">
        <h2>Triple Weekly EMA Alert Digest — {html.escape(universe_label)}</h2>
        {regime_line}
        <p>Sorted by <b>Conviction Score (Highest to Lowest)</b>:</p>
        <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;border-color:#cbd5e1;">
            <thead style="background:#0f172a;color:#f8fafc;">
                <tr>
                    <th>Symbol</th><th>Score</th><th>Verdict</th><th>Status</th>
                    <th>EMA Hit</th><th>Close</th><th>14W RSI</th><th>RVOL</th>
                    <th>Past 3 Win%</th><th>Stop-Loss</th><th>Zerodha/Dhan Order Plan</th><th>Past 2-3 Touch History</th>
                </tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        </body></html>
        """

    msg.set_content("Please view this Triple EMA Scanner digest in an HTML-capable email client.")
    msg.add_alternative(html_body, subtype="html")

    if alerts:
        export_cols = [
            "symbol", "name", "conviction_score", "verdict", "signal_status", "radar",
            "ema_hit", "close", "ema_value", "dist_pct", "rsi_14", "rvol",
            "last_3_win_rate", "last_3_avg_mfe", "last_3_avg_mae",
            "invalidation_px", "target_px", "rr_ratio", "profit_guidance", "conclusion_1_summary",
        ]
        df_csv = pd.DataFrame([{c: a.get(c) for c in export_cols} for a in alerts])
        buf = io.StringIO()
        df_csv.to_csv(buf, index=False)
        msg.add_attachment(
            buf.getvalue().encode("utf-8"),
            maintype="text",
            subtype="csv",
            filename="triple_ema_alerts.csv",
        )

    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=20) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=20) as server:
                server.starttls()
                server.login(user, password)
                server.send_message(msg)
        return True, f"Email digest sent to {recipient} ({len(alerts)} alerts)."
    except Exception as exc:
        return False, f"Email failed: {exc}"
