"""Automated Weekly Dispatcher for BOTH Locked Playbooks + Zerodha/Dhan Order Sizing.

Scans:
  1. NIFTY 50 + NIFTY NEXT 50 (Combined) -> ±2.0%, >=10%, Pool ÷ 4, +12%/-15%, NIFTYBEES
  2. NIFTY MIDCAP 150                     -> ±3.0%, >=18%, Pool ÷ 5, +13%/-20%, MID150BEES
  3. Open Habit D Trades across BOTH sleeves (Initial SL / Step-1 Book / Trail SL exits)

Calculates exact share quantities to BUY, 50% GTT limit sell quantity/price,
and exact NIFTYBEES / MID150BEES units to SELL, and sends to Telegram and/or Email.

Run manually or schedule via GitHub Actions / Windows Task Scheduler (every Friday at 3:10 PM IST)
after saving your Telegram / Email credentials in Tab 5 of the app.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta

from alerts import (
    fetch_etf_live_price,
    load_alert_settings,
    send_email_alerts,
    send_habit_d_telegram_alerts,
    send_telegram_alerts,
    send_telegram_text,
)
from cloud_sync import is_github_sync_enabled, sync_all_from_github
from config import get_strategy_profile
from data_manager import (
    IST,
    effective_week_close_date,
    fetch_nse_trading_holidays,
    get_current_week_holiday_notice,
    get_holiday_source_status,
)
from scanner_service import scan_stock_universe
from trade_tracker import (
    TradesFileCorruptedError,
    allocate_sniper_slots,
    evaluate_habit_d_trade,
    load_portfolio_budget,
    load_trade_weekly_df,
    load_trades,
)


def _scan_playbook_sleeve(
    universe_name: str,
    all_trades: list[dict],
    etf_prices: dict[str, float | None],
    settings: dict,
    *,
    include_atr_near: bool = False,
    force_refresh: bool = False,
    send_empty: bool = True,
) -> None:
    prof = get_strategy_profile(universe_name)
    pb_key = str(prof["key"])
    idle_sym = str(prof["idle_vehicle"])
    budget = load_portfolio_budget(playbook_key=pb_key)

    res = scan_stock_universe(
        universe_name=universe_name,
        zone_pct=float(prof["zone_pct"]),
        min_swing_away_pct=float(prof["min_swing_pct"]),
        scan_mode="HYBRID",
        include_atr_near_miss=include_atr_near,
        force_refresh=force_refresh,
    )
    enriched_alerts, slot_summary = allocate_sniper_slots(
        res["alerts"],
        open_trades=all_trades,
        total_pool_inr=float(budget["total_pool_inr"]),
        universe_name=universe_name,
        divisor=int(prof["pool_divisor"]),
        sniper_only=True,
        compound_realized_pnl=True,
        playbook_key=pb_key,
    )
    sniper_buys = [
        a
        for a in enriched_alerts
        if a.get("is_sniper") and a.get("verdict") in {"CONFIRMED BUY", "LIVE WATCH"}
    ]
    stale_cnt = int(res.get("stale_count") or 0)
    if stale_cnt > 0:
        stale_preview = ", ".join((res.get("stale_symbols") or [])[:6])
        warn_txt = f"⚠️ STALE DATA ({universe_name}): {stale_cnt} symbol(s) skipped — final week bar missing ({stale_preview})."
        print(warn_txt)
        if settings.get("telegram_bot_token") and settings.get("telegram_chat_id"):
            send_telegram_text(warn_txt, settings)

    if not sniper_buys and stale_cnt > 0:
        msg_inc = (
            f"ℹ️ {universe_name}: 0 qualifying setups among fresh stocks, "
            f"BUT {stale_cnt} symbol(s) were skipped as stale — re-check after final-week data arrives."
        )
        print(msg_inc)
        if send_empty and settings.get("telegram_bot_token") and settings.get("telegram_chat_id"):
            send_telegram_text(msg_inc, settings)
        return

    if not sniper_buys and not send_empty:
        print(f"[{universe_name}] 0 Sniper setups today — idle cash stays in {idle_sym}.")
        return

    lbl = f"{universe_name} ({prof['label']} · Pool ÷ {slot_summary['pool_divisor']})"
    if settings.get("telegram_bot_token") and settings.get("telegram_chat_id"):
        ok, msg = send_telegram_alerts(
            lbl,
            sniper_buys,
            settings,
            res.get("nifty_regime"),
            etf_prices=etf_prices,
        )
        print(f"[{universe_name} TG] {ok}: {msg}")

    if settings.get("email_enabled") and settings.get("smtp_user") and settings.get("email_to"):
        ok_e, msg_e = send_email_alerts(lbl, sniper_buys, settings, res.get("nifty_regime"))
        print(f"[{universe_name} EMAIL] {ok_e}: {msg_e}")


def should_run_scheduled_check(now_ist: datetime | None = None) -> tuple[bool, str]:
    """Return (True, reason) only on the week's effective NSE close day (Friday, or Thursday if Friday is an NSE holiday)."""
    now = now_ist or datetime.now(IST)
    today_d = now.date()
    if today_d.weekday() > 4:
        return False, f"Skipping scheduled run on {today_d}: weekend market closed."
    week_fri = today_d + timedelta(days=(4 - today_d.weekday()))
    hols = fetch_nse_trading_holidays(force_refresh=False)
    eff_close_d, hol_desc = effective_week_close_date(week_fri, hols)
    if today_d == eff_close_d:
        notice = get_current_week_holiday_notice(now_ist=now)
        return True, notice or f"Regular Friday close ({today_d})."
    why = f"Friday {week_fri} is {hol_desc}" if hol_desc else f"effective week close is {eff_close_d}"
    return False, f"Skipping scheduled run on {today_d} ({why})."


def main() -> None:
    parser = argparse.ArgumentParser(description="Send Dual-Playbook Sniper + Order Qty + Habit D alerts.")
    parser.add_argument("--universe", choices=["BOTH", "LARGE_NEXT50", "MIDCAP_150"], default="BOTH", help="Which playbook(s) to scan")
    parser.add_argument("--include-atr-near", action="store_true", help="Include ATR near-miss 200W setups.")
    parser.add_argument("--force-refresh", action="store_true", help="Force refresh market data cache.")
    parser.add_argument("--always-send-trades", action="store_true", help="Send Habit D open trade status even if no trigger today.")
    parser.add_argument("--skip-empty", action="store_true", help="Do not send a message when 0 Snipers match.")
    parser.add_argument("--holiday-aware", action="store_true", help="Run only on the week's effective NSE closing day (Thursday if Friday is a holiday).")
    args = parser.parse_args()

    if args.holiday_aware:
        ok_day, day_msg = should_run_scheduled_check()
        print(day_msg)
        if not ok_day:
            return

    if is_github_sync_enabled():
        ok_gh, msg_gh = sync_all_from_github()
        print(f"GitHub Cloud Sync: {'OK' if ok_gh else 'WARN'} - {msg_gh}")

    settings = load_alert_settings()
    has_tg = bool(settings.get("telegram_bot_token") and settings.get("telegram_chat_id"))
    has_em = bool(settings.get("email_enabled") and settings.get("smtp_user") and settings.get("email_to"))
    if not has_tg and not has_em:
        raise SystemExit("Please save Telegram Bot Token + Chat ID or Email SMTP credentials in Tab 5 (Settings) first.")

    hol_fb, hol_msg = get_holiday_source_status()
    if hol_fb:
        print(f"[HOLIDAY WARNING] {hol_msg}")
        if has_tg:
            send_telegram_text(f"⚠️ NSE HOLIDAY WARNING: {hol_msg}", settings)

    etf_prices = {
        "NIFTYBEES": fetch_etf_live_price("NIFTYBEES"),
        "MID150BEES": fetch_etf_live_price("MID150BEES"),
    }
    print(f"Live ETF quotes: NIFTYBEES={etf_prices['NIFTYBEES']}, MID150BEES={etf_prices['MID150BEES']}")

    try:
        all_trades = load_trades()
    except TradesFileCorruptedError as exc:
        err_msg = f"🚨 CORRUPT TRADE FILE: {exc} Position sizing & Habit D checks halted."
        print(err_msg)
        if has_tg:
            send_telegram_text(err_msg, settings)
        return
    open_trades = [t for t in all_trades if t.get("status") != "CLOSED"]

    universes = []
    if args.universe in ("BOTH", "LARGE_NEXT50"):
        universes.append("NIFTY 50 + NIFTY NEXT 50 (Combined)")
    if args.universe in ("BOTH", "MIDCAP_150"):
        universes.append("NIFTY MIDCAP 150")

    for uni in universes:
        _scan_playbook_sleeve(
            uni,
            all_trades=all_trades,
            etf_prices=etf_prices,
            settings=settings,
            include_atr_near=args.include_atr_near,
            force_refresh=args.force_refresh,
            send_empty=not args.skip_empty,
        )

    if open_trades:
        evals = [evaluate_habit_d_trade(t, load_trade_weekly_df(t["symbol"], t.get("asset_type", "STOCK"))) for t in open_trades]
        actionable = [e for e in evals if any(k in e["action_status"] for k in ("BOOK 50%", "EXIT", "WATCH FRIDAY", "STALE DATA"))]
        to_send = evals if (args.always_send_trades or actionable) else []
        if to_send and has_tg:
            ok, msg = send_habit_d_telegram_alerts(to_send, settings)
            print(f"[HABIT D TG] {ok}: {msg}")
        else:
            print(f"[HABIT D] {len(evals)} open trade(s) checked — no Step-1 Book or SL trigger today.")
    else:
        print("[HABIT D] No open trades logged in data/my_trades.json.")


if __name__ == "__main__":
    main()
