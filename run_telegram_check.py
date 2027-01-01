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
from etf_rotation import (
    EtfPortfolioCorruptedError,
    IDLE_ETF as ETF_ROT_IDLE_ETF,
    compute_etf_portfolio_metrics,
    evaluate_etf_position,
    fetch_latest_etf_price,
    load_etf_portfolio,
    scan_etf_rotation_watchlist,
    send_etf_rotation_telegram_alerts,
)
from trade_tracker import (
    TradesFileCorruptedError,
    allocate_sniper_slots,
    evaluate_habit_d_trade,
    load_portfolio_budget,
    load_trade_weekly_df,
    load_trades,
    validate_trade_record,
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
    watch_only_mode: bool = False,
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

    prefix = "👀 WATCH ONLY · " if watch_only_mode else ""
    lbl = f"{prefix}{universe_name} ({prof['label']} · Pool ÷ {slot_summary['pool_divisor']})"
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
    parser.add_argument("--daily-watch", action="store_true", help="Mon–Fri mode: skip weekends/NSE holidays; tag non-close days as WATCH ONLY (DO NOT BUY).")
    parser.add_argument("--skip-etf-rotation", action="store_true", help="Skip ETF Rotation (All-32 · Pool ÷ 4 · Ride 50W) Telegram check.")
    args = parser.parse_args()

    watch_only_mode = False
    eff_close_note = ""
    if args.holiday_aware:
        ok_day, day_msg = should_run_scheduled_check()
        print(day_msg)
        if not ok_day:
            return
    elif args.daily_watch:
        now_d = datetime.now(IST).date()
        hols = fetch_nse_trading_holidays(force_refresh=False)
        if now_d.weekday() > 4:
            print(f"Skipping daily-watch run on {now_d}: weekend market closed.")
            return
        if now_d in hols:
            print(f"Skipping daily-watch run on {now_d}: NSE holiday ({hols[now_d]}).")
            return
        ok_close, close_msg = should_run_scheduled_check()
        watch_only_mode = not ok_close
        eff_close_note = close_msg

    if is_github_sync_enabled():
        ok_gh, msg_gh = sync_all_from_github()
        print(f"GitHub Cloud Sync: {'OK' if ok_gh else 'WARN'} - {msg_gh}")

    settings = load_alert_settings()
    has_tg = bool(settings.get("telegram_bot_token") and settings.get("telegram_chat_id"))
    has_em = bool(settings.get("email_enabled") and settings.get("smtp_user") and settings.get("email_to"))
    if not has_tg and not has_em:
        raise SystemExit("Please save Telegram Bot Token + Chat ID or Email SMTP credentials in Tab 5 (Settings) first.")

    fetch_nse_trading_holidays(force_refresh=False)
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

    if args.daily_watch and has_tg:
        if watch_only_mode:
            week_fri = datetime.now(IST).date() + timedelta(days=(4 - datetime.now(IST).date().weekday()))
            eff_d, _ = effective_week_close_date(week_fri, fetch_nse_trading_holidays(force_refresh=False))
            send_telegram_text(
                f"👀 MID-WEEK WATCH ONLY — DO NOT BUY/SELL\n"
                f"Today is a radar preview only. Wait for final weekly close on {eff_d.strftime('%a, %d %b %Y')} (3:10 PM IST) before placing any order.",
                settings,
            )
        else:
            send_telegram_text(
                f"🎯 ACTION DAY — FINAL WEEKLY CLOSE\n{eff_close_note or 'Place confirmed orders based on today’s closing tickets.'}",
                settings,
            )

    for uni in universes:
        _scan_playbook_sleeve(
            uni,
            all_trades=all_trades,
            etf_prices=etf_prices,
            settings=settings,
            include_atr_near=args.include_atr_near,
            force_refresh=args.force_refresh,
            send_empty=not args.skip_empty,
            watch_only_mode=watch_only_mode,
        )

    if open_trades:
        valid_open_trades: list[dict] = []
        invalid_notes: list[str] = []
        for t in open_trades:
            ok_t, reason_t = validate_trade_record(t)
            if ok_t:
                valid_open_trades.append(t)
            else:
                sym_t = t.get("symbol", "UNKNOWN") if isinstance(t, dict) else "UNKNOWN"
                invalid_notes.append(f"{sym_t}: {reason_t}")
        if invalid_notes:
            inv_msg = f"⚠️ INVALID TRADE(S) SKIPPED ({len(invalid_notes)}): " + "; ".join(invalid_notes[:5])
            print(inv_msg)
            if has_tg:
                send_telegram_text(inv_msg, settings)

        evals = [evaluate_habit_d_trade(t, load_trade_weekly_df(t["symbol"], t.get("asset_type", "STOCK"))) for t in valid_open_trades]
        actionable = [e for e in evals if any(k in e["action_status"] for k in ("BOOK 50%", "EXIT", "WATCH FRIDAY", "STALE DATA", "INVALID TRADE"))]
        to_send = evals if (args.always_send_trades or actionable) else []
        if to_send and has_tg:
            ok, msg = send_habit_d_telegram_alerts(to_send, settings)
            print(f"[HABIT D TG] {ok}: {msg}")
        elif valid_open_trades:
            print(f"[HABIT D] {len(evals)} open trade(s) checked — no Step-1 Book or SL trigger today.")
    else:
        print("[HABIT D] No open trades logged in data/my_trades.json.")

    if not args.skip_etf_rotation and has_tg:
        _run_etf_rotation_alert_check(
            settings,
            etf_prices=etf_prices,
            force_refresh=args.force_refresh,
            always_send_trades=args.always_send_trades,
            skip_empty=args.skip_empty,
        )


def _run_etf_rotation_alert_check(
    settings: dict,
    *,
    etf_prices: dict[str, float | None] | None = None,
    force_refresh: bool = False,
    always_send_trades: bool = False,
    skip_empty: bool = False,
) -> None:
    """Scan all 32 ETF Rotation indices (Index values only) + evaluate open ETF trades & send Telegram alert."""
    try:
        pf = load_etf_portfolio()
    except EtfPortfolioCorruptedError as exc:
        err_msg = f"🚨 CORRUPT ETF PORTFOLIO FILE: {exc} ETF Rotation checks halted."
        print(err_msg)
        send_telegram_text(err_msg, settings)
        return

    try:
        scan_res = scan_etf_rotation_watchlist(force_refresh=force_refresh)
        wmap = scan_res.get("weekly_map") or {}
        nb_px = (etf_prices or {}).get(ETF_ROT_IDLE_ETF) or fetch_latest_etf_price(ETF_ROT_IDLE_ETF) or 270.0
        open_raw = [p for p in pf.get("positions", []) if p.get("status") == "OPEN"]
        px_cache: dict[str, float] = {}
        for p in open_raw:
            tk = str(p.get("etf_ticker", "")).upper()
            if tk and tk not in px_cache:
                val = fetch_latest_etf_price(tk)
                if val and val > 0:
                    px_cache[tk] = val
        eval_open = [
            evaluate_etf_position(
                p,
                wmap.get(str(p.get("index_name", "")).upper()),
                px_cache.get(str(p.get("etf_ticker", "")).upper()),
            )
            for p in open_raw
        ]
        metrics = compute_etf_portfolio_metrics(
            pf,
            niftybees_live_px=float(nb_px),
            evaluated_open_positions=eval_open,
        )
        buy_count = int(scan_res.get("buy_count") or 0)
        actionable_open = [
            e
            for e in eval_open
            if any(k in str(e.get("action_status", "")).upper() for k in ("ARM 50W EMA", "EXIT 100%", "WATCH FRIDAY", "NO DATA"))
        ]
        should_send = (
            (buy_count > 0)
            or bool(actionable_open)
            or (float(metrics.get("tax_debt_inr") or 0.0) > 0)
            or always_send_trades
            or (not skip_empty)
        )
        if not should_send:
            print(
                f"[ETF ROTATION] {buy_count} BUY NOW, {len(actionable_open)} actionable open trade(s) — skipped (--skip-empty)."
            )
            return
        ok, msg = send_etf_rotation_telegram_alerts(
            scan_res,
            eval_open,
            metrics,
            settings,
            max_inav_spread_pct=float(pf["settings"].get("max_inav_spread_pct", 0.25)),
        )
        print(f"[ETF ROTATION TG] {ok}: {msg}")
    except Exception as exc:
        err_msg = f"⚠️ ETF ROTATION CHECK ERROR: {exc}"
        print(err_msg)
        send_telegram_text(err_msg, settings)


if __name__ == "__main__":
    main()
