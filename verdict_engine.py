"""Dual-Radar Verdict Engine: EMA proximity (±2%), violent profit-booking extensions, conviction score (0-100), and adviser narration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import (
    DEFAULT_ZONE_PCT,
    HABIT_D_STEP1_PCT,
    HABIT_D_TRAIL_PCT,
    INVALIDATION_BUFFER_PCT,
    get_strategy_profile,
)
from episode_engine import TouchEpisode, detect_rsi_divergence, find_touch_episodes, is_bar_touching_ema
from indicators import classify_ema_stack, find_ema_confluence


def _human_date(iso_str: str) -> str:
    try:
        return pd.Timestamp(iso_str).strftime("%d %b %Y")
    except Exception:
        return iso_str


def _build_simple_history(
    symbol: str,
    ema_period: int,
    episodes: list[TouchEpisode],
) -> tuple[str, list[str], str]:
    """Turn past touch episodes into plain, layman-friendly investor English."""
    if not episodes:
        return (
            f"No earlier completed {ema_period}W EMA touch cycles found yet in available history.",
            [],
            "",
        )

    total = len(episodes)
    bounces = [ep for ep in episodes if ep.mfe_pct >= 10.0]
    bounce_cnt = len(bounces)

    if bounces:
        min_g = min(ep.mfe_pct for ep in bounces)
        max_g = max(ep.mfe_pct for ep in bounces)
        med_g = float(np.median([ep.mfe_pct for ep in bounces]))
        if bounce_cnt == total:
            headline = (
                f"Rebounded in {bounce_cnt} out of {total} past touches (100%) on the {ema_period}W EMA, "
                f"gaining +{min_g:.0f}% to +{max_g:.0f}%."
            )
        else:
            headline = (
                f"Rebounded in {bounce_cnt} out of {total} past touches on the {ema_period}W EMA "
                f"(winning rebounds gained +{min_g:.0f}% to +{max_g:.0f}%)."
            )
        typical_range = f"+{max(10, round(med_g * 0.75)):.0f}% to +{round(med_g * 1.15):.0f}%"
    else:
        worst_d = min(ep.mae_pct for ep in episodes)
        headline = (
            f"None of the last {total} touches on the {ema_period}W EMA produced a +10% rebound "
            f"(dipped up to {worst_d:.0f}%)."
        )
        typical_range = "Uncertain / choppy history"

    bullets: list[str] = []
    for ep in episodes:
        dt_lbl = _human_date(ep.touch_date)
        if ep.mfe_pct >= 10.0:
            dip_note = f" (dipped {ep.mae_pct:.0f}% first)" if ep.mae_pct <= -4.0 else ""
            if ep.return_to_ema_pct is not None and ep.return_to_ema_pct < 0:
                ret_note = f" before pulling back {abs(ep.return_to_ema_pct):.0f}% to EMA"
            elif ep.return_to_ema_pct is not None:
                ret_note = " before returning to EMA"
            else:
                ret_note = " (still trending up)"
            bullets.append(f"{dt_lbl}: Near {ep.ema_at_touch:,.0f} -> Rebounded +{ep.mfe_pct:.0f}%{dip_note}{ret_note}")
        else:
            bullets.append(f"{dt_lbl}: Near {ep.ema_at_touch:,.0f} -> Weak / fell {ep.mae_pct:.0f}%")

    return headline, bullets, typical_range


def _simple_trend_sentence(ema_stack: str, ema_period: int, ema_slope: float, asset_type: str) -> str:
    noun = "Index" if asset_type == "INDEX" else "Stock"
    if ema_stack in {"BULLISH_STACK", "PARTIAL_BULLISH"} and ema_slope > 0.2:
        return f"Clear multi-year uptrend: all EMAs are rising smoothly and supporting the {noun.lower()}."
    if ema_stack in {"BULLISH_STACK", "PARTIAL_BULLISH"}:
        return f"Long-term uptrend intact; {ema_period}W EMA is acting as structural support."
    if ema_stack in {"BEARISH_STACK", "PARTIAL_BEARISH"}:
        return f"Downtrend structure: EMAs are sloping down, so the {ema_period}W EMA can act as resistance."
    return f"Sideways / transition phase around the {ema_period}W EMA."


def compute_relative_strength(
    symbol: str,
    weekly_df: pd.DataFrame,
    eval_pos: int,
    close_px: float,
    nifty_ret_13w: float | None,
    nifty_ret_26w: float | None,
    best_ema: int,
    ema_stack: str,
    ema_slope: float,
    has_vol: bool,
    rvol_adj: float | None,
    close_pos: float,
    deliv_pct: float | None,
) -> tuple[float | None, float | None, str]:
    """Classify relative strength vs NIFTY 50 into LEADER, IN_LINE, ROTATION DIP, or VALUE TRAP."""
    rs_13w: float | None = None
    rs_26w: float | None = None
    rs_label = "N/A"
    if symbol == "NIFTY 50" or (nifty_ret_13w is None and nifty_ret_26w is None):
        return rs_13w, rs_26w, rs_label

    if nifty_ret_13w is not None and eval_pos >= 13:
        c13 = float(weekly_df["Close"].iloc[eval_pos - 13])
        if c13 > 0:
            rs_13w = round((((close_px / c13) - 1.0) * 100.0) - float(nifty_ret_13w), 1)
    if nifty_ret_26w is not None and eval_pos >= 26:
        c26 = float(weekly_df["Close"].iloc[eval_pos - 26])
        if c26 > 0:
            rs_26w = round((((close_px / c26) - 1.0) * 100.0) - float(nifty_ret_26w), 1)

    if rs_26w is not None or rs_13w is not None:
        r26 = rs_26w if rs_26w is not None else (rs_13w or 0.0)
        r13 = rs_13w if rs_13w is not None else r26
        weak_trend = ema_stack in {"BEARISH_STACK", "PARTIAL_BEARISH"} or ema_slope < -0.3
        no_buyer_defense = (
            (has_vol and (rvol_adj or 0.0) < 1.0)
            and (close_pos < 0.45 or (deliv_pct is not None and deliv_pct < 35.0))
        )
        if r26 >= 5.0 or (r13 >= 0.0 and r26 >= 0.0):
            rs_label = "LEADER"
        elif r26 > -8.0 and r13 > -12.0:
            rs_label = "IN_LINE"
        elif (
            (best_ema == 50 and (r26 <= -18.0 or r13 <= -15.0))
            or ((r26 <= -20.0 or r13 <= -15.0) and weak_trend)
            or (r26 <= -25.0 and no_buyer_defense)
            or (r26 <= -32.0)
        ):
            rs_label = "VALUE TRAP"
        else:
            rs_label = "ROTATION DIP"
    return rs_13w, rs_26w, rs_label


def _is_next50_or_midcap_universe(universe_name: str | None) -> bool:
    u = (universe_name or "").upper()
    return any(k in u for k in ("NEXT 50", "MIDCAP", "SMALLCAP", "MICRO", "ALL NSE", "MULTICAP"))


def score_ema_touch_setup(
    *,
    close_px: float,
    low_px: float,
    ema_val: float,
    best_ema: int,
    best_abs_dist: float,
    best_dist_pct: float,
    zone_pct: float,
    ema_stack: str,
    ema_slope: float,
    prior_trend: str = "SIDEWAYS",
    rs_label: str,
    rs_13w: float | None,
    rs_26w: float | None,
    confluence_pairs: list[str],
    sector_tailwind: str | None,
    close_pos: float,
    lower_wick: float,
    upper_wick: float,
    is_green: bool,
    rsi_val: float | None,
    rsi_diff_1w: float,
    divergence: str,
    has_vol: bool,
    rvol_adj: float | None,
    deliv_pct: float | None,
    atr_14: float | None,
    lookback_52w: float,
    overhead_emas: list[float],
    approaching_from_below: bool,
    last_3: list[TouchEpisode],
    fatigue_3y: int,
    touch_mode: str,
    bar_is_live: bool,
    prior_closed_in_zone: bool,
    is_bearish_regime: bool,
    universe_name: str = "NIFTY 50",
    step1_pct: float = HABIT_D_STEP1_PCT,
    is_first_touch_of_cycle: bool = True,
    episode_week_num: int = 1,
    episode_start_date: str | None = None,
    min_swing_away_pct: float = 10.0,
) -> dict[str, Any]:
    """Shared 5-pillar scorer and verdict rules used by both live scanner and historical backtest."""
    atr_stop = ema_val - (1.0 * atr_14) if atr_14 else ema_val * (1.0 - INVALIDATION_BUFFER_PCT / 100.0)
    pct_stop = ema_val * (1.0 - INVALIDATION_BUFFER_PCT / 100.0)
    invalidation_px = round(min(pct_stop, max(atr_stop, low_px * 0.99)), 2)
    invalidation_note = f"Weekly close below {invalidation_px:,.2f} (-{((close_px - invalidation_px) / close_px * 100):.1f}%)"

    if overhead_emas and approaching_from_below:
        target_px = round(min(overhead_emas), 2)
    else:
        target_px = round(float(lookback_52w), 2)

    upside_pct = ((target_px / close_px) - 1.0) * 100.0 if close_px > 0 else 0.0
    risk_pct = ((close_px - invalidation_px) / close_px) * 100.0 if close_px > invalidation_px else 1.0
    rr_ratio = round(upside_pct / max(risk_pct, 0.5), 2)

    # 1. Layer-1 Trend & EMA Depth (35 pts)
    if ema_stack == "BULLISH_STACK":
        p1 = 18
    elif ema_stack == "PARTIAL_BULLISH":
        p1 = 11
    elif ema_stack in {"MIXED_STACK", "SINGLE_50W"}:
        p1 = 5
    else:
        p1 = 1

    if best_ema == 200:
        p1 += 12 if ema_slope > 0.3 else (10 if ema_slope > 0.0 else 4)
    elif best_ema == 100:
        p1 += 10 if ema_slope > 0.3 else (8 if ema_slope > 0.0 else 3)
    else:
        p1 += 5 if ema_slope > 0.3 else (3 if ema_slope > 0.0 else 0)

    if confluence_pairs or (sector_tailwind and "SUPPORT" in sector_tailwind):
        p1 += 3
    if ema_slope < -0.2:
        p1 -= 4
    if ema_stack not in {"BULLISH_STACK", "PARTIAL_BULLISH"} and prior_trend == "DOWNTREND":
        p1 -= 2
    p1 = int(min(35, max(0, p1)))

    # 2. Weekly Candle Defense, Touch & Risk-Reward (25 pts)
    if is_green and close_pos >= 0.50:
        p2 = 13
    elif is_green or close_pos >= 0.50:
        p2 = 10
    elif close_pos >= 0.35:
        p2 = 5
    else:
        p2 = 1

    if lower_wick >= 0.30 and close_pos >= 0.50:
        p2 += 4

    if best_abs_dist <= 1.0:
        p2 += 4
    elif best_abs_dist <= zone_pct:
        p2 += 3
    else:
        p2 += 1

    if rr_ratio >= 2.0:
        p2 += 4
    elif rr_ratio >= 1.2:
        p2 += 2
    p2 = int(min(25, max(0, p2)))

    # 3. Execution Guards: 14W RSI, Volume/Delivery & vs NIFTY (25 pts)
    if rsi_val is None:
        rsi_pts = 5
    elif 30.0 <= rsi_val <= 52.0:
        rsi_pts = 10 if (rsi_diff_1w > 0 or is_green) else 8
    elif 52.0 < rsi_val <= 62.0:
        rsi_pts = 6
    elif rsi_val < 30.0:
        rsi_pts = 5 if (lower_wick >= 0.30 or is_green) else 1
    else:
        rsi_pts = 3
    if divergence == "BULLISH_DIVERGENCE":
        rsi_pts = min(10, rsi_pts + 1)
    elif divergence == "BEARISH_DIVERGENCE":
        rsi_pts = max(0, rsi_pts - 2)

    rs_pts = 5 if rs_label in {"LEADER", "ROTATION DIP"} else (3 if rs_label in {"IN_LINE", "N/A"} else 0)

    buyer_candle = is_green or (lower_wick >= 0.35 and close_pos >= 0.55)
    if has_vol and rvol_adj is not None:
        if rvol_adj >= 1.1:
            rvol_pts = 6 if buyer_candle else 2
        elif rvol_adj >= 0.70:
            rvol_pts = 4
        else:
            rvol_pts = 2

        if deliv_pct is not None:
            deliv_pts = 4 if deliv_pct >= 50.0 else (2 if deliv_pct >= 35.0 else 0)
            vol_pts = min(10, rvol_pts + deliv_pts)
        else:
            vol_pts = min(10, round((rvol_pts / 6.0) * 10.0))
    else:
        vol_pts = 0

    p3 = int(min(25, max(0, rsi_pts + rs_pts + vol_pts)))

    # 4. Past Rebound Track Record (15 pts)
    if last_3:
        wins = sum(1 for ep in last_3 if ep.mfe_pct >= 10.0 and getattr(ep, "hit_10_cleanly", True))
        win_rate_last3 = wins / len(last_3)
        avg_mae = float(np.mean([ep.mae_pct for ep in last_3]))
        p4 = round(win_rate_last3 * 11)
        if avg_mae > -7.0:
            p4 += 2
        elif avg_mae > -11.0:
            p4 += 1
    else:
        p4 = 7

    if fatigue_3y <= 2:
        p4 += 2
    elif fatigue_3y >= 4:
        p4 = max(0, p4 - 2)
    p4 = int(min(15, max(0, p4)))

    if has_vol and rvol_adj is not None:
        conviction = int(min(100, max(0, p1 + p2 + p3 + p4)))
    else:
        raw_90 = p1 + p2 + rsi_pts + rs_pts + p4
        conviction = int(min(100, max(0, round((raw_90 / 90.0) * 100))))

    rsi_str = f"{rsi_val:.1f}" if rsi_val is not None else "N/A"
    rvol_str = f"{rvol_adj:.2f}x" if rvol_adj is not None else "No-Vol Mode"
    deliv_str = f"{deliv_pct:.1f}% deliv" if deliv_pct is not None else "no delivery feed"
    rs_str = f"{rs_label} ({rs_26w:+.1f}% 6M vs NIFTY)" if rs_26w is not None else rs_label
    past_str = f"{sum(1 for ep in last_3 if ep.mfe_pct >= 10.0)}/{len(last_3)} bounced" if last_3 else "No prior cycle"
    score_breakdown = [
        {"Factor": "1. Layer-1 Trend & EMA Depth", "Earned": p1, "Max": 35, "Detail": f"{ema_stack.replace('_', ' ').title()}, {best_ema}W slope {ema_slope:+.2f}%"},
        {"Factor": "2. Candle Defense, Touch & R:R", "Earned": p2, "Max": 25, "Detail": f"{'Green' if is_green else 'Red'} ({close_pos:.0%} close), R:R {rr_ratio:.2f}:1"},
        {"Factor": "3. Guards (RSI, Vol/Deliv, NIFTY)", "Earned": p3, "Max": 25 if has_vol else 15, "Detail": f"RSI {rsi_str} | {rvol_str} ({deliv_str}) | {rs_str}"},
        {"Factor": "4. Past Rebound History", "Earned": p4, "Max": 15, "Detail": f"{past_str} ({fatigue_3y} touches in 3Y)"},
    ]

    vol_low = has_vol and (rvol_adj is not None and rvol_adj < 0.85)
    severe_laggard = rs_label == "VALUE TRAP"
    poor_rr = rr_ratio < 1.2
    strong_candle = is_green or (close_pos >= 0.50)
    is_a_plus = (ema_stack == "BULLISH_STACK") and (best_ema in {100, 200}) and (ema_slope > 0.0)
    is_a_50 = (ema_stack == "BULLISH_STACK") and (best_ema == 50) and (ema_slope > 0.0)
    is_partial_deep = (ema_stack == "PARTIAL_BULLISH") and (best_ema in {100, 200}) and (ema_slope > 0.0)
    is_200w_sniper = (ema_stack == "BULLISH_STACK") and (best_ema == 200) and (ema_slope > 0.0) and strong_candle and (not severe_laggard)
    is_next_or_mid = _is_next50_or_midcap_universe(universe_name)

    # Layer-1 Primary Verdict Engine + Execution Safety Guards
    if rsi_val is not None and rsi_val > 70.0:
        verdict = "PARTIAL PROFIT BOOK (Trim 25-50%)"
    elif ema_slope < -0.3 and best_dist_pct < 0 and rsi_val is not None and rsi_val >= 55.0 and (vol_low or upper_wick >= 0.35):
        verdict = "PARTIAL PROFIT BOOK (Trim 25-50%)"
    elif (
        (ema_stack in {"BEARISH_STACK", "PARTIAL_BEARISH"} and ema_slope < 0.0 and close_pos < 0.45 and not is_200w_sniper)
        or (approaching_from_below and not is_green and close_pos < 0.35)
        or (rsi_val is not None and rsi_val < 28.0 and not (is_green or (lower_wick >= 0.30 and close_pos >= 0.50)))
    ):
        verdict = "AVOID / BREAKDOWN RISK"
    elif best_ema == 200 and not is_first_touch_of_cycle:
        verdict = "HOLD / TRAIL"
    elif bar_is_live and not prior_closed_in_zone:
        verdict = "LIVE WATCH"
    elif is_200w_sniper and (rsi_val is None or rsi_val <= 60.0):
        # Strict Bullish Stack Sniper Rule: 50W > 100W > 200W + Rising 200W + Green/Strong Close >=50% + Not Value Trap
        verdict = "CONFIRMED BUY"
    elif (not is_next_or_mid) and is_a_plus:
        # On NIFTY 50 / Large-Caps, A+ Rising 100W/200W (Not Value Trap) hits 75.2%
        if not severe_laggard and (rsi_val is None or rsi_val <= 60.0):
            verdict = "CONFIRMED BUY"
        else:
            verdict = "BUY ON DIP (Staggered)"
    elif is_next_or_mid and (is_a_plus or is_partial_deep):
        # On Next 50 / Midcaps, 100W & quiet-close 200W are staggered dip-buys (200W Sniper above gets CONFIRMED BUY)
        if rsi_val is None or rsi_val <= 55.0:
            verdict = "BUY ON DIP (Staggered)"
        else:
            verdict = "HOLD / TRAIL"
    elif is_partial_deep:
        if rsi_val is None or rsi_val <= 52.0:
            verdict = "BUY ON DIP (Staggered)"
        else:
            verdict = "HOLD / TRAIL"
    elif is_a_50:
        if rsi_val is None or rsi_val <= 50.0:
            verdict = "BUY ON DIP (Staggered)"
        else:
            verdict = "HOLD / TRAIL"
    elif best_ema == 200 and (rsi_val is not None and rsi_val < 42.0) and is_green and close_pos >= 0.55 and not severe_laggard:
        verdict = "BUY ON DIP (Staggered)"
    else:
        verdict = "HOLD / TRAIL"

    if best_ema == 200 and not is_first_touch_of_cycle and verdict == "HOLD / TRAIL":
        ep_dt = f" started {episode_start_date}" if episode_start_date else ""
        profit_guidance = f"Wait for ≥{min_swing_away_pct:.0f}% swing reset above 200W EMA before a new Sniper entry."
        why_verdict_text = (
            f"Repeat 200W touch (Week {episode_week_num} of active cycle{ep_dt}) — skipped by First-Touch Sniper rule "
            f"to avoid choppy multi-week consolidations."
        )
    elif verdict == "CONFIRMED BUY":
        profit_guidance = f"Target ~{target_px:,.2f} (+{upside_pct:.1f}%); trim partial if price stretches +25% above 50W EMA."
        deliv_note = f" | {deliv_pct:.0f}% delivery" if deliv_pct is not None else ""
        caution_rr = f" (note tight R:R {rr_ratio:.1f}:1)" if poor_rr else ""
        candle_txt = "green" if is_green else ("strong" if strong_candle else "quiet/red pullback")
        why_verdict_text = (
            f"Layer-1 A+ rising {best_ema}W EMA with {candle_txt} close ({close_pos:.0%}){caution_rr}. "
            f"Guards: RSI {rsi_str}, {rvol_str}{deliv_note}, {rs_label}."
        )
    elif verdict == "BUY ON DIP (Staggered)":
        profit_guidance = "Buy 40-50% now near EMA; add balance only on a green weekly follow-through."
        if severe_laggard:
            lag_val = rs_26w if rs_26w is not None else (rs_13w or 0.0)
            why_verdict_text = f"VALUE TRAP caution: lagging NIFTY by {lag_val:+.1f}% at {best_ema}W EMA — check news/results and wait for green reversal."
        elif is_a_plus and not strong_candle:
            why_verdict_text = f"Layer-1 A+ rising {best_ema}W EMA, waiting for green/strong weekly close (closed at {close_pos:.0%}) — scale in staggered."
        else:
            why_verdict_text = f"Pullback to rising {best_ema}W EMA (RSI {rsi_str}, {rvol_str}) — accumulate in 2 tranches."
    elif verdict == "LIVE WATCH":
        profit_guidance = "No mid-week entry — wait for Friday 3:15-3:30 PM IST close."
        why_verdict_text = f"Mid-week touch at {best_ema}W EMA (RSI {rsi_str}, {rvol_str}) — wait for Friday close."
    elif verdict == "PARTIAL PROFIT BOOK (Trim 25-50%)":
        profit_guidance = "Trim 25-50% into strength / overhead EMA resistance; trail stop under prior week low."
        why_verdict_text = f"Overbought or overhead {best_ema}W EMA resistance (RSI {rsi_str}) — trim 25-50%."
    elif verdict == "AVOID / BREAKDOWN RISK":
        profit_guidance = "Stay out until price reclaims the EMA on a green weekly close."
        why_verdict_text = f"Falling EMA breakdown / weak close ({close_pos:.0%}, RSI {rsi_str}) — avoid catching falling knife."
    else:
        profit_guidance = f"Hold existing shares and trail weekly-close stop below {invalidation_px:,.2f}."
        why_verdict_text = f"Trend-holding / neutral setup at {best_ema}W EMA (RSI {rsi_str}) — hold existing position, wait for pullback."

    return {
        "conviction": conviction,
        "score_breakdown": score_breakdown,
        "verdict": verdict,
        "why_verdict_text": why_verdict_text,
        "profit_guidance": profit_guidance,
        "invalidation_px": invalidation_px,
        "invalidation_note": invalidation_note,
        "habit_d_step1_px": round(close_px * (1.0 + step1_pct / 100.0), 2),
        "target_px": target_px,
        "rr_ratio": rr_ratio,
    }


def _build_execution_plan(
    *,
    symbol: str,
    verdict: str,
    pattern_tier: str,
    rs_label: str,
    rs_26w: float | None,
    rs_13w: float | None,
    best_ema: int,
    ema_val: float,
    close_px: float,
    close_pos: float,
    is_green: bool,
    rvol_adj: float | None,
    deliv_pct: float | None,
    rsi_val: float | None,
    invalidation_px: float,
    target_px: float,
    past_win_rate: float | None,
    best_dist_pct: float,
    rr_ratio: float | None,
    step1_pct: float = HABIT_D_STEP1_PCT,
    trail_pct: float = HABIT_D_TRAIL_PCT,
) -> tuple[str, str, str, list[str]]:
    """Build crisp, non-wavering trade execution command, headline, advice, and guard badges."""
    close_pct = round(close_pos * 100)
    lag_val = rs_26w if rs_26w is not None else (rs_13w or 0.0)
    rsi_txt = f"{rsi_val:.1f}" if rsi_val is not None else "N/A"
    upside_pct = ((target_px / close_px) - 1.0) * 100.0 if (close_px > 0 and target_px > close_px) else 0.0
    risk_pct = ((close_px - invalidation_px) / close_px) * 100.0 if close_px > invalidation_px else 0.0

    # Execution Guard Badges (RSI, Vol, Delivery, vs NIFTY)
    guards: list[str] = []
    if rsi_val is not None:
        if 30.0 <= rsi_val <= 52.0:
            guards.append(f"RSI {rsi_txt} ✓")
        elif rsi_val < 30.0:
            guards.append(f"⚠ RSI {rsi_txt} (Oversold)")
        elif rsi_val > 70.0:
            guards.append(f"⚠ RSI {rsi_txt} (Overbought)")
        else:
            guards.append(f"RSI {rsi_txt}")
    if rvol_adj is not None:
        guards.append(f"Vol {rvol_adj:.2f}x {'✓' if rvol_adj >= 1.1 else '(Quiet)'}")
    if deliv_pct is not None:
        guards.append(f"Delivery {deliv_pct:.0f}% {'✓' if deliv_pct >= 50.0 else '(Low)' if deliv_pct < 35.0 else ''}".strip())
    if rs_label == "VALUE TRAP":
        guards.append(f"⚠ VALUE TRAP ({lag_val:+.0f}% vs NIFTY)")
    elif rs_label in {"LEADER", "ROTATION DIP"}:
        guards.append(f"{rs_label} ✓")
    elif rs_label and rs_label != "N/A":
        guards.append(f"vs NIFTY: {rs_label}")
    if rr_ratio is not None and rr_ratio < 1.2 and "BUY" in verdict:
        guards.append(f"⚠ Tight R:R {rr_ratio:.1f}:1")

    if verdict == "FULL PROFIT BOOK / EXIT":
        cmd = f"EXIT / BOOK FULL PROFITS at {close_px:,.2f} | Wait for pullback to 50W EMA ({ema_val:,.2f})"
        return (
            "EXIT / BOOK FULL PROFITS",
            f"Stretched {best_dist_pct:+.1f}% above 50W EMA with climax reversal. Lock full profits; do NOT buy here.",
            cmd,
            guards,
        )

    if verdict == "PARTIAL PROFIT BOOK (Trim 25-50%)":
        cmd = f"TRIM 25–50% near {close_px:,.2f} | Trail Stop: Weekly close < {invalidation_px:,.2f}"
        return (
            "BOOK 25–50% PARTIAL PROFITS",
            f"Extended or hitting overhead {best_ema}W EMA resistance ({best_dist_pct:+.1f}%). Trim 25–50% and trail remaining shares.",
            cmd,
            guards,
        )

    if verdict == "AVOID / BREAKDOWN RISK":
        cmd = f"NO TRADE (STAY OUT) | Re-check only if weekly close reclaims {ema_val:,.2f}"
        return (
            "AVOID — STAY OUT",
            f"Weak weekly close ({close_pct}% of range) on falling structure near {ema_val:,.2f}. Wait for a strong green reclaim.",
            cmd,
            guards,
        )

    if verdict == "LIVE WATCH":
        cmd = f"WAIT FOR FRIDAY 3:15 PM CLOSE near {ema_val:,.2f} | Planned SL: < {invalidation_px:,.2f}"
        return (
            "WAIT FOR FRIDAY CLOSE",
            f"Mid-week touch at {best_ema}W EMA ({ema_val:,.2f}). Do not chase intra-week; act only if Friday holds strong.",
            cmd,
            guards,
        )

    if verdict == "HOLD / TRAIL":
        cmd = f"HOLD EXISTING · NO FRESH BUY | Trail Stop: Weekly close < {invalidation_px:,.2f}"
        return (
            "HOLD EXISTING — WAIT FOR DIP",
            f"{pattern_tier} near {best_ema}W EMA ({ema_val:,.2f}). Existing holders trail stop < {invalidation_px:,.2f}; fresh buyers wait.",
            cmd,
            guards,
        )

    if verdict == "CONFIRMED BUY":
        step1_px = round(close_px * (1.0 + step1_pct / 100.0), 2)
        strong_candle = is_green or (close_pos >= 0.50)
        if strong_candle:
            cmd = (
                f"BUY FULL SIZE at {close_px:,.2f} (EMA {ema_val:,.2f}) | SL: < {invalidation_px:,.2f} (-{risk_pct:.1f}%) "
                f"| Habit D: Book 50% at {step1_px:,.2f} (+{step1_pct:.0f}%), Trail 50% (-{trail_pct:.0f}% Peak)"
            )
            return (
                "BUY FULL SIZE (Layer-1 A+ Confirmed)",
                f"Bullish rising {best_ema}W EMA ({ema_val:,.2f}) with {'green' if is_green else 'strong'} close ({close_pct}%).",
                cmd,
                guards,
            )
        cmd = (
            f"BUY 50–70% at {close_px:,.2f} (EMA {ema_val:,.2f}) | SL: < {invalidation_px:,.2f} (-{risk_pct:.1f}%) "
            f"| Habit D: Book 50% at {step1_px:,.2f} (+{step1_pct:.0f}%), Trail 50% (-{trail_pct:.0f}% Peak)"
        )
        return (
            "CONFIRMED BUY (Entry Right on Rising EMA)",
            f"Bullish rising {best_ema}W EMA ({ema_val:,.2f}) — quiet pullback close ({close_pct}%) right at support.",
            cmd,
            guards,
        )

    # BUY ON DIP (Staggered)
    step1_px = round(close_px * (1.0 + step1_pct / 100.0), 2)
    if rs_label == "VALUE TRAP":
        cmd = f"WAIT FOR GREEN REVERSAL > {ema_val:,.2f} (Check News/Results) | Max Size: 25–40% | SL: < {invalidation_px:,.2f}"
        return (
            "CAUTION: WAIT FOR GREEN WEEK",
            f"On rising {best_ema}W EMA, but lagging NIFTY ({lag_val:+.1f}%). Verify earnings/news and wait for green candle before buying.",
            cmd,
            guards,
        )

    cmd = (
        f"BUY 40–50% at {close_px:,.2f} (EMA {ema_val:,.2f}) | SL: < {invalidation_px:,.2f} (-{risk_pct:.1f}%) "
        f"| Habit D: Book 50% at {step1_px:,.2f} (+{step1_pct:.0f}%), Trail 50% (-{trail_pct:.0f}% Peak)"
    )
    return (
        "BUY 40–50% NOW (Staggered)",
        f"Rising {best_ema}W EMA support ({ema_val:,.2f}), awaiting green/strong weekly confirmation before full size.",
        cmd,
        guards,
    )


def lookup_rule_backtest_accuracy(
    universe_name: str,
    *,
    ema_stack: str | None,
    ema_period: int,
    ema_slope: float,
    is_sniper: bool,
    radar: str | None = None,
) -> tuple[float | None, str]:
    """Return empirical 10-year +10% rebound accuracy for this exact rule & universe family."""
    if radar == "PROFIT_EXTENSION":
        return None, "Climax Radar"

    u = (universe_name or "").upper()
    is_midcap = "MIDCAP" in u
    is_next_or_mid = any(k in u for k in ("NEXT 50", "MIDCAP", "SMALLCAP", "MICRO", "ALL NSE", "MULTICAP"))
    is_n50 = u == "NIFTY 50"

    is_a_plus = (ema_stack == "BULLISH_STACK") and (ema_period in {100, 200}) and (ema_slope > 0.0)
    is_a_50 = (ema_stack == "BULLISH_STACK") and (ema_period == 50) and (ema_slope > 0.0)

    if is_midcap:
        if is_sniper:
            return 61.3, "61.3% (Mid150 Live 1st-Touch)"
        ref = "Mid150 10Y Hit+13%" if "150" in u else "Ref: Mid150 10Y"
        if ema_period == 200 and ema_slope > 0.0:
            pct = 60.8
        elif is_a_plus and ema_period == 100:
            pct = 57.8
        else:
            pct = 54.4
        return pct, f"{pct:.1f}% ({ref})"

    if is_next_or_mid:
        if is_sniper:
            return 64.5, "64.5% (N50+Next50 Live 1st-Touch)"
        ref = "Next50 10Y Hit+12%" if "NEXT 50" in u else "Ref: Next50 10Y"
        if ema_period == 200 and ema_slope > 0.0:
            pct = 63.1
        elif is_a_plus and ema_period == 100:
            pct = 54.9
        elif is_a_50:
            pct = 54.7
        else:
            pct = 57.8
        return pct, f"{pct:.1f}% ({ref})"

    if is_sniper:
        return 64.5, "64.5% (N50+Next50 Live 1st-Touch)"
    ref = "N50 10Y Hit+12%" if is_n50 else "Ref: N50 10Y"
    if is_a_plus and ema_period == 200:
        pct = 64.4
    elif is_a_plus and ema_period == 100:
        pct = 60.0
    elif is_a_50:
        pct = 58.4
    else:
        pct = 56.0
    return pct, f"{pct:.1f}% ({ref})"


def evaluate_asset(
    symbol: str,
    display_name: str,
    weekly_df: pd.DataFrame,
    meta: dict[str, Any],
    is_live_week: bool,
    zone_pct: float = DEFAULT_ZONE_PCT,
    min_swing_away_pct: float = 10.0,
    scan_mode: str = "HYBRID",  # "HYBRID" or "CLOSED_ONLY"
    include_atr_near_miss: bool = False,
    enable_profit_radar: bool = True,
    nifty_regime: dict[str, Any] | None = None,
    sector_tailwind: str | None = None,
    delivery_info: dict[str, Any] | None = None,
    asset_type: str = "STOCK",  # "STOCK" or "INDEX"
    universe_name: str = "NIFTY 50",
    step1_pct: float = HABIT_D_STEP1_PCT,
    trail_pct: float = HABIT_D_TRAIL_PCT,
) -> dict[str, Any] | None:
    """Evaluate a single stock or NSE index against Radar 1 (±2% EMA) and Radar 2 (Violent Profit-Book).

    Returns a rich alert dict if triggered, or None if not in any active alert zone.
    """
    if weekly_df is None or weekly_df.empty:
        return None
    if bool(weekly_df.attrs.get("is_stale_final_week", False)):
        return None

    eligible_emas: list[int] = meta.get("eligible_emas", [])
    if not eligible_emas:
        return None

    # Pick evaluation bar: latest (live or closed) in HYBRID, last closed bar in CLOSED_ONLY
    if scan_mode == "CLOSED_ONLY" and "IsClosed" in weekly_df.columns:
        closed_df = weekly_df[weekly_df["IsClosed"]]
        if closed_df.empty:
            return None
        eval_idx = closed_df.index[-1]
        bar_is_live = False
    else:
        eval_idx = weekly_df.index[-1]
        bar_is_live = bool(is_live_week and not weekly_df.loc[eval_idx, "IsClosed"])

    row = weekly_df.loc[eval_idx]
    close_px = float(row["Close"])
    low_px = float(row["Low"])
    high_px = float(row["High"])
    rsi_val = float(row["RSI_14"]) if pd.notna(row["RSI_14"]) else None
    rsi_diff_1w = float(row["RSI_Diff_1W"]) if pd.notna(row["RSI_Diff_1W"]) else 0.0
    rsi_diff_3w = float(row["RSI_Diff_3W"]) if pd.notna(row["RSI_Diff_3W"]) else 0.0
    has_vol = bool(meta.get("has_volume", False))
    rvol_adj = float(row["RVOL_Adj"]) if (has_vol and pd.notna(row["RVOL_Adj"])) else None
    rvol_raw = float(row["RVOL_Raw"]) if (has_vol and pd.notna(row["RVOL_Raw"])) else None
    atr_14 = float(row["ATR_14"]) if pd.notna(row["ATR_14"]) else None
    atr_pct = float(row["ATR_14_Pct"]) if pd.notna(row["ATR_14_Pct"]) else None
    close_pos = float(row["Close_Pos"])
    lower_wick = float(row["Lower_Wick_Pct"])
    upper_wick = float(row["Upper_Wick_Pct"])
    is_green = bool(row["Is_Green"])
    weekly_ret = float(row["Weekly_Ret_Pct"]) if pd.notna(row["Weekly_Ret_Pct"]) else 0.0
    open_gap_pct = float(row["Open_Gap_Pct"]) if ("Open_Gap_Pct" in row.index and pd.notna(row["Open_Gap_Pct"])) else 0.0
    abnormal_gap = bool(row["Abnormal_Gap"])

    ema_stack = classify_ema_stack(row, eligible_emas)
    confluence_pairs = find_ema_confluence(row, eligible_emas)

    # Check Radar 1: Closest eligible EMA within ±zone_pct (close first, then wick touch)
    best_ema: int | None = None
    best_abs_dist = float("inf")
    best_dist_pct = 0.0
    wick_dist_pct = 0.0
    touch_mode = "Close Inside Zone"
    trigger_radar = ""

    # Pass A: Weekly Close directly inside ±zone_pct
    for p in eligible_emas:
        d = row.get(f"Dist_{p}_Pct")
        if pd.isna(d):
            continue
        ad = abs(float(d))
        if ad <= zone_pct and ad < best_abs_dist:
            best_abs_dist = ad
            best_dist_pct = float(d)
            wick_dist_pct = float(d)
            best_ema = p
            touch_mode = "Close Inside Zone"
            trigger_radar = "EMA_ZONE"

    # Pass B: Candle Low/High physically touched the ±zone_pct EMA band (e.g. hammer bounce)
    if best_ema is None:
        for p in eligible_emas:
            ema_p = row.get(f"EMA_{p}")
            if pd.isna(ema_p):
                continue
            touched, w_dist, t_mode = is_bar_touching_ema(
                low_px, high_px, close_px, float(ema_p), zone_pct=zone_pct
            )
            if touched and abs(w_dist) < best_abs_dist:
                best_abs_dist = abs(w_dist)
                best_dist_pct = float(row.get(f"Dist_{p}_Pct"))
                wick_dist_pct = float(w_dist)
                best_ema = p
                touch_mode = "Touched EMA & Bounced" if t_mode == "WICK_TOUCH" else "Close Inside Zone"
                trigger_radar = "EMA_ZONE"

    if best_ema is None and include_atr_near_miss and atr_pct and atr_pct > 0:
        for p in eligible_emas:
            d = row.get(f"Dist_{p}_Pct")
            if pd.isna(d):
                continue
            ad = abs(float(d))
            atr_mult = ad / atr_pct
            if ad <= max(zone_pct + 1.5, 3.5) and atr_mult <= 0.55 and ad < best_abs_dist:
                best_abs_dist = ad
                best_dist_pct = float(d)
                wick_dist_pct = float(d)
                best_ema = p
                touch_mode = "High-Beta Near Zone"
                trigger_radar = "ATR_NEAR_ZONE"

    # Check Radar 2: Violent Extension / Climax Profit-Booking above 50W EMA
    is_profit_extension = False
    if best_ema is None and enable_profit_radar and 50 in eligible_emas:
        d50 = row.get("Dist_50_Pct")
        if pd.notna(d50):
            d50_val = float(d50)
            atr_mult_50 = (d50_val / atr_pct) if (atr_pct and atr_pct > 0) else 0.0
            extended = (d50_val >= 25.0) or (atr_mult_50 >= 3.2 and d50_val >= 18.0)
            violent_signal = (
                (rsi_val is not None and rsi_val >= 72.0)
                or weekly_ret >= 10.0
                or (rsi_val is not None and rsi_val >= 68.0 and upper_wick >= 0.38 and (rvol_adj or 1.0) >= 1.4)
            )
            if extended and violent_signal:
                is_profit_extension = True
                best_ema = 50
                best_dist_pct = d50_val
                wick_dist_pct = d50_val
                best_abs_dist = abs(d50_val)
                touch_mode = "Violent Extension Above 50W"
                trigger_radar = "PROFIT_EXTENSION"

    if best_ema is None:
        return None

    ema_val = float(row[f"EMA_{best_ema}"])
    ema_slope = float(row[f"EMA_{best_ema}_Slope_Pct"]) if pd.notna(row[f"EMA_{best_ema}_Slope_Pct"]) else 0.0

    # Historical touch episode analysis on this exact EMA (completed candles only)
    ep_res = find_touch_episodes(
        weekly_df.loc[:eval_idx],
        ema_period=best_ema,
        zone_pct=zone_pct,
        min_swing_away_pct=min_swing_away_pct,
        exclude_open_bar=True,
    )
    last_3: list[TouchEpisode] = ep_res["last_3_episodes"]
    last_5: list[TouchEpisode] = ep_res.get("last_5_episodes", last_3)
    all_completed: list[TouchEpisode] = ep_res["completed_episodes"]
    fatigue_3y: int = ep_res["touch_fatigue_3y"]
    active_ep = ep_res.get("active_episode")
    eval_date_str = eval_idx.strftime("%Y-%m-%d")
    if bar_is_live:
        if active_ep is None:
            is_first_touch_of_cycle = True
            episode_week_num = 1
            episode_start_date = eval_date_str
        else:
            is_first_touch_of_cycle = False
            episode_week_num = int(active_ep.get("weeks_in_zone", 1)) + 1
            episode_start_date = active_ep.get("start_date")
    else:
        if active_ep is None:
            # Closed bar touched EMA band, yet active_episode is None -> bar completed prior episode's separation
            bar_touches_band = bool(
                best_ema == 200 and is_bar_touching_ema(low_px, high_px, close_px, ema_val, zone_pct=zone_pct)[0]
            )
            if bar_touches_band:
                is_first_touch_of_cycle = False
                last_ep = all_completed[-1] if all_completed else None
                episode_week_num = int(last_ep.weeks_elapsed) if last_ep else 2
                episode_start_date = last_ep.touch_date if last_ep else eval_date_str
            else:
                is_first_touch_of_cycle = True
                episode_week_num = 1
                episode_start_date = eval_date_str
        elif active_ep.get("start_date") == eval_date_str:
            is_first_touch_of_cycle = True
            episode_week_num = 1
            episode_start_date = eval_date_str
        else:
            is_first_touch_of_cycle = False
            episode_week_num = int(active_ep.get("weeks_in_zone", 2))
            episode_start_date = active_ep.get("start_date")
    approaching_from_below = (ema_slope < -0.3 and best_dist_pct <= 0) or ema_stack in {"BEARISH_STACK", "PARTIAL_BEARISH"}
    divergence = detect_rsi_divergence(
        close_px,
        rsi_val,
        last_3,
        is_support_pullback=not approaching_from_below,
    )

    deliv_pct: float | None = None
    if delivery_info and delivery_info.get("deliv_pct") is not None and pd.notna(delivery_info.get("deliv_pct")):
        deliv_pct = round(float(delivery_info["deliv_pct"]), 1)

    # Relative Strength vs NIFTY 50 (13W & 26W) — distinguishes Rotation Dip vs Value Trap
    eval_pos = weekly_df.index.get_loc(eval_idx)
    eval_pos_int = int(eval_pos) if isinstance(eval_pos, (int, np.integer)) else len(weekly_df) - 1
    rs_13w, rs_26w, rs_label = compute_relative_strength(
        symbol=symbol,
        weekly_df=weekly_df,
        eval_pos=eval_pos_int,
        close_px=close_px,
        nifty_ret_13w=nifty_regime.get("ret_13w") if nifty_regime else None,
        nifty_ret_26w=nifty_regime.get("ret_26w") if nifty_regime else None,
        best_ema=best_ema,
        ema_stack=ema_stack,
        ema_slope=ema_slope,
        has_vol=has_vol,
        rvol_adj=rvol_adj,
        close_pos=close_pos,
        deliv_pct=deliv_pct,
    )

    # Check if prior completed bar also touched/closed inside zone
    prior_closed_in_zone = False
    if bar_is_live and len(weekly_df) >= 2:
        prev_row = weekly_df.iloc[-2]
        prev_ema = prev_row.get(f"EMA_{best_ema}")
        if pd.notna(prev_ema):
            prior_closed_in_zone, _, _ = is_bar_touching_ema(
                float(prev_row["Low"]),
                float(prev_row["High"]),
                float(prev_row["Close"]),
                float(prev_ema),
                zone_pct=zone_pct,
            )

    signal_status = (
        "CONFIRMED (Prior Close)"
        if (bar_is_live and prior_closed_in_zone)
        else ("LIVE WATCH" if bar_is_live else "CONFIRMED")
    )

    # ------------------------------------------------------------------
    # Verdict & Conviction Score (0-100)
    # ------------------------------------------------------------------
    if trigger_radar == "PROFIT_EXTENSION":
        # Score climax / profit-booking urgency
        ext_pts = 30 if best_dist_pct >= 38 else (22 if best_dist_pct >= 28 else 16)
        rsi_pts = 30 if (rsi_val and rsi_val >= 80) else (24 if (rsi_val and rsi_val >= 74) else 16)
        candle_pts = 20 if (upper_wick >= 0.35 or not is_green) else (12 if weekly_ret >= 10 else 8)
        vol_pts = 20 if (rvol_adj and rvol_adj >= 2.0) else (14 if (rvol_adj and rvol_adj >= 1.4) else 8)
        if has_vol:
            conviction = int(min(100, ext_pts + rsi_pts + candle_pts + vol_pts))
            score_breakdown = [
                {"Factor": "Distance Above 50W EMA", "Earned": ext_pts, "Max": 30, "Detail": f"{best_dist_pct:+.1f}% stretched above 50W EMA"},
                {"Factor": "14W RSI Overbought Heat", "Earned": rsi_pts, "Max": 30, "Detail": f"RSI {rsi_val:.1f}" if rsi_val is not None else "RSI N/A"},
                {"Factor": "Reversal / Wick Candle", "Earned": candle_pts, "Max": 20, "Detail": f"Upper wick {upper_wick:.0%}"},
                {"Factor": "Climax Volume (RVOL)", "Earned": vol_pts, "Max": 20, "Detail": f"{rvol_adj:.2f}x vs 20W avg" if rvol_adj is not None else "N/A"},
            ]
        else:
            conviction = int(min(100, round(((ext_pts + rsi_pts + candle_pts) / 80.0) * 100)))
            score_breakdown = [
                {"Factor": "Distance Above 50W EMA", "Earned": ext_pts, "Max": 30, "Detail": f"{best_dist_pct:+.1f}% stretched above 50W EMA"},
                {"Factor": "14W RSI Overbought Heat", "Earned": rsi_pts, "Max": 30, "Detail": f"RSI {rsi_val:.1f}" if rsi_val is not None else "RSI N/A"},
                {"Factor": "Reversal / Wick Candle", "Earned": candle_pts, "Max": 20, "Detail": f"Upper wick {upper_wick:.0%}"},
            ]

        is_climax = (
            (rsi_val is not None and rsi_val >= 78.0 and (rvol_adj is None or rvol_adj >= 1.8) and (upper_wick >= 0.32 or not is_green))
            or (best_dist_pct >= 42.0 and not is_green)
        )
        verdict = "FULL PROFIT BOOK / EXIT" if is_climax else "PARTIAL PROFIT BOOK (Trim 25-50%)"
        why_verdict_text = (
            f"Stretched {best_dist_pct:+.1f}% above 50W EMA with RSI {rsi_val:.1f} and climax reversal — lock full profits."
            if (is_climax and rsi_val is not None)
            else f"Stretched {best_dist_pct:+.1f}% above 50W EMA with strong momentum — trim 25–50% to lock gains."
        )
        profit_guidance = (
            "Exit / lock full swing gains on blow-off climax; wait for a healthy pullback toward 50W EMA before re-entry."
            if is_climax
            else "Book 25-50% partial profits into vertical strength; trail remaining quantity below prior week's low."
        )
        invalidation_px = round(float(weekly_df["Low"].iloc[-2]) if len(weekly_df) >= 2 else low_px, 2)
        invalidation_note = f"Trailing Stop: Weekly close below prior week low ({invalidation_px:,.2f})"
        target_px = round(high_px, 2)
        rr_ratio = None
    else:
        lookback_52w = float(weekly_df["High"].iloc[-min(52, len(weekly_df)) :].max())
        overhead_emas = [
            float(row[f"EMA_{p}"])
            for p in eligible_emas
            if pd.notna(row[f"EMA_{p}"]) and float(row[f"EMA_{p}"]) > close_px * 1.03
        ]
        eval_pos_i = weekly_df.index.get_loc(eval_idx)
        eval_pos_int_v = int(eval_pos_i) if isinstance(eval_pos_i, (int, np.integer)) else len(weekly_df) - 1
        cur_prior_trend = "SIDEWAYS"
        if eval_pos_int_v >= 13:
            c13_v = float(weekly_df["Close"].iloc[eval_pos_int_v - 13])
            if c13_v > 0:
                ret13_v = ((close_px / c13_v) - 1.0) * 100.0
                if ret13_v >= 5.0 or (ret13_v > 0 and ema_slope > 0.5):
                    cur_prior_trend = "UPTREND"
                elif ret13_v <= -5.0 or (ret13_v < 0 and ema_slope < -0.5):
                    cur_prior_trend = "DOWNTREND"

        scored = score_ema_touch_setup(
            close_px=close_px,
            low_px=low_px,
            ema_val=ema_val,
            best_ema=best_ema,
            best_abs_dist=best_abs_dist,
            best_dist_pct=best_dist_pct,
            zone_pct=zone_pct,
            ema_stack=ema_stack,
            ema_slope=ema_slope,
            prior_trend=cur_prior_trend,
            rs_label=rs_label,
            rs_13w=rs_13w,
            rs_26w=rs_26w,
            confluence_pairs=confluence_pairs,
            sector_tailwind=sector_tailwind,
            close_pos=close_pos,
            lower_wick=lower_wick,
            upper_wick=upper_wick,
            is_green=is_green,
            rsi_val=rsi_val,
            rsi_diff_1w=rsi_diff_1w,
            divergence=divergence,
            has_vol=has_vol,
            rvol_adj=rvol_adj,
            deliv_pct=deliv_pct,
            atr_14=atr_14,
            lookback_52w=lookback_52w,
            overhead_emas=overhead_emas,
            approaching_from_below=approaching_from_below,
            last_3=last_3,
            fatigue_3y=fatigue_3y,
            touch_mode=touch_mode,
            bar_is_live=bar_is_live,
            prior_closed_in_zone=prior_closed_in_zone,
            is_bearish_regime=bool(nifty_regime and nifty_regime.get("regime") == "BEARISH"),
            universe_name=universe_name,
            step1_pct=step1_pct,
            is_first_touch_of_cycle=is_first_touch_of_cycle,
            episode_week_num=episode_week_num,
            episode_start_date=episode_start_date,
            min_swing_away_pct=min_swing_away_pct,
        )
        conviction = scored["conviction"]
        score_breakdown = scored["score_breakdown"]
        verdict = scored["verdict"]
        why_verdict_text = scored["why_verdict_text"]
        profit_guidance = scored["profit_guidance"]
        invalidation_px = scored["invalidation_px"]
        invalidation_note = scored["invalidation_note"]
        target_px = scored["target_px"]
        rr_ratio = scored["rr_ratio"]

    # Compute Past-5 & Past-3 summary KPIs
    if last_3:
        hist_win_rate = round(sum(1 for ep in last_5 if ep.mfe_pct >= 10.0) / len(last_5) * 100.0, 0)
        avg_mfe = round(float(np.mean([ep.mfe_pct for ep in last_5])), 1)
        avg_mae = round(float(np.mean([ep.mae_pct for ep in last_5])), 1)
    else:
        hist_win_rate = None
        avg_mfe = None
        avg_mae = None

    # Layman-friendly Plain English Summaries
    simple_history_headline, simple_history_bullets, typical_rebound_range = _build_simple_history(
        symbol, best_ema, last_5
    )
    simple_trend = _simple_trend_sentence(ema_stack, best_ema, ema_slope, asset_type)
    if trigger_radar == "PROFIT_EXTENSION":
        simple_touch_line = (
            f"Price ({close_px:,.2f}) has surged {best_dist_pct:+.1f}% above its 50W EMA ({ema_val:,.2f}) — stretched zone."
        )
        expected_outcome_line = "Overextended rally — consider locking partial or full profits."
    else:
        if touch_mode == "Touched EMA & Bounced":
            simple_touch_line = (
                f"Low ({low_px:,.2f}) dipped to touch the {best_ema}W EMA ({ema_val:,.2f}) and bounced to close at {close_px:,.2f} ({best_dist_pct:+.1f}%)."
            )
        else:
            simple_touch_line = (
                f"Price ({close_px:,.2f}) is sitting right on the {best_ema}W EMA ({ema_val:,.2f}, {best_dist_pct:+.1f}% away)."
            )
        if "BUY" in verdict and typical_rebound_range and "Uncertain" not in typical_rebound_range:
            expected_outcome_line = f"High chances of rebound ({typical_rebound_range} based on past {best_ema}W EMA bounces)."
        elif verdict == "AVOID / BREAKDOWN RISK":
            expected_outcome_line = "Weakness below EMA — wait for stability before buying."
        else:
            expected_outcome_line = f"Watch {best_ema}W EMA support ({ema_val:,.2f}); invalidation below {invalidation_px:,.2f}."

    c1_text = simple_history_headline
    if simple_history_bullets:
        c1_text += " (" + " | ".join(simple_history_bullets[:3]) + ")"

    c2_text = f"{simple_trend} {simple_touch_line} {expected_outcome_line} Stop-loss: weekly close below {invalidation_px:,.2f}."

    if trigger_radar == "PROFIT_EXTENSION":
        pattern_tier = "Profit Climax"
    elif ema_stack == "BULLISH_STACK" and best_ema in {100, 200} and ema_slope > 0.0:
        pattern_tier = "A+ Rising 100W/200W"
    elif ema_stack == "BULLISH_STACK" and best_ema == 50 and ema_slope > 0.0:
        pattern_tier = "A Rising 50W"
    else:
        pattern_tier = "Standard Setup"

    action_headline, action_advice, execution_action, guard_badges = _build_execution_plan(
        symbol=symbol,
        verdict=verdict,
        pattern_tier=pattern_tier,
        rs_label=rs_label,
        rs_26w=rs_26w,
        rs_13w=rs_13w,
        best_ema=best_ema,
        ema_val=ema_val,
        close_px=close_px,
        close_pos=close_pos,
        is_green=is_green,
        rvol_adj=rvol_adj,
        deliv_pct=deliv_pct,
        rsi_val=rsi_val,
        invalidation_px=invalidation_px,
        target_px=target_px,
        past_win_rate=hist_win_rate,
        best_dist_pct=best_dist_pct,
        rr_ratio=rr_ratio,
        step1_pct=step1_pct,
        trail_pct=trail_pct,
    )

    sniper_flag = is_sniper_setup_fields(
        ema_stack=ema_stack,
        ema_period=best_ema,
        ema_slope_pct=ema_slope,
        close_pos=close_pos,
        is_green=is_green,
        rs_label=rs_label,
        radar=trigger_radar,
        rsi_14=rsi_val,
        is_first_touch_of_cycle=is_first_touch_of_cycle,
    )
    rule_bt_pct, rule_bt_label = lookup_rule_backtest_accuracy(
        universe_name,
        ema_stack=ema_stack,
        ema_period=best_ema,
        ema_slope=ema_slope,
        is_sniper=sniper_flag,
        radar=trigger_radar,
    )

    _pb_prof = get_strategy_profile(universe_name)
    _cat_sl_pct = float(_pb_prof.get("catastrophe_sl_pct") or (28.0 if "MIDCAP" in universe_name.upper() else 25.0))
    _cat_trigger_px = round(close_px * (1.0 - _cat_sl_pct / 100.0), 2)
    _cat_limit_px = round(_cat_trigger_px * 0.98, 2)
    _entry_risk_pct = round(((close_px - invalidation_px) / close_px * 100.0), 2) if (close_px > invalidation_px > 0) else 0.0

    return {
        "symbol": symbol,
        "name": display_name,
        "asset_type": asset_type,
        "eval_date": eval_idx.strftime("%Y-%m-%d"),
        "is_first_touch_of_cycle": is_first_touch_of_cycle,
        "episode_week_num": episode_week_num,
        "episode_start_date": episode_start_date,
        "signal_status": signal_status,
        "radar": trigger_radar,
        "pattern_tier": pattern_tier,
        "is_sniper": sniper_flag,
        "rule_backtest_pct": rule_bt_pct,
        "rule_backtest_label": rule_bt_label,
        "action_headline": action_headline,
        "action_advice": action_advice,
        "execution_action": execution_action,
        "guard_badges": guard_badges,
        "touch_mode": touch_mode,
        "ema_hit": f"{best_ema}W",
        "ema_period": best_ema,
        "close": round(close_px, 2),
        "low": round(low_px, 2),
        "ema_value": round(ema_val, 2),
        "dist_pct": round(best_dist_pct, 2),
        "wick_dist_pct": round(wick_dist_pct, 2),
        "ema_slope_pct": round(ema_slope, 2),
        "ema_stack": ema_stack,
        "rsi_14": round(rsi_val, 1) if rsi_val is not None else None,
        "rsi_divergence": divergence,
        "rvol": round(rvol_adj, 2) if rvol_adj is not None else None,
        "rvol_raw": round(rvol_raw, 2) if rvol_raw is not None else None,
        "delivery_pct": deliv_pct,
        "rs_13w_vs_nifty": rs_13w,
        "rs_26w_vs_nifty": rs_26w,
        "rs_label": rs_label,
        "has_volume": has_vol,
        "atr_14_pct": round(atr_pct, 2) if atr_pct is not None else None,
        "close_pos": round(close_pos, 2),
        "is_green": bool(is_green),
        "lower_wick": round(lower_wick, 2),
        "weekly_ret_pct": round(weekly_ret, 2),
        "open_gap_pct": round(open_gap_pct, 2),
        "entry_risk_pct": _entry_risk_pct,
        "warn_wide_sl": _entry_risk_pct > 15.0,
        "warn_gap_week": (weekly_ret <= -10.0) or (open_gap_pct <= -8.0),
        "catastrophe_sl_pct": _cat_sl_pct,
        "cat_trigger_px": _cat_trigger_px,
        "cat_limit_px": _cat_limit_px,
        "conviction_score": conviction,
        "score_breakdown": score_breakdown,
        "why_verdict_text": why_verdict_text,
        "verdict": verdict,
        "invalidation_px": invalidation_px,
        "invalidation_note": invalidation_note,
        "habit_d_step1_px": round(close_px * (1.0 + step1_pct / 100.0), 2),
        "habit_d_step1_pct": float(step1_pct),
        "habit_d_trail_pct": float(trail_pct),
        "target_px": target_px,
        "rr_ratio": rr_ratio,
        "profit_guidance": profit_guidance,
        "past_touches_count": len(all_completed),
        "last_3_win_rate": hist_win_rate,
        "last_3_avg_mfe": avg_mfe,
        "last_3_avg_mae": avg_mae,
        "touch_fatigue_3y": fatigue_3y,
        "confluence": ", ".join(confluence_pairs) if confluence_pairs else "",
        "abnormal_gap": abnormal_gap,
        "sector_tailwind": sector_tailwind or "",
        "simple_trend": simple_trend,
        "simple_touch_line": simple_touch_line,
        "simple_history_headline": simple_history_headline,
        "simple_history_bullets": simple_history_bullets,
        "expected_outcome_line": expected_outcome_line,
        "typical_rebound_range": typical_rebound_range,
        "conclusion_1_summary": c1_text,
        "conclusion_2_narration": c2_text,
        "last_3_episodes": [ep.to_dict() for ep in last_3],
        "last_5_episodes": [ep.to_dict() for ep in last_5],
        "all_episodes": [ep.to_dict() for ep in all_completed],
        "eligible_emas": eligible_emas,
    }


def is_sniper_setup_fields(
    *,
    ema_stack: str | None = None,
    ema_period: int | float | None,
    ema_slope_pct: float | None,
    close_pos: float | None,
    is_green: bool | None,
    rs_label: str | None = None,
    radar: str | None = None,
    rsi_14: float | None = None,
    is_first_touch_of_cycle: bool = True,
) -> bool:
    """Return True when a setup matches Strict Bullish Stack 200W Sniper Mode:
    First-touch of cycle + 50W > 100W > 200W (BULLISH_STACK) + Rising 200W EMA + Green/Close >= 50% + RSI <= 60 + Not VALUE TRAP.
    """
    if not is_first_touch_of_cycle:
        return False
    if radar == "PROFIT_EXTENSION":
        return False
    if rs_label == "VALUE TRAP":
        return False
    if ema_stack != "BULLISH_STACK":
        return False
    if ema_period is None or int(ema_period) != 200:
        return False
    if ema_slope_pct is None or float(ema_slope_pct) <= 0.0:
        return False
    if rsi_14 is not None and pd.notna(rsi_14) and float(rsi_14) > 60.0:
        return False
    strong_close = close_pos is not None and float(close_pos) >= 0.50
    green_bar = bool(is_green) if is_green is not None else False
    return strong_close or green_bar


def sniper_mask_df(df: pd.DataFrame) -> pd.Series:
    """Vectorized Sniper Mode mask for both live alert DataFrames and historical backtest DataFrames."""
    if df.empty:
        return pd.Series(dtype=bool, index=df.index)
    if "is_sniper" in df.columns:
        return df["is_sniper"].fillna(False).astype(bool)

    not_ext = (df["radar"] != "PROFIT_EXTENSION") if "radar" in df.columns else pd.Series(True, index=df.index)
    not_trap = (df["rs_label"] != "VALUE TRAP") if "rs_label" in df.columns else pd.Series(True, index=df.index)
    bull_stack = (df["ema_stack"] == "BULLISH_STACK") if "ema_stack" in df.columns else pd.Series(False, index=df.index)
    ema_200 = (pd.to_numeric(df["ema_period"], errors="coerce") == 200) if "ema_period" in df.columns else pd.Series(False, index=df.index)
    slope_pos = (pd.to_numeric(df["ema_slope_pct"], errors="coerce") > 0.0) if "ema_slope_pct" in df.columns else pd.Series(False, index=df.index)
    rsi_col = "rsi_14" if "rsi_14" in df.columns else ("rsi_at_touch" if "rsi_at_touch" in df.columns else None)
    rsi_ok = (pd.to_numeric(df[rsi_col], errors="coerce").fillna(50.0) <= 60.0) if rsi_col else pd.Series(True, index=df.index)
    cpos = (pd.to_numeric(df["close_pos"], errors="coerce") >= 0.50) if "close_pos" in df.columns else pd.Series(False, index=df.index)
    if "is_green" in df.columns:
        green = df["is_green"].fillna(False).astype(bool)
    elif "is_green_candle" in df.columns:
        green = df["is_green_candle"].fillna(False).astype(bool)
    elif "weekly_ret_pct" in df.columns:
        green = pd.to_numeric(df["weekly_ret_pct"], errors="coerce") >= 0.0
    else:
        green = pd.Series(False, index=df.index)
    return not_ext & not_trap & bull_stack & ema_200 & slope_pos & rsi_ok & (cpos | green)


def score_historical_episodes(
    symbol: str,
    enriched_df: pd.DataFrame,
    episodes: list[TouchEpisode],
    has_vol: bool,
    eligible_emas: list[int],
    zone_pct: float = DEFAULT_ZONE_PCT,
    nifty_weekly: pd.DataFrame | None = None,
    universe_name: str = "NIFTY 50",
) -> list[dict[str, Any]]:
    """Score historical TouchEpisodes point-in-time (zero lookahead) using the shared 5-pillar scorer."""
    if not episodes or enriched_df.empty:
        return []

    nifty_ret_13w_s = (
        ((nifty_weekly["Close"] / nifty_weekly["Close"].shift(13)) - 1.0) * 100.0
        if (nifty_weekly is not None and len(nifty_weekly) >= 14)
        else None
    )
    nifty_ret_26w_s = (
        ((nifty_weekly["Close"] / nifty_weekly["Close"].shift(26)) - 1.0) * 100.0
        if (nifty_weekly is not None and len(nifty_weekly) >= 27)
        else None
    )
    nifty_bear_s = (
        (nifty_weekly["Close"] < nifty_weekly["EMA_50"]) & (nifty_weekly["EMA_50_Slope_Pct"] < -0.3)
        if (nifty_weekly is not None and "EMA_50" in nifty_weekly.columns)
        else None
    )

    out_rows: list[dict[str, Any]] = []
    for idx, ep in enumerate(episodes):
        d = ep.to_dict()
        d["symbol"] = symbol
        dt_ts = pd.Timestamp(ep.touch_date)
        if dt_ts not in enriched_df.index:
            d.update({"rs_label": "N/A", "rs_26w_vs_nifty": None, "rr_ratio": None, "hist_score": 0, "hist_verdict": "N/A"})
            out_rows.append(d)
            continue

        pos = int(enriched_df.index.get_loc(dt_ts))
        row = enriched_df.iloc[pos]
        close_px = float(row["Close"])
        low_px = float(row["Low"])
        ema_val = float(row[f"EMA_{ep.ema_period}"])
        ema_slope = float(ep.ema_slope_pct) if ep.ema_slope_pct is not None else 0.0
        ema_stack = ep.ema_stack or classify_ema_stack(row, eligible_emas)
        approaching_below = (ema_slope < -0.3 and ep.dist_pct <= 0) or ema_stack in {"BEARISH_STACK", "PARTIAL_BEARISH"}

        # Point-in-time NIFTY context
        n13, n26, n_bear = None, None, False
        if nifty_weekly is not None and not nifty_weekly.empty:
            n_idx = nifty_weekly.index.searchsorted(dt_ts, side="right") - 1
            if n_idx >= 0:
                if nifty_ret_13w_s is not None and pd.notna(nifty_ret_13w_s.iloc[n_idx]):
                    n13 = float(nifty_ret_13w_s.iloc[n_idx])
                if nifty_ret_26w_s is not None and pd.notna(nifty_ret_26w_s.iloc[n_idx]):
                    n26 = float(nifty_ret_26w_s.iloc[n_idx])
                if nifty_bear_s is not None and pd.notna(nifty_bear_s.iloc[n_idx]):
                    n_bear = bool(nifty_bear_s.iloc[n_idx])

        rs_13w, rs_26w, rs_label = compute_relative_strength(
            symbol=symbol,
            weekly_df=enriched_df,
            eval_pos=pos,
            close_px=close_px,
            nifty_ret_13w=n13,
            nifty_ret_26w=n26,
            best_ema=ep.ema_period,
            ema_stack=ema_stack,
            ema_slope=ema_slope,
            has_vol=has_vol,
            rvol_adj=ep.rvol_at_touch,
            close_pos=ep.close_pos,
            deliv_pct=None,
        )

        # Point-in-time prior episodes & fatigue (zero lookahead)
        prior_3 = episodes[max(0, idx - 3) : idx][::-1]
        cutoff_3y = (dt_ts - pd.Timedelta(weeks=156)).strftime("%Y-%m-%d")
        fatigue_3y = sum(1 for pe in episodes[: idx + 1] if pe.touch_date >= cutoff_3y)
        divergence = detect_rsi_divergence(close_px, ep.rsi_at_touch, prior_3, is_support_pullback=not approaching_below)

        lookback_52w = float(enriched_df["High"].iloc[max(0, pos - 51) : pos + 1].max())
        overhead_emas = [
            float(row[f"EMA_{p}"])
            for p in eligible_emas
            if pd.notna(row.get(f"EMA_{p}")) and float(row[f"EMA_{p}"]) > close_px * 1.03
        ]
        confluence = find_ema_confluence(row, [p for p in eligible_emas if pd.notna(row.get(f"EMA_{p}"))])
        rsi_diff_1w = float(row["RSI_Diff_1W"]) if pd.notna(row.get("RSI_Diff_1W")) else 0.0
        atr_14 = float(row["ATR_14"]) if pd.notna(row.get("ATR_14")) else None
        upper_wick = float(row["Upper_Wick_Pct"]) if pd.notna(row.get("Upper_Wick_Pct")) else 0.0

        scored = score_ema_touch_setup(
            close_px=close_px,
            low_px=low_px,
            ema_val=ema_val,
            best_ema=ep.ema_period,
            best_abs_dist=abs(ep.dist_pct),
            best_dist_pct=ep.dist_pct,
            zone_pct=zone_pct,
            ema_stack=ema_stack,
            ema_slope=ema_slope,
            prior_trend=ep.prior_trend,
            rs_label=rs_label,
            rs_13w=rs_13w,
            rs_26w=rs_26w,
            confluence_pairs=confluence,
            sector_tailwind=None,
            close_pos=ep.close_pos,
            lower_wick=ep.lower_wick,
            upper_wick=upper_wick,
            is_green=ep.is_green_candle,
            rsi_val=ep.rsi_at_touch,
            rsi_diff_1w=rsi_diff_1w,
            divergence=divergence,
            has_vol=has_vol,
            rvol_adj=ep.rvol_at_touch,
            deliv_pct=None,
            atr_14=atr_14,
            lookback_52w=lookback_52w,
            overhead_emas=overhead_emas,
            approaching_from_below=approaching_below,
            last_3=prior_3,
            fatigue_3y=fatigue_3y,
            touch_mode="Close Inside Zone" if abs(ep.dist_pct) <= zone_pct else "Touched EMA & Bounced",
            bar_is_live=False,
            prior_closed_in_zone=False,
            is_bearish_regime=n_bear,
            universe_name=universe_name,
        )
        d["rs_label"] = rs_label
        d["rs_26w_vs_nifty"] = rs_26w
        d["rr_ratio"] = scored["rr_ratio"]
        d["invalidation_px"] = scored["invalidation_px"]
        d["hist_score"] = scored["conviction"]
        d["hist_verdict"] = scored["verdict"]
        d["is_sniper"] = is_sniper_setup_fields(
            ema_stack=ema_stack,
            ema_period=ep.ema_period,
            ema_slope_pct=ema_slope,
            close_pos=ep.close_pos,
            is_green=ep.is_green_candle,
            rs_label=rs_label,
            rsi_14=ep.rsi_at_touch,
        )
        out_rows.append(d)

    return out_rows
