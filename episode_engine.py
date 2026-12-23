"""Hybrid Touch Episode Engine: detects ±2% EMA touches, hysteresis separation (±5% x 2w & >=10%), MFE/MAE, and return moves."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DEFAULT_ZONE_PCT,
    HYSTERESIS_EXIT_PCT,
    HYSTERESIS_EXIT_WEEKS,
    MIN_SWING_AWAY_PCT,
    PRIOR_TREND_WEEKS,
)
from indicators import classify_ema_stack, get_eligible_emas


@dataclass
class TouchEpisode:
    ema_period: int
    touch_date: str
    touch_close: float
    ema_at_touch: float
    dist_pct: float
    rsi_at_touch: float | None
    rvol_at_touch: float | None
    prior_13w_ret_pct: float | None
    prior_trend: str
    ema_slope_pct: float | None
    first_direction: str  # RISE or DIP
    first_move_pct: float
    mfe_pct: float  # Max favorable rise % from touch
    mae_pct: float  # Max adverse dip % from touch (<= 0)
    peak_before_retouch_pct: float
    return_to_ema_pct: float | None  # % move from peak/trough back to re-touch EMA
    retouch_date: str | None
    weeks_elapsed: int
    status: str  # COMPLETED_RETOUCH or ONGOING_TREND
    outcome: str  # CLEAN_BOUNCE, BOUNCE_WITH_HEAT, BREAKDOWN_RECOVERY, BREAKDOWN, CHOPPY
    ema_stack: str = ""
    close_pos: float = 0.5
    is_green_candle: bool = True
    lower_wick: float = 0.0
    hit_10_cleanly: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _classify_prior_trend(df: pd.DataFrame, idx: int, ema_period: int) -> tuple[float | None, str]:
    if idx < PRIOR_TREND_WEEKS:
        return None, "INSUFFICIENT"
    prev_close = float(df["Close"].iloc[idx - PRIOR_TREND_WEEKS])
    cur_close = float(df["Close"].iloc[idx])
    if prev_close <= 0:
        return None, "INSUFFICIENT"
    ret_pct = ((cur_close / prev_close) - 1.0) * 100.0
    slope = df[f"EMA_{ema_period}_Slope_Pct"].iloc[idx]
    slope_val = float(slope) if pd.notna(slope) else 0.0
    if ret_pct >= 5.0 or (ret_pct > 0 and slope_val > 0.5):
        return round(ret_pct, 2), "UPTREND"
    if ret_pct <= -5.0 or (ret_pct < 0 and slope_val < -0.5):
        return round(ret_pct, 2), "DOWNTREND"
    return round(ret_pct, 2), "SIDEWAYS"


def is_bar_touching_ema(
    low_px: float,
    high_px: float,
    close_px: float,
    ema_val: float,
    zone_pct: float = DEFAULT_ZONE_PCT,
) -> tuple[bool, float, str]:
    """Check whether a weekly candle's close or wick/range touched the EMA ±zone_pct band.

    Returns (touched, representative_dist_pct, touch_type).
    """
    if pd.isna(ema_val) or ema_val <= 0:
        return False, 0.0, ""
    close_dist = ((close_px / ema_val) - 1.0) * 100.0
    if abs(close_dist) <= zone_pct:
        return True, close_dist, "CLOSE_IN_ZONE"

    band_low = ema_val * (1.0 - zone_pct / 100.0)
    band_high = ema_val * (1.0 + zone_pct / 100.0)
    if low_px <= band_high and high_px >= band_low:
        # Candle wicked/dipped into the ±zone_pct band and bounced/closed outside
        low_dist = ((low_px / ema_val) - 1.0) * 100.0
        high_dist = ((high_px / ema_val) - 1.0) * 100.0
        wick_dist = low_dist if abs(low_dist) <= abs(high_dist) else high_dist
        if low_px <= ema_val <= high_px:
            wick_dist = 0.0
        return True, wick_dist, "WICK_TOUCH"

    return False, close_dist, ""


def find_touch_episodes(
    df: pd.DataFrame,
    ema_period: int,
    zone_pct: float = DEFAULT_ZONE_PCT,
    hysteresis_pct: float = HYSTERESIS_EXIT_PCT,
    hysteresis_weeks: int = HYSTERESIS_EXIT_WEEKS,
    min_swing_away_pct: float = MIN_SWING_AWAY_PCT,
    exclude_open_bar: bool = True,
) -> dict[str, Any]:
    """Scan completed weekly bars for EMA touch episodes using price-separation hysteresis.

    An episode begins when a closed weekly bar closes inside OR wicks into ±`zone_pct`
    of `EMA_{ema_period}`. It only separates once price closes outside ±`hysteresis_pct`
    for `hysteresis_weeks` consecutive weeks AND reaches at least ±`min_swing_away_pct`%
    from the EMA.
    """
    dist_col = f"Dist_{ema_period}_Pct"
    ema_col = f"EMA_{ema_period}"

    if df.empty or ema_col not in df.columns:
        return {"completed_episodes": [], "last_3_episodes": [], "last_5_episodes": [], "active_episode": None, "touch_fatigue_3y": 0}

    work = df[df["IsClosed"]].copy() if (exclude_open_bar and "IsClosed" in df.columns) else df.copy()
    n = len(work)
    if n == 0 or work[ema_col].isna().all():
        return {"completed_episodes": [], "last_3_episodes": [], "last_5_episodes": [], "active_episode": None, "touch_fatigue_3y": 0}

    episodes: list[TouchEpisode] = []
    active_ep: dict[str, Any] | None = None

    i = 0
    while i < n:
        dist_i = work[dist_col].iloc[i]
        ema_i = work[ema_col].iloc[i]
        if pd.isna(dist_i) or pd.isna(ema_i):
            i += 1
            continue

        touched_i, _, _ = is_bar_touching_ema(
            float(work["Low"].iloc[i]),
            float(work["High"].iloc[i]),
            float(work["Close"].iloc[i]),
            float(ema_i),
            zone_pct=zone_pct,
        )
        if not touched_i:
            i += 1
            continue

        # Start new touch episode at index i
        touch_date = work.index[i].strftime("%Y-%m-%d")
        touch_close = float(work["Close"].iloc[i])
        ema_at_touch = float(ema_i)
        rsi_val = work["RSI_14"].iloc[i]
        rvol_val = work["RVOL_Adj"].iloc[i] if "RVOL_Adj" in work.columns else np.nan
        slope_val = work[f"EMA_{ema_period}_Slope_Pct"].iloc[i]
        prior_ret, prior_trend = _classify_prior_trend(work, i, ema_period)
        touch_row = work.iloc[i]
        avail_emas_i = [p for p in get_eligible_emas(i + 1) if f"EMA_{p}" in work.columns and pd.notna(touch_row.get(f"EMA_{p}"))]
        touch_stack = classify_ema_stack(touch_row, avail_emas_i)
        touch_close_pos = float(touch_row.get("Close_Pos", 0.5)) if pd.notna(touch_row.get("Close_Pos")) else 0.5
        touch_is_green = bool(touch_row.get("Is_Green", True))
        touch_lower_wick = float(touch_row.get("Lower_Wick_Pct", 0.0)) if pd.notna(touch_row.get("Lower_Wick_Pct")) else 0.0

        outside_streak = 0
        peak_away_ema_pct = abs(float(dist_i))
        separated_idx: int | None = None
        retouch_idx: int | None = None

        max_close = touch_close
        max_close_idx = i
        min_close = touch_close
        min_close_idx = i
        first_direction: str | None = None
        hit_10 = False
        broke_10_before_tp10 = False
        broke_7_before_tp10 = False

        j = i + 1
        while j < n:
            c_j = float(work["Close"].iloc[j])
            h_j = float(work["High"].iloc[j]) if "High" in work.columns else c_j
            d_j = float(work[dist_col].iloc[j]) if pd.notna(work[dist_col].iloc[j]) else 0.0

            if c_j > max_close:
                max_close = c_j
                max_close_idx = j
            if c_j < min_close:
                min_close = c_j
                min_close_idx = j

            move_from_touch = ((c_j / touch_close) - 1.0) * 100.0
            high_move_pct = ((h_j / touch_close) - 1.0) * 100.0
            if not hit_10:
                if move_from_touch <= -10.0:
                    broke_10_before_tp10 = True
                if move_from_touch <= -7.0:
                    broke_7_before_tp10 = True
                if high_move_pct >= 10.0 or move_from_touch >= 10.0:
                    hit_10 = True

            if first_direction is None:
                if move_from_touch >= 3.0:
                    first_direction = "RISE"
                elif move_from_touch <= -3.0:
                    first_direction = "DIP"

            if separated_idx is None:
                peak_away_ema_pct = max(peak_away_ema_pct, abs(d_j))
                if abs(d_j) > hysteresis_pct:
                    outside_streak += 1
                else:
                    outside_streak = 0

                if outside_streak >= hysteresis_weeks and peak_away_ema_pct >= min_swing_away_pct:
                    separated_idx = j
            else:
                # Already separated cleanly; look for re-touch (close or wick) of the same EMA ±zone_pct
                ema_j = float(work[ema_col].iloc[j])
                touched_j, _, _ = is_bar_touching_ema(
                    float(work["Low"].iloc[j]),
                    float(work["High"].iloc[j]),
                    c_j,
                    ema_j,
                    zone_pct=zone_pct,
                )
                if touched_j:
                    retouch_idx = j
                    break
            j += 1

        # Evaluate episode window stats
        end_idx = retouch_idx if retouch_idx is not None else n - 1
        window_closes = work["Close"].iloc[i : end_idx + 1].to_numpy(dtype=float)
        mfe_pct = float(((np.max(window_closes) / touch_close) - 1.0) * 100.0)
        mae_pct = float(((np.min(window_closes) / touch_close) - 1.0) * 100.0)

        if first_direction is None:
            first_direction = "RISE" if abs(mfe_pct) >= abs(mae_pct) else "DIP"
        first_move_pct = mfe_pct if first_direction == "RISE" else mae_pct

        # Peak move before return & return % back to EMA
        if separated_idx is not None and retouch_idx is not None:
            retouch_close = float(work["Close"].iloc[retouch_idx])
            if first_direction == "RISE":
                peak_px = max_close
                peak_before_retouch_pct = ((peak_px / touch_close) - 1.0) * 100.0
                return_to_ema_pct = ((retouch_close / peak_px) - 1.0) * 100.0 if peak_px > 0 else 0.0
            else:
                trough_px = min_close
                peak_before_retouch_pct = ((trough_px / touch_close) - 1.0) * 100.0
                return_to_ema_pct = ((retouch_close / trough_px) - 1.0) * 100.0 if trough_px > 0 else 0.0

            hit_10_cleanly = (mfe_pct >= 10.0) and (not broke_10_before_tp10)
            if mfe_pct >= 10.0 and (not broke_7_before_tp10) and mae_pct > -7.0:
                outcome = "CLEAN_BOUNCE"
            elif hit_10_cleanly:
                outcome = "BOUNCE_WITH_HEAT"
            elif broke_10_before_tp10 and mfe_pct >= 10.0:
                outcome = "BREAKDOWN_RECOVERY"
            elif mae_pct <= -10.0 and mfe_pct < 10.0:
                outcome = "BREAKDOWN"
            else:
                outcome = "CHOPPY"

            episodes.append(
                TouchEpisode(
                    ema_period=ema_period,
                    touch_date=touch_date,
                    touch_close=round(touch_close, 2),
                    ema_at_touch=round(ema_at_touch, 2),
                    dist_pct=round(float(dist_i), 2),
                    rsi_at_touch=round(float(rsi_val), 1) if pd.notna(rsi_val) else None,
                    rvol_at_touch=round(float(rvol_val), 2) if pd.notna(rvol_val) else None,
                    prior_13w_ret_pct=prior_ret,
                    prior_trend=prior_trend,
                    ema_slope_pct=round(float(slope_val), 2) if pd.notna(slope_val) else None,
                    first_direction=first_direction,
                    first_move_pct=round(first_move_pct, 2),
                    mfe_pct=round(mfe_pct, 2),
                    mae_pct=round(mae_pct, 2),
                    peak_before_retouch_pct=round(peak_before_retouch_pct, 2),
                    return_to_ema_pct=round(return_to_ema_pct, 2),
                    retouch_date=work.index[retouch_idx].strftime("%Y-%m-%d"),
                    weeks_elapsed=int(retouch_idx - i),
                    status="COMPLETED_RETOUCH",
                    outcome=outcome,
                    ema_stack=touch_stack,
                    close_pos=round(touch_close_pos, 2),
                    is_green_candle=touch_is_green,
                    lower_wick=round(touch_lower_wick, 2),
                    hit_10_cleanly=hit_10_cleanly,
                )
            )
            # Continue from the retouch candle so it can seed the next cycle
            i = retouch_idx
            continue

        if separated_idx is not None and retouch_idx is None:
            # Separated cleanly and still trending away at end of history
            peak_before = mfe_pct if first_direction == "RISE" else mae_pct
            hit_10_cleanly = (mfe_pct >= 10.0) and (not broke_10_before_tp10)
            if mfe_pct >= 10.0 and (not broke_7_before_tp10) and mae_pct > -7.0:
                outcome = "CLEAN_BOUNCE"
            elif hit_10_cleanly:
                outcome = "BOUNCE_WITH_HEAT"
            elif broke_10_before_tp10 and mfe_pct >= 10.0:
                outcome = "BREAKDOWN_RECOVERY"
            elif mae_pct <= -10.0:
                outcome = "BREAKDOWN"
            else:
                outcome = "CHOPPY"

            episodes.append(
                TouchEpisode(
                    ema_period=ema_period,
                    touch_date=touch_date,
                    touch_close=round(touch_close, 2),
                    ema_at_touch=round(ema_at_touch, 2),
                    dist_pct=round(float(dist_i), 2),
                    rsi_at_touch=round(float(rsi_val), 1) if pd.notna(rsi_val) else None,
                    rvol_at_touch=round(float(rvol_val), 2) if pd.notna(rvol_val) else None,
                    prior_13w_ret_pct=prior_ret,
                    prior_trend=prior_trend,
                    ema_slope_pct=round(float(slope_val), 2) if pd.notna(slope_val) else None,
                    first_direction=first_direction,
                    first_move_pct=round(first_move_pct, 2),
                    mfe_pct=round(mfe_pct, 2),
                    mae_pct=round(mae_pct, 2),
                    peak_before_retouch_pct=round(peak_before, 2),
                    return_to_ema_pct=None,
                    retouch_date=None,
                    weeks_elapsed=int((n - 1) - i),
                    status="ONGOING_TREND",
                    outcome=outcome,
                    ema_stack=touch_stack,
                    close_pos=round(touch_close_pos, 2),
                    is_green_candle=touch_is_green,
                    lower_wick=round(touch_lower_wick, 2),
                    hit_10_cleanly=hit_10_cleanly,
                )
            )
            break

        # Still inside consolidation / hasn't met separation rule yet at end of history
        active_ep = {
            "ema_period": ema_period,
            "start_date": touch_date,
            "weeks_in_zone": int((n - 1) - i + 1),
            "mfe_so_far_pct": round(mfe_pct, 2),
            "mae_so_far_pct": round(mae_pct, 2),
        }
        break

    # Count touch fatigue in the last ~3 years (156 weeks)
    cutoff_idx = max(0, n - 156)
    cutoff_date = work.index[cutoff_idx].strftime("%Y-%m-%d")
    recent_touches = sum(1 for ep in episodes if ep.touch_date >= cutoff_date)
    if active_ep is not None:
        recent_touches += 1

    return {
        "completed_episodes": episodes,
        "last_3_episodes": episodes[-3:][::-1],  # Most recent first
        "last_5_episodes": episodes[-5:][::-1],
        "active_episode": active_ep,
        "touch_fatigue_3y": recent_touches,
    }


def detect_rsi_divergence(
    current_close: float,
    current_rsi: float | None,
    last_episodes: list[TouchEpisode],
    is_support_pullback: bool = True,
) -> str:
    """Compare current touch price & RSI against the most recent past touch on the same EMA.

    Only flags BULLISH_DIVERGENCE on support pullbacks and BEARISH_DIVERGENCE when
    approaching falling/overhead resistance from below (never on higher structural lows).
    """
    if current_rsi is None or not last_episodes:
        return "NONE"
    prev = last_episodes[0]
    if prev.rsi_at_touch is None or prev.touch_close <= 0:
        return "NONE"

    price_diff_pct = ((current_close / prev.touch_close) - 1.0) * 100.0
    rsi_diff = current_rsi - prev.rsi_at_touch

    # Lower or equal price into support EMA while RSI holds noticeably higher -> Bullish Divergence
    if is_support_pullback and price_diff_pct <= 2.0 and rsi_diff >= 3.5:
        return "BULLISH_DIVERGENCE"
    # Higher or equal price into overhead resistance EMA while RSI weakens -> Bearish Divergence
    if (not is_support_pullback) and price_diff_pct >= -2.0 and rsi_diff <= -3.5:
        return "BEARISH_DIVERGENCE"
    return "NONE"
