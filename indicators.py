"""Technical indicators on weekly bars: SMA-seeded EMAs, Wilder RSI, Pace RVOL, ATR, and candle structure."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import ABNORMAL_GAP_PCT, ATR_PERIOD, CONFLUENCE_PCT, EMA_PERIODS, RSI_PERIOD, RVOL_WINDOW


def compute_sma_seeded_ema(series: pd.Series, period: int) -> pd.Series:
    """Compute TradingView/TA-Lib style EMA seeded with the first `period`-bar SMA."""
    values = series.to_numpy(dtype=float)
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < period:
        return pd.Series(out, index=series.index, name=f"EMA_{period}")

    first_valid_sma = float(np.mean(values[:period]))
    out[period - 1] = first_valid_sma
    alpha = 2.0 / (period + 1.0)
    for i in range(period, n):
        out[i] = values[i] * alpha + out[i - 1] * (1.0 - alpha)
    return pd.Series(out, index=series.index, name=f"EMA_{period}")


def compute_wilder_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Compute Wilder's 14-period RSI on weekly closes."""
    values = close.to_numpy(dtype=float)
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n <= period:
        return pd.Series(out, index=close.index, name="RSI_14")

    deltas = np.diff(values)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    def _rsi(ag: float, al: float) -> float:
        if al == 0.0:
            return 100.0 if ag > 0.0 else 50.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    out[period] = _rsi(avg_gain, avg_loss)
    for i in range(period + 1, n):
        g = gains[i - 1]
        l = losses[i - 1]
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
        out[i] = _rsi(avg_gain, avg_loss)

    return pd.Series(out, index=close.index, name="RSI_14")


def compute_weekly_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    """Compute Wilder-smoothed weekly Average True Range (ATR)."""
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    n = len(df)
    out = np.full(n, np.nan, dtype=float)
    if n <= period:
        return pd.Series(out, index=df.index, name="ATR_14")

    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    atr = float(np.mean(tr[1 : period + 1]))
    out[period] = atr
    for i in range(period + 1, n):
        atr = (atr * (period - 1) + tr[i]) / period
        out[i] = atr
    return pd.Series(out, index=df.index, name="ATR_14")


def get_eligible_emas(num_weeks: int) -> list[int]:
    """Maturity gating: only compute/evaluate EMAs with enough weekly history."""
    return [p for p in EMA_PERIODS if num_weeks >= p]


def enrich_weekly_indicators(
    weekly_df: pd.DataFrame,
    is_live_week: bool = False,
    live_pace_ratio: float = 1.0,
    prefer_turnover_for_rvol: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Attach 50W/100W/200W EMAs, RSI, RVOL, Pace RVOL, ATR, and candle metrics."""
    if weekly_df is None or weekly_df.empty:
        return pd.DataFrame(), {"has_volume": False, "eligible_emas": []}

    df = weekly_df.copy()
    n = len(df)
    eligible = get_eligible_emas(n)

    for p in EMA_PERIODS:
        df[f"EMA_{p}"] = compute_sma_seeded_ema(df["Close"], p) if p in eligible else np.nan
        df[f"Dist_{p}_Pct"] = ((df["Close"] - df[f"EMA_{p}"]) / df[f"EMA_{p}"]) * 100.0
        # 6-week EMA slope
        df[f"EMA_{p}_Slope_Pct"] = ((df[f"EMA_{p}"] / df[f"EMA_{p}"].shift(6)) - 1.0) * 100.0

    df["RSI_14"] = compute_wilder_rsi(df["Close"], RSI_PERIOD)
    df["RSI_Diff_1W"] = df["RSI_14"] - df["RSI_14"].shift(1)
    df["RSI_Diff_3W"] = df["RSI_14"] - df["RSI_14"].shift(3)

    df["ATR_14"] = compute_weekly_atr(df, ATR_PERIOD)
    df["ATR_14_Pct"] = (df["ATR_14"] / df["Close"].replace(0, np.nan)) * 100.0

    # Choose best participation series (Turnover for indices if populated, else Volume)
    vol_col = "Volume"
    if prefer_turnover_for_rvol and "Turnover" in df.columns:
        recent_turn = df["Turnover"].iloc[-min(25, n) :]
        if (recent_turn > 0).sum() >= max(5, len(recent_turn) // 2):
            vol_col = "Turnover"

    vol_series = df[vol_col].astype(float)
    recent_completed = vol_series.iloc[:-1] if (is_live_week and n > 1) else vol_series
    tail_20 = recent_completed.iloc[-min(RVOL_WINDOW, len(recent_completed)) :]
    has_volume = bool((tail_20 > 0).sum() >= max(5, len(tail_20) // 2))

    # Baseline 20W SMA uses strictly prior 20 weeks (shift(1)) so current week never dilutes baseline
    df["Vol_SMA_20"] = vol_series.shift(1).rolling(RVOL_WINDOW, min_periods=10).mean()
    if has_volume:
        df["RVOL_Raw"] = vol_series / df["Vol_SMA_20"].replace(0, np.nan)
        df["RVOL_Adj"] = df["RVOL_Raw"].copy()
        if is_live_week and live_pace_ratio > 0 and n > 0:
            last_idx = df.index[-1]
            if pd.notna(df.loc[last_idx, "RVOL_Raw"]):
                df.loc[last_idx, "RVOL_Adj"] = df.loc[last_idx, "RVOL_Raw"] / live_pace_ratio
    else:
        df["RVOL_Raw"] = np.nan
        df["RVOL_Adj"] = np.nan

    # Candle geometry & gap guardrails
    bar_range = (df["High"] - df["Low"]).replace(0, np.nan)
    df["Close_Pos"] = ((df["Close"] - df["Low"]) / bar_range).clip(0.0, 1.0).fillna(0.5)
    body_low = np.minimum(df["Open"], df["Close"])
    body_high = np.maximum(df["Open"], df["Close"])
    df["Lower_Wick_Pct"] = ((body_low - df["Low"]) / bar_range).clip(0.0, 1.0).fillna(0.0)
    df["Upper_Wick_Pct"] = ((df["High"] - body_high) / bar_range).clip(0.0, 1.0).fillna(0.0)
    df["Is_Green"] = df["Close"] >= df["Open"]
    df["Weekly_Ret_Pct"] = ((df["Close"] / df["Close"].shift(1)) - 1.0) * 100.0
    df["Open_Gap_Pct"] = ((df["Open"] / df["Close"].shift(1)) - 1.0) * 100.0
    df["Abnormal_Gap"] = (df["Weekly_Ret_Pct"].abs() >= ABNORMAL_GAP_PCT) | (
        df["Open_Gap_Pct"].abs() >= 8.0
    )

    # Avg weekly turnover in Crore INR (when Volume & Close exist)
    if not prefer_turnover_for_rvol and has_volume:
        weekly_turnover_cr = (df["Close"] * df["Volume"]) / 1e7
        df["Weekly_Turnover_Cr"] = weekly_turnover_cr
        avg_turnover_cr = float(weekly_turnover_cr.iloc[-min(20, n) :].mean())
    elif "Turnover" in df.columns and has_volume:
        avg_turnover_cr = float(df["Turnover"].iloc[-min(20, n) :].mean())
    else:
        df["Weekly_Turnover_Cr"] = np.nan
        avg_turnover_cr = np.nan

    meta = {
        "has_volume": has_volume,
        "volume_source": vol_col if has_volume else "None",
        "eligible_emas": eligible,
        "total_weeks": n,
        "avg_weekly_turnover_cr": avg_turnover_cr,
    }
    return df, meta


def classify_ema_stack(row: pd.Series, eligible_emas: list[int]) -> str:
    """Classify structural EMA alignment at a given weekly row."""
    e50 = row.get("EMA_50")
    e100 = row.get("EMA_100")
    e200 = row.get("EMA_200")
    if 200 in eligible_emas and pd.notna(e50) and pd.notna(e100) and pd.notna(e200):
        if e50 > e100 > e200:
            return "BULLISH_STACK"
        if e50 < e100 < e200:
            return "BEARISH_STACK"
        return "MIXED_STACK"
    if 100 in eligible_emas and pd.notna(e50) and pd.notna(e100):
        return "PARTIAL_BULLISH" if e50 > e100 else "PARTIAL_BEARISH"
    if 50 in eligible_emas and pd.notna(e50):
        return "SINGLE_50W"
    return "INSUFFICIENT_HISTORY"


def find_ema_confluence(row: pd.Series, eligible_emas: list[int], threshold_pct: float = CONFLUENCE_PCT) -> list[str]:
    """Identify pairs of weekly EMAs converging within `threshold_pct`% of each other."""
    pairs: list[str] = []
    for i in range(len(eligible_emas)):
        for j in range(i + 1, len(eligible_emas)):
            p1, p2 = eligible_emas[i], eligible_emas[j]
            v1, v2 = row.get(f"EMA_{p1}"), row.get(f"EMA_{p2}")
            if pd.notna(v1) and pd.notna(v2) and v2 > 0:
                diff_pct = abs(v1 - v2) / ((v1 + v2) / 2.0) * 100.0
                if diff_pct <= threshold_pct:
                    pairs.append(f"{p1}W+{p2}W ({diff_pct:.1f}%)")
    return pairs
