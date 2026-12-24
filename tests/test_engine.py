"""Automated unit, live-feed smoke, and Streamlit AppTest suite for Triple EMA Scanner."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alerts import filter_alerts_for_dispatch, format_habit_d_telegram_messages, format_telegram_messages
from episode_engine import TouchEpisode, detect_rsi_divergence, find_touch_episodes
from indicators import compute_sma_seeded_ema, compute_wilder_rsi, enrich_weekly_indicators, get_eligible_emas
from scanner_service import load_single_asset_deep_dive, scan_nse_indices, scan_stock_universe
from trade_tracker import (
    add_trade,
    allocate_sniper_slots,
    close_trade,
    delete_trade,
    evaluate_habit_d_trade,
    mark_half_booked,
)
from verdict_engine import evaluate_asset, is_sniper_setup_fields, lookup_rule_backtest_accuracy, sniper_mask_df


def _make_synthetic_weekly(closes: list[float], volumes: list[float] | None = None, is_live_last: bool = False) -> pd.DataFrame:
    n = len(closes)
    dates = pd.date_range("2020-01-03", periods=n, freq="W-FRI")
    c = np.array(closes, dtype=float)
    o = c * 0.99
    h = c * 1.015
    l = c * 0.985
    v = np.array(volumes if volumes is not None else [1_000_000.0] * n, dtype=float)
    df = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v, "TradingDays": 5}, index=dates)
    df["IsClosed"] = True
    if is_live_last:
        df.iloc[-1, df.columns.get_loc("IsClosed")] = False
    return df


def test_sma_seeded_ema_and_maturity_gating() -> None:
    s = pd.Series(np.arange(1.0, 61.0))
    ema50 = compute_sma_seeded_ema(s, 50)
    assert ema50.iloc[:49].isna().all()
    assert ema50.iloc[49] == pytest.approx(np.mean(np.arange(1.0, 51.0)), rel=1e-6)
    alpha = 2.0 / 51.0
    expected_50 = 51.0 * alpha + ema50.iloc[49] * (1.0 - alpha)
    assert ema50.iloc[50] == pytest.approx(expected_50, rel=1e-6)

    assert get_eligible_emas(30) == []
    assert get_eligible_emas(55) == [50]
    assert get_eligible_emas(120) == [50, 100]
    assert get_eligible_emas(220) == [50, 100, 200]


def test_rsi_and_pace_rvol_and_no_volume_index_mode() -> None:
    closes = list(np.linspace(100, 200, 80))
    df = _make_synthetic_weekly(closes, volumes=[1_000_000.0] * 79 + [600_000.0], is_live_last=True)
    enriched, meta = enrich_weekly_indicators(df, is_live_week=True, live_pace_ratio=0.4)  # 2 of 5 days elapsed
    assert meta["has_volume"] is True
    assert enriched["RSI_14"].iloc[-1] > 70.0
    assert enriched["RVOL_Raw"].iloc[-1] == pytest.approx(0.6, rel=1e-2)
    assert enriched["RVOL_Adj"].iloc[-1] == pytest.approx(1.5, rel=1e-2)

    # Zero volume index mode
    df_novol = _make_synthetic_weekly(closes, volumes=[0.0] * 80, is_live_last=False)
    enriched_nv, meta_nv = enrich_weekly_indicators(df_novol, is_live_week=False)
    assert meta_nv["has_volume"] is False
    assert enriched_nv["RVOL_Adj"].isna().all()


def test_episode_hysteresis_groups_chop_and_captures_swing_retouch() -> None:
    # 60 warmup bars rising gently, then stay near EMA (within +-2%) for 6 weeks,
    # then rally +16% for 4 weeks (>+5% for >=2w and >=10%), then drop back to EMA
    base = list(np.linspace(100.0, 150.0, 60))
    df = _make_synthetic_weekly(base)
    ema_seed = compute_sma_seeded_ema(df["Close"], 50).iloc[-1]

    # 6 weeks chopping inside ±1.5% of EMA
    chop = [ema_seed * (1.0 + 0.01 * ((-1) ** k)) for k in range(6)]
    # Rally +18% away across 4 weeks
    rally = [ema_seed * 1.07, ema_seed * 1.12, ema_seed * 1.18, ema_seed * 1.15]
    # Return to EMA
    retouch = [ema_seed * 1.04, ema_seed * 1.005]

    full_closes = base + chop + rally + retouch
    full_df = _make_synthetic_weekly(full_closes)
    enriched, _ = enrich_weekly_indicators(full_df, is_live_week=False)
    res = find_touch_episodes(enriched, ema_period=50, zone_pct=2.0, min_swing_away_pct=10.0)

    completed = res["completed_episodes"]
    # The 6-week chop must collapse into ONE episode that later retouched cleanly!
    assert len(completed) == 1
    ep = completed[0]
    assert ep.first_direction == "RISE"
    assert ep.mfe_pct >= 12.0
    assert ep.return_to_ema_pct is not None and ep.return_to_ema_pct < 0
    assert ep.status == "COMPLETED_RETOUCH"


def test_verdict_confirmed_buy_live_watch_and_profit_book() -> None:
    # Construct 220 weeks rising trend then gentle pullback to 50W EMA
    up = list(np.linspace(100.0, 300.0, 215))
    tmp = _make_synthetic_weekly(up)
    e50 = compute_sma_seeded_ema(tmp["Close"], 50).iloc[-1]
    # Pull back over 5 weeks to land right on 50W EMA with RSI in 30-45 zone & strong green hammer close
    pull = [e50 * 1.08, e50 * 1.04, e50 * 1.01, e50 * 0.99, e50 * 1.002]
    vols = [1_000_000.0] * 219 + [1_600_000.0]
    df = _make_synthetic_weekly(up + pull, volumes=vols, is_live_last=False)
    # Give last candle strong lower wick & green close near high
    df.iloc[-1, df.columns.get_loc("Open")] = e50 * 0.985
    df.iloc[-1, df.columns.get_loc("Low")] = e50 * 0.96
    df.iloc[-1, df.columns.get_loc("High")] = e50 * 1.005
    df.iloc[-1, df.columns.get_loc("Close")] = e50 * 1.002

    enriched, meta = enrich_weekly_indicators(df, is_live_week=False)
    res = evaluate_asset("TESTSTOCK", "Test Stock", enriched, meta, is_live_week=False, asset_type="STOCK")
    assert res is not None
    assert res["ema_hit"] == "50W"
    assert res["conviction_score"] >= 55
    assert res["verdict"] in {"CONFIRMED BUY", "BUY ON DIP (Staggered)", "HOLD / TRAIL"}

    # Live mode version should tag LIVE WATCH when intra-week
    df_live = df.copy()
    df_live.iloc[-1, df_live.columns.get_loc("IsClosed")] = False
    enriched_l, meta_l = enrich_weekly_indicators(df_live, is_live_week=True, live_pace_ratio=0.6)
    res_live = evaluate_asset("TESTSTOCK", "Test Stock", enriched_l, meta_l, is_live_week=True, scan_mode="HYBRID")
    assert res_live is not None
    assert res_live["signal_status"] in {"LIVE WATCH", "CONFIRMED (Prior Close)"}

    # Violent extension above 50W EMA -> Profit Book alert
    spike = up + [340.0, 380.0, 420.0, 470.0]
    df_pb = _make_synthetic_weekly(spike, volumes=[1_000_000.0] * (len(spike) - 1) + [2_500_000.0])
    df_pb.iloc[-1, df_pb.columns.get_loc("High")] = 510.0
    df_pb.iloc[-1, df_pb.columns.get_loc("Open")] = 485.0
    df_pb.iloc[-1, df_pb.columns.get_loc("Close")] = 470.0  # Upper wick rejection climax
    enriched_pb, meta_pb = enrich_weekly_indicators(df_pb, is_live_week=False)
    res_pb = evaluate_asset("ROCKET", "Rocket Ltd", enriched_pb, meta_pb, is_live_week=False, enable_profit_radar=True)
    assert res_pb is not None
    assert "PROFIT BOOK" in res_pb["verdict"]


def test_alert_formatting_and_filtering() -> None:
    alerts = [
        {"symbol": "A", "conviction_score": 82, "verdict": "CONFIRMED BUY", "signal_status": "CONFIRMED", "ema_hit": "50W", "dist_pct": 0.4, "close": 100.0, "rsi_14": 39.0, "rvol": 1.3, "last_3_win_rate": 100.0, "last_3_avg_mfe": 20.0, "last_3_avg_mae": -4.0, "invalidation_px": 95.0},
        {"symbol": "B", "conviction_score": 45, "verdict": "LIVE WATCH", "signal_status": "LIVE WATCH", "ema_hit": "100W", "dist_pct": -1.1, "close": 200.0, "rsi_14": 42.0, "rvol": 0.9, "last_3_win_rate": None, "last_3_avg_mfe": None, "last_3_avg_mae": None, "invalidation_px": 190.0},
    ]
    filtered = filter_alerts_for_dispatch(alerts, {"min_conviction": 60, "include_live_watch": False, "include_profit_booking": True})
    assert [x["symbol"] for x in filtered] == ["A"]
    msgs = format_telegram_messages("NIFTY 50", filtered)
    assert len(msgs) == 1 and "CONFIRMED BUY" in msgs[0]

    hd_msgs = format_habit_d_telegram_messages(
        [
            {
                "symbol": "TATASTEEL",
                "action_status": "BOOK 50% NOW (+10% Hit!)",
                "buy_price": 157.6,
                "current_px": 174.0,
                "unrealized_pct": 10.4,
                "peak_high": 175.0,
                "step1_target_px": 173.36,
                "active_sl": 152.08,
                "half_booked": False,
                "ltcg_progress": "4W / 52W",
                "tax_tier": "STCG (20%)",
                "next_instruction": "Sell 50% near 174.00 and raise SL to 157.60.",
            }
        ]
    )
    assert len(hd_msgs) == 1 and "BOOK 50% NOW" in hd_msgs[0] and "TATASTEEL" in hd_msgs[0]


def test_live_smoke_nifty50_and_nse_index_deep_dive() -> None:
    # Verify real network integration on 1 stock + 2 NSE indices (Yahoo+NSE and pure NSE)
    stock_dd = load_single_asset_deep_dive("RELIANCE", asset_type="STOCK")
    assert "error" not in stock_dd
    assert len(stock_dd["weekly_df"]) >= 200
    assert 50 in stock_dd["meta"]["eligible_emas"]

    idx_dd = load_single_asset_deep_dive("NIFTY METAL", asset_type="INDEX")
    assert "error" not in idx_dd
    assert len(idx_dd["weekly_df"]) >= 500
    assert 200 in idx_dd["meta"]["eligible_emas"]

    mid_dd = load_single_asset_deep_dive("NIFTY MIDCAP 150", asset_type="INDEX")
    assert "error" not in mid_dd
    assert len(mid_dd["weekly_df"]) >= 350
    assert 200 in mid_dd["meta"]["eligible_emas"]
    assert mid_dd["meta"]["has_volume"] is True


def test_divergence_calibration_and_rs_delivery_scoring() -> None:
    prev_ep = TouchEpisode(
        ema_period=200,
        touch_date="2025-04-11",
        touch_close=133.0,
        ema_at_touch=125.0,
        dist_pct=6.4,
        rsi_at_touch=43.0,
        rvol_at_touch=1.1,
        prior_13w_ret_pct=5.0,
        prior_trend="UPTREND",
        ema_slope_pct=1.2,
        first_direction="RISE",
        first_move_pct=35.0,
        mfe_pct=35.0,
        mae_pct=-2.0,
        peak_before_retouch_pct=35.0,
        return_to_ema_pct=-15.0,
        retouch_date="2026-12-11",
        weeks_elapsed=80,
        status="COMPLETED_RETOUCH",
        outcome="CLEAN_BOUNCE",
    )
    # Higher price low on rising support must NOT trigger Bearish Divergence
    assert detect_rsi_divergence(163.0, 37.6, [prev_ep], is_support_pullback=True) == "NONE"
    # Approaching overhead falling resistance with weaker RSI SHOULD trigger Bearish Divergence
    assert detect_rsi_divergence(163.0, 37.6, [prev_ep], is_support_pullback=False) == "BEARISH_DIVERGENCE"

    # Rotation Dip at 100W with strong delivery + RVOL should NOT be penalized as VALUE TRAP
    up = list(np.linspace(100.0, 220.0, 215))
    tmp = _make_synthetic_weekly(up)
    e100 = compute_sma_seeded_ema(tmp["Close"], 100).iloc[-1]
    pull = [e100 * 1.15, e100 * 1.08, e100 * 1.03, e100 * 0.99, e100 * 1.005]
    vols = [1_000_000.0] * 219 + [2_000_000.0]
    df_rot = _make_synthetic_weekly(up + pull, volumes=vols)
    df_rot.iloc[-1, df_rot.columns.get_loc("Open")] = e100 * 0.99
    df_rot.iloc[-1, df_rot.columns.get_loc("Low")] = e100 * 0.975
    df_rot.iloc[-1, df_rot.columns.get_loc("High")] = e100 * 1.01
    df_rot.iloc[-1, df_rot.columns.get_loc("Close")] = e100 * 1.005
    enriched_r, meta_r = enrich_weekly_indicators(df_rot, is_live_week=False)
    res_rot = evaluate_asset(
        "ROTSTOCK",
        "Rotation Stock",
        enriched_r,
        meta_r,
        is_live_week=False,
        nifty_regime={"regime": "BULLISH", "ret_13w": 6.0, "ret_26w": 12.0},
        delivery_info={"deliv_pct": 65.0},
    )
    assert res_rot is not None
    assert res_rot["rs_label"] == "ROTATION DIP"
    assert res_rot["delivery_pct"] == 65.0


def test_sniper_mode_logic_and_mask() -> None:
    assert is_sniper_setup_fields(
        ema_stack="BULLISH_STACK",
        ema_period=200,
        ema_slope_pct=0.4,
        close_pos=0.65,
        is_green=False,
    ) is True
    assert is_sniper_setup_fields(
        ema_stack="BULLISH_STACK",
        ema_period=200,
        ema_slope_pct=0.4,
        close_pos=0.25,
        is_green=True,
    ) is True
    # Weak red close on 200W or 100W EMA should NOT qualify for Sniper Mode
    assert is_sniper_setup_fields(
        ema_stack="BULLISH_STACK",
        ema_period=200,
        ema_slope_pct=0.4,
        close_pos=0.20,
        is_green=False,
    ) is False
    assert is_sniper_setup_fields(
        ema_stack="BULLISH_STACK",
        ema_period=100,
        ema_slope_pct=0.4,
        close_pos=0.80,
        is_green=True,
    ) is False
    # Non-Bullish Stack or RSI > 60 on 200W EMA must NOT qualify for Strict Sniper Mode
    assert is_sniper_setup_fields(
        ema_stack="PARTIAL_BULLISH",
        ema_period=200,
        ema_slope_pct=0.4,
        close_pos=0.80,
        is_green=True,
        rsi_14=45.0,
    ) is False
    assert is_sniper_setup_fields(
        ema_stack="BULLISH_STACK",
        ema_period=200,
        ema_slope_pct=0.4,
        close_pos=0.80,
        is_green=True,
        rsi_14=62.5,
    ) is False
    # Fallback DataFrame mask without precomputed is_sniper column
    df = pd.DataFrame(
        [
            {"ema_stack": "BULLISH_STACK", "ema_period": 200, "ema_slope_pct": 0.5, "close_pos": 0.7, "is_green_candle": True, "rsi_14": 44.0},
            {"ema_stack": "PARTIAL_BULLISH", "ema_period": 200, "ema_slope_pct": 0.5, "close_pos": 0.8, "is_green_candle": True, "rsi_14": 44.0},
            {"ema_stack": "BULLISH_STACK", "ema_period": 200, "ema_slope_pct": 0.5, "close_pos": 0.8, "is_green_candle": True, "rsi_14": 63.0},
            {"ema_stack": "BULLISH_STACK", "ema_period": 200, "ema_slope_pct": 0.5, "close_pos": 0.2, "is_green_candle": False, "rsi_14": 44.0},
            {"ema_stack": "BULLISH_STACK", "ema_period": 100, "ema_slope_pct": 0.5, "close_pos": 0.8, "is_green_candle": True, "rsi_14": 44.0},
        ]
    )
    assert sniper_mask_df(df).tolist() == [True, False, False, False, False]

    pct_n50, lbl_n50 = lookup_rule_backtest_accuracy(
        "NIFTY 50", ema_stack="BULLISH_STACK", ema_period=200, ema_slope=0.5, is_sniper=True
    )
    assert pct_n50 == 64.4 and "N50 10Y" in lbl_n50
    pct_nx, lbl_nx = lookup_rule_backtest_accuracy(
        "NIFTY NEXT 50", ema_stack="BULLISH_STACK", ema_period=200, ema_slope=0.5, is_sniper=True
    )
    assert pct_nx == 67.3 and "Next50 10Y" in lbl_nx


def test_habit_d_trade_tracker_phases(tmp_path: Path) -> None:
    db_file = tmp_path / "trades.json"
    tr = add_trade(
        symbol="TESTCO",
        buy_price=100.0,
        initial_sl=95.0,
        buy_date="2024-01-05",
        capital_inr=100000.0,
        path=db_file,
    )
    # Build weekly bars: holds near 105 -> hits 114 (+14%, passing +12% Step 1) -> peaks at 160 over 60 weeks -> pulls back to 132
    closes_p1 = [100.0, 103.0, 106.0, 114.0]
    wdf1 = _make_synthetic_weekly(closes_p1)
    wdf1.index = pd.date_range("2024-01-05", periods=4, freq="W-FRI")
    ev1 = evaluate_habit_d_trade(tr, wdf1)
    assert ev1["action_status"] == "BOOK 50% NOW (+12% Hit!)"
    assert ev1["step1_target_px"] == 112.0

    assert mark_half_booked(tr["id"], booked_price=112.0, booked_date="2024-01-26", path=db_file)
    from trade_tracker import load_trades

    tr2 = load_trades(db_file)[0]
    closes_p2 = [100.0] + [115.0] * 55 + [160.0, 152.0]
    wdf2 = _make_synthetic_weekly(closes_p2)
    wdf2.index = pd.date_range("2024-01-05", periods=len(closes_p2), freq="W-FRI")
    ev2 = evaluate_habit_d_trade(tr2, wdf2)
    assert ev2["action_status"] == "TRAIL 2ND HALF (Risk-Free)"
    assert ev2["days_held"] > 365
    assert ev2["tax_tier"] == "LTCG (12.5%)"
    assert ev2["active_sl"] == pytest.approx(round(160.0 * 1.015 * 0.85, 2), rel=1e-2)

    # Verify exact 366-day (>365) vs 364-day STCG boundary on closed trade
    from trade_tracker import _post_tax_pct
    assert _post_tax_pct(10.0, 365) == pytest.approx(8.0)
    assert _post_tax_pct(10.0, 366) == pytest.approx(8.75)

    # Drop below -15% trailing stop triggers EXIT 2ND HALF
    wdf3 = _make_synthetic_weekly(closes_p2 + [130.0])
    wdf3.index = pd.date_range("2024-01-05", periods=len(closes_p2) + 1, freq="W-FRI")
    ev3 = evaluate_habit_d_trade(tr2, wdf3)
    assert ev3["action_status"] == "EXIT 2ND HALF (Trailing SL Hit!)"

    assert close_trade(tr["id"], exit_price=130.0, path=db_file)
    assert delete_trade(tr["id"], path=db_file)


def test_allocate_sniper_slots_four_rules() -> None:
    trades = [
        {"symbol": "NTPC", "buy_price": 300.0, "capital_inr": 250000.0, "half_booked": True, "half_booked_price": 336.0, "status": "OPEN", "industry": "Power"},
        {"symbol": "COALINDIA", "buy_price": 400.0, "capital_inr": 250000.0, "half_booked": False, "status": "OPEN", "industry": "Metals, Mining & Minerals"},
        {"symbol": "ONGC", "buy_price": 200.0, "capital_inr": 250000.0, "half_booked": False, "status": "OPEN", "industry": "Oil Gas & Consumable Fuels"},
    ]
    # Total pool = 10,00,000 + NTPC Step-1 realized +15,000 = 10,15,000; Pool / 4 = 2,54,000
    # Deployed = 1.25L (NTPC 50% freed!) + 5.0L = 6.25L; Free cash = 3,90,000 (1 full slot 2.54L + 1 partial 1.36L >= 40%)
    alerts = [
        {"symbol": "NTPC", "verdict": "CONFIRMED BUY", "is_sniper": True, "conviction_score": 95, "delivery_pct": 65.0, "industry": "Power", "dist_pct": 0.5, "source_universe": "NIFTY 50"},
        {"symbol": "NONSNIPER100W", "verdict": "CONFIRMED BUY", "is_sniper": False, "conviction_score": 94, "delivery_pct": 70.0, "industry": "Information Technology", "dist_pct": 0.2, "source_universe": "NIFTY 50"},
        {"symbol": "POWERGRID", "verdict": "CONFIRMED BUY", "is_sniper": True, "conviction_score": 92, "delivery_pct": 62.0, "industry": "Power", "dist_pct": 0.8, "source_universe": "NIFTY 50"},
        {"symbol": "INFY", "verdict": "CONFIRMED BUY", "is_sniper": True, "conviction_score": 84, "delivery_pct": 58.0, "industry": "Information Technology", "dist_pct": 1.1, "source_universe": "NIFTY 50"},
        {"symbol": "BAJAJHLDNG", "verdict": "CONFIRMED BUY", "is_sniper": True, "conviction_score": 82, "delivery_pct": 54.0, "industry": "Financial Services", "dist_pct": 1.2, "source_universe": "NIFTY NEXT 50"},
    ]
    enriched, summary = allocate_sniper_slots(
        alerts,
        trades,
        total_pool_inr=1000000.0,
        universe_name="NIFTY 50 + NIFTY NEXT 50 (Combined)",
        sniper_only=True,
        compound_realized_pnl=True,
    )
    by_sym = {a["symbol"]: a for a in enriched}

    assert summary["realized_pnl_inr"] == pytest.approx(15000.0)
    assert summary["effective_pool_inr"] == pytest.approx(1015000.0)
    assert summary["deployed_inr"] == pytest.approx(625000.0)
    assert summary["available_cash_inr"] == pytest.approx(390000.0)
    assert summary["full_slots_free"] == 1
    assert "ALREADY HELD" in by_sym["NTPC"]["slot_recommendation"]
    assert "Non-Sniper" in by_sym["NONSNIPER100W"]["slot_recommendation"]
    assert by_sym["NONSNIPER100W"]["recommended_capital_inr"] == 0.0
    # INFY has a fresh sector (IT) unlike POWERGRID (Power), so INFY gets Priority #1 full slot!
    assert by_sym["INFY"]["slot_recommendation"].startswith("PRIORITY BUY #1")
    assert by_sym["INFY"]["recommended_capital_inr"] == summary["trade_size_inr"]
    # Cross-ranked NEXT 50 BAJAJHLDNG (fresh Financial Services) takes the partial slot #2 ahead of duplicate-sector POWERGRID!
    assert by_sym["BAJAJHLDNG"]["slot_recommendation"].startswith("PARTIAL SLOT #2")
    assert by_sym["POWERGRID"]["slot_recommendation"].startswith("WAITLIST")


def test_ongoing_trend_hit10_cleanly_and_cache_year_guard() -> None:
    from data_manager import _cache_truncated_for_years

    # Cache guard: 10Y slice triggers refetch when 15Y is requested, while 3Y young IPO and 15Y full do not
    idx_10y = pd.date_range("2016-12-22", "2026-12-18", freq="B")
    idx_3y = pd.date_range("2023-12-22", "2026-12-18", freq="B")
    idx_15y = pd.date_range("2011-12-22", "2026-12-18", freq="B")
    assert _cache_truncated_for_years(pd.DataFrame({"Close": 1.0}, index=idx_10y), 15) is True
    assert _cache_truncated_for_years(pd.DataFrame({"Close": 1.0}, index=idx_10y), 10) is False
    assert _cache_truncated_for_years(pd.DataFrame({"Close": 1.0}, index=idx_3y), 15) is False
    assert _cache_truncated_for_years(pd.DataFrame({"Close": 1.0}, index=idx_15y), 15) is False

    # ONGOING_TREND that dropped -14% without hitting +10% must have hit_10_cleanly=False
    base = [100.0] * 60
    tmp = _make_synthetic_weekly(base)
    e50 = compute_sma_seeded_ema(tmp["Close"], 50).iloc[-1]
    drop_trend = [e50 * 1.005, e50 * 0.94, e50 * 0.88, e50 * 0.86, e50 * 0.85]
    enr, _ = enrich_weekly_indicators(_make_synthetic_weekly(base + drop_trend), is_live_week=False)
    res = find_touch_episodes(enr, ema_period=50, zone_pct=2.0, min_swing_away_pct=10.0)
    ongoing = [e for e in res["completed_episodes"] if e.status == "ONGOING_TREND"]
    assert ongoing and ongoing[-1].hit_10_cleanly is False


def test_dual_playbook_profiles_and_isolation() -> None:
    from config import get_strategy_profile

    n50_prof = get_strategy_profile("NIFTY 50 + NIFTY NEXT 50 (Combined)")
    mid_prof = get_strategy_profile("NIFTY MIDCAP 150")
    assert (n50_prof["zone_pct"], n50_prof["min_swing_pct"], n50_prof["step1_pct"], n50_prof["trail_pct"], n50_prof["pool_divisor"], n50_prof["idle_vehicle"]) == (2.0, 10.0, 12.0, 15.0, 4, "NIFTYBEES")
    assert (mid_prof["zone_pct"], mid_prof["min_swing_pct"], mid_prof["step1_pct"], mid_prof["trail_pct"], mid_prof["pool_divisor"], mid_prof["idle_vehicle"]) == (3.0, 18.0, 13.0, 20.0, 5, "MID150BEES")

    wdf = _make_synthetic_weekly([100.0, 105.0, 114.0, 125.0, 104.0])
    wdf["IsClosed"] = True
    mid_tr = {
        "id": "m1", "symbol": "PERSISTENT", "buy_price": 100.0, "initial_sl": 90.0,
        "buy_date": wdf.index[0].strftime("%Y-%m-%d"), "capital_inr": 200000.0,
        "half_booked": True, "half_booked_price": 113.0, "half_booked_date": wdf.index[2].strftime("%Y-%m-%d"),
        "status": "OPEN", "playbook_key": "MIDCAP_150", "step1_pct": 13.0, "trail_pct": 20.0, "idle_vehicle": "MID150BEES",
    }
    ev_mid = evaluate_habit_d_trade(mid_tr, wdf)
    assert ev_mid["step1_target_px"] == pytest.approx(113.0)
    # _make_synthetic_weekly sets High = Close * 1.015 -> peak=126.875, -20% trail = 101.50; close=104 holds!
    assert ev_mid["trail_sl"] == pytest.approx(round(125.0 * 1.015 * 0.80, 2))
    assert "TRAIL 2ND HALF" in ev_mid["action_status"]

    # MIDCAP_150 Pool/5 allocator must NOT see LARGE_NEXT50 trades and vice versa
    mixed_trades = [
        mid_tr,
        {"id": "n1", "symbol": "NTPC", "buy_price": 300.0, "capital_inr": 250000.0, "half_booked": False, "status": "OPEN", "playbook_key": "LARGE_NEXT50"},
    ]
    _, sum_n50 = allocate_sniper_slots([], mixed_trades, 1_000_000.0, universe_name="NIFTY 50 + NIFTY NEXT 50 (Combined)")
    _, sum_mid = allocate_sniper_slots([], mixed_trades, 1_000_000.0, universe_name="NIFTY MIDCAP 150")
    assert sum_n50["pool_divisor"] == 4 and sum_n50["deployed_inr"] == pytest.approx(250000.0) and sum_n50["idle_vehicle"] == "NIFTYBEES"
    assert sum_mid["pool_divisor"] == 5 and sum_mid["deployed_inr"] == pytest.approx(100000.0) and sum_mid["idle_vehicle"] == "MID150BEES"

    import inspect
    from scanner_service import load_single_asset_deep_dive
    assert "universe_name" in inspect.signature(load_single_asset_deep_dive).parameters


def test_telegram_order_ticket_and_etf_units() -> None:
    from alerts import compute_order_execution_ticket, format_telegram_messages

    sample = {
        "symbol": "BPCL",
        "ema_hit": "200W",
        "dist_pct": 1.2,
        "verdict": "CONFIRMED BUY",
        "is_sniper": True,
        "conviction_score": 89,
        "signal_status": "CONFIRMED (Prior Close)",
        "close": 296.05,
        "invalidation_px": 277.49,
        "rsi_14": 46.4,
        "rvol": 1.35,
        "recommended_capital_inr": 250000.0,
        "habit_d_step1_pct": 12.0,
        "habit_d_trail_pct": 15.0,
        "idle_vehicle": "NIFTYBEES",
        "slot_recommendation": "PRIORITY BUY #1 — Deploy ₹250,000",
    }
    tk = compute_order_execution_ticket(sample, etf_price=290.38)
    assert tk["buy_qty"] == 844  # 250000 // 296.05
    assert tk["half_qty"] == 422
    assert tk["etf_units"] == 861  # ceil(249866.20 / 290.38)

    msgs = format_telegram_messages("NIFTY 50 + NEXT 50", [sample], etf_prices={"NIFTYBEES": 290.38})
    body = "\n".join(msgs)
    assert "BUY <b>844 sh</b>" in body
    assert "SELL <b>861 NIFTYBEES</b>" in body
    assert "SELL <b>422 sh</b>" in body


def test_streamlit_app_renders_without_error() -> None:
    import py_compile
    from streamlit.testing.v1 import AppTest

    py_compile.compile(str(PROJECT_ROOT / "app.py"), doraise=True)
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 5


def test_cloud_github_sync_roundtrip_and_retry(tmp_path, monkeypatch) -> None:
    import base64
    import json
    import requests
    import cloud_sync

    fake_settings_path = tmp_path / "alert_settings.json"
    fake_settings_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cloud_sync, "SETTINGS_FILE", fake_settings_path)
    monkeypatch.delenv("GITHUB_SYNC_REPO", raising=False)
    monkeypatch.delenv("GITHUB_SYNC_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_SYNC_BRANCH", raising=False)
    cloud_sync._SHA_CACHE.clear()

    assert cloud_sync.is_github_sync_enabled() is False

    monkeypatch.setenv("GITHUB_SYNC_REPO", "owner/private-repo")
    monkeypatch.setenv("GITHUB_SYNC_TOKEN", "ghp_testtoken123")
    monkeypatch.setenv("GITHUB_SYNC_BRANCH", "main")
    assert cloud_sync.is_github_sync_enabled() is True

    class _Resp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict:
            return self._payload

    remote_payload = [{"id": "t1", "symbol": "COALINDIA", "status": "OPEN"}]
    encoded = base64.b64encode(json.dumps(remote_payload).encode("utf-8")).decode("ascii")
    put_calls = {"n": 0}

    def fake_get(url, headers=None, params=None, timeout=12):
        return _Resp(200, {"sha": "sha_old" if put_calls["n"] == 0 else "sha_new", "content": encoded})

    def fake_put(url, headers=None, json=None, timeout=15):
        put_calls["n"] += 1
        if put_calls["n"] == 1:
            return _Resp(409, {"message": "sha mismatch"})
        assert json["sha"] == "sha_new"
        return _Resp(200, {"content": {"sha": "sha_final"}})

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "put", fake_put)

    local_trades = tmp_path / "my_trades.json"
    ok_pull, msg_pull = cloud_sync.pull_json_from_github("data/my_trades.json", local_trades)
    assert ok_pull is True
    assert json.loads(local_trades.read_text(encoding="utf-8"))[0]["symbol"] == "COALINDIA"

    ok_push, msg_push = cloud_sync.push_json_to_github(
        "data/my_trades.json",
        [{"id": "t1", "symbol": "COALINDIA", "status": "HALF_BOOKED"}],
    )
    assert ok_push is True
    assert put_calls["n"] == 2
    assert cloud_sync._SHA_CACHE["data/my_trades.json"] == "sha_final"


def test_dynamic_catastrophe_gtt_and_warning_tags() -> None:
    from alerts import compute_order_execution_ticket, format_habit_d_telegram_messages, format_telegram_messages
    from trade_tracker import evaluate_habit_d_trade

    dates = pd.date_range("2026-01-02", periods=6, freq="W-FRI")
    wdf = pd.DataFrame(
        {
            "Open": [1000.0] * 6,
            "High": [1050.0, 1080.0, 1140.0, 1150.0, 1120.0, 1100.0],
            "Low": [980.0] * 6,
            "Close": [1000.0, 1040.0, 1135.0, 1140.0, 1090.0, 1080.0],
            "IsClosed": [True] * 6,
        },
        index=dates,
    )
    t_mid = {
        "id": "m1",
        "symbol": "XYZMID",
        "buy_date": "2026-01-02",
        "buy_price": 1000.0,
        "initial_sl": 860.0,
        "capital_inr": 200000.0,
        "playbook_key": "MIDCAP_150",
        "half_booked": False,
        "status": "OPEN",
    }
    ev1 = evaluate_habit_d_trade(t_mid, wdf)
    assert ev1["cat_sl_pct"] == 28.0
    assert ev1["cat_trigger_px"] == 720.0
    assert ev1["cat_limit_px"] == 705.6
    assert ev1["total_qty"] == 200
    assert ev1["half_qty"] == 100
    assert ev1["cat_gtt_status"] == "ACTIVE_100"

    t_mid["half_booked"] = True
    t_mid["half_booked_price"] = 1130.0
    ev2 = evaluate_habit_d_trade(t_mid, wdf)
    assert ev2["cat_gtt_status"] == "CANCEL_OR_HALVE"
    assert "Cancel old 200-sh Catastrophe GTT" in ev2["cat_gtt_guide"]
    hd_msg = "\n".join(format_habit_d_telegram_messages([ev2]))
    assert "Cancel old 200-sh Crash GTT" in hd_msg

    sample_alert = {
        "symbol": "NTPC",
        "ema_hit": "200W",
        "dist_pct": 2.5,
        "verdict": "CONFIRMED BUY",
        "is_sniper": True,
        "conviction_score": 88,
        "signal_status": "CONFIRMED (Prior Close)",
        "close": 1000.0,
        "invalidation_px": 920.0,
        "rsi_14": 44.0,
        "rvol": 1.1,
        "recommended_capital_inr": 250000.0,
        "habit_d_step1_pct": 12.0,
        "habit_d_trail_pct": 15.0,
        "idle_vehicle": "NIFTYBEES",
        "earnings_within_7d": True,
        "earnings_days_away": 4,
        "earnings_date": "2027-01-28",
        "warn_wide_sl": True,
        "entry_risk_pct": 16.0,
    }
    tk = compute_order_execution_ticket(sample_alert, etf_price=290.0)
    assert tk["cat_pct"] == 25.0
    assert tk["cat_trigger_px"] == 750.0
    assert tk["cat_limit_px"] == 735.0
    tg_txt = "\n".join(format_telegram_messages("NIFTY 50 + NEXT 50", [sample_alert], etf_prices={"NIFTYBEES": 290.0}))
    assert "Crash GTT (-25%" in tg_txt
    assert "EARNINGS 4d" in tg_txt
    assert "Wide SL (16.0%)" in tg_txt


def test_nse_holiday_shifts_week_close_to_thursday() -> None:
    from datetime import date, datetime
    from data_manager import IST, build_weekly_bars, effective_week_close_date, get_current_week_holiday_notice

    eff_d, desc = effective_week_close_date(date(2026, 12, 25), {date(2026, 12, 25): "Christmas"})
    assert eff_d == date(2026, 12, 24)
    assert desc == "Christmas"

    days = pd.date_range("2026-12-21", "2026-12-24", freq="B")
    daily = pd.DataFrame(
        {"Open": 100.0, "High": 105.0, "Low": 98.0, "Close": 102.0, "Volume": 100000.0},
        index=days,
    )
    # Thursday 11:00 AM IST -> still live; Thursday 15:35 PM IST -> closed (because Friday Dec 25 is Christmas)
    _, is_live_am, _ = build_weekly_bars(daily, now_ist=datetime(2026, 12, 24, 11, 0, tzinfo=IST))
    w_pm, is_live_pm, pace_pm = build_weekly_bars(daily, now_ist=datetime(2026, 12, 24, 15, 35, tzinfo=IST))
    assert is_live_am is True
    assert is_live_pm is False
    assert bool(w_pm["IsClosed"].iloc[-1]) is True
    assert pace_pm == 1.0

    notice = get_current_week_holiday_notice(now_ist=datetime(2026, 12, 24, 11, 0, tzinfo=IST))
    assert notice is not None and "Christmas" in notice and "TODAY" in notice

    from run_telegram_check import should_run_scheduled_check
    # Normal week (Dec 17 Thu / Dec 18 Fri 2026): Thursday skips, Friday runs
    assert should_run_scheduled_check(datetime(2026, 12, 17, 15, 10, tzinfo=IST))[0] is False
    assert should_run_scheduled_check(datetime(2026, 12, 18, 15, 10, tzinfo=IST))[0] is True
    # Christmas holiday week (Dec 24 Thu / Dec 25 Fri 2026): Thursday runs, Friday skips
    assert should_run_scheduled_check(datetime(2026, 12, 24, 15, 10, tzinfo=IST))[0] is True
    assert should_run_scheduled_check(datetime(2026, 12, 25, 15, 10, tzinfo=IST))[0] is False
