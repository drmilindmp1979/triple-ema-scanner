"""Comprehensive unit tests for etf_rotation.py (All-32 · MTM Pool/4 · Ride 50W EMA)."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import ETF_ROTATION_WATCHLIST  # noqa: E402
from etf_rotation import (  # noqa: E402
    EtfTaxLedger,
    allocate_etf_slots,
    calc_etf_side_charges,
    calc_xirr,
    close_etf_position,
    compute_etf_portfolio_metrics,
    evaluate_etf_position,
    format_etf_rotation_telegram_messages,
    fy_label,
    load_etf_portfolio,
    mark_etf_armed_50w,
    record_etf_buy,
    record_etf_deposit_or_withdrawal,
    record_etf_tax_payment,
    send_etf_rotation_telegram_alerts,
)


def _synth_weekly(closes: list[float], highs: list[float] | None = None, ema50s: list[float] | None = None) -> pd.DataFrame:
    dates = pd.date_range("2025-01-03", periods=len(closes), freq="W-FRI")
    c_arr = np.array(closes, dtype=float)
    h_arr = np.array(highs, dtype=float) if highs is not None else c_arr * 1.01
    e50 = np.array(ema50s, dtype=float) if ema50s is not None else c_arr * 0.90
    return pd.DataFrame(
        {
            "Open": c_arr,
            "High": h_arr,
            "Low": c_arr * 0.99,
            "Close": c_arr,
            "Volume": 1000.0,
            "EMA_50": e50,
            "IsClosed": True,
        },
        index=dates,
    )


def test_watchlist_has_exact_32_entries() -> None:
    assert len(ETF_ROTATION_WATCHLIST) == 32
    names = [x[0] for x in ETF_ROTATION_WATCHLIST]
    assert len(set(names)) == 32
    assert "NIFTY 50" in names and "NIFTY IND DEFENCE" in names and "SELECTIPO" in names
    proxies = {x[0]: x[4] for x in ETF_ROTATION_WATCHLIST}
    # Verify user's exact Zerodha Kite ETF tickers
    assert proxies["NIFTY IND TOURISM"] == "MOTOUR"
    assert proxies["NIFTY IND DEFENCE"] == "MODEFENCE"
    assert proxies["NIFTY CAPITAL MKT"] == "MOCAPITAL"
    assert proxies["NIFTY NEW CONSUMP"] == "CONSUMER"
    assert proxies["NIFTY INTERNET"] == "INTERNET"
    assert proxies["NIFTY ALPHA 50"] == "ALPHAETF"
    assert proxies["NIFTY MIDCAP 150"] == "MIDCAPETF"
    assert proxies["NIFTY MID SELECT"] == "MIDSELIETF"
    assert proxies["NIFTY FIN SERVICE"] == "FINIETF"


def test_etf_statutory_charges_accuracy() -> None:
    # Zerodha HUF Buy ₹2,50,000 equity ETF: min(₹20, 0.1% = ₹250) = ₹20 brokerage + stamp 0.015% (37.50) + exch+sebi+GST
    buy_huf = calc_etf_side_charges(250000.0, "BUY", brokerage_flat=20.0, brokerage_pct=0.1, brokerage_is_lower_of=True, dp_charge_on_sell=15.34, is_equity_etf=True)
    assert buy_huf["brokerage"] == pytest.approx(20.0)
    assert buy_huf["stt"] == 0.0
    assert buy_huf["stamp"] == pytest.approx(37.50)
    assert buy_huf["dp"] == 0.0

    # Small ₹10,000 Zerodha HUF Buy: min(₹20, 0.1% = ₹10) = ₹10 brokerage
    buy_small = calc_etf_side_charges(10000.0, "BUY", brokerage_flat=20.0, brokerage_pct=0.1, brokerage_is_lower_of=True, dp_charge_on_sell=15.34, is_equity_etf=True)
    assert buy_small["brokerage"] == pytest.approx(10.0)

    # Buy ₹2,50,000 equity ETF, Rs 0 brokerage (Individual/Dhan): stamp 0.015% (37.50), exch+sebi+GST
    buy_c = calc_etf_side_charges(250000.0, "BUY", brokerage_flat=0.0, brokerage_pct=0.0, dp_charge_on_sell=15.34, is_equity_etf=True)
    assert buy_c["stt"] == 0.0
    assert buy_c["stamp"] == pytest.approx(37.50)
    assert buy_c["dp"] == 0.0
    assert buy_c["brokerage"] == 0.0
    assert buy_c["total"] > 37.50

    # Sell ₹3,00,000 equity ETF (Zerodha HUF): STT = 0.001% (3.00), DP = 15.34 (13 + 18% GST), Brokerage = min(20, 300) = 20
    sell_c = calc_etf_side_charges(300000.0, "SELL", brokerage_flat=20.0, brokerage_pct=0.1, brokerage_is_lower_of=True, dp_charge_on_sell=15.34, is_equity_etf=True)
    assert sell_c["stt"] == pytest.approx(3.00)
    assert sell_c["stamp"] == 0.0
    assert sell_c["dp"] == pytest.approx(15.34)
    assert sell_c["brokerage"] == pytest.approx(20.0)
    assert sell_c["total"] == pytest.approx(20.0 + 3.0 + sell_c["exch"] + sell_c["sebi"] + sell_c["gst"] + 15.34, abs=0.02)


def test_xirr_npv_zero() -> None:
    cfs = [
        (pd.Timestamp("2024-01-01"), -1000000.0),
        (pd.Timestamp("2025-01-01"), -1000000.0),
        (pd.Timestamp("2026-01-01"), 2500000.0),
    ]
    rate = calc_xirr(cfs)
    r = rate / 100.0
    t0 = cfs[0][0]
    npv = sum(a / ((1.0 + r) ** ((d - t0).days / 365.25)) for d, a in cfs)
    assert abs(npv) < 500.0  # rounding to 2 decimal places in %


def test_fy_tax_ledger_with_exemption_and_carry_forward() -> None:
    tl = EtfTaxLedger(ltcg_exemption_inr=125000.0)
    # FY2024-25: STCL -50,000
    tl.record_gain("2025-02-10", "2024-11-10", -50000.0)
    # FY2025-26: STCG +80,000 (net taxable = 30,000 -> tax 6,000), LTCG +2,25,000 (taxable = 1,00,000 -> tax 12,500)
    tl.record_gain("2025-06-15", "2025-02-01", 80000.0)
    tl.record_gain("2025-07-01", "2024-05-01", 225000.0)
    tl.record_payment("FY2025-26", 10000.0)
    rows, due, paid, debt = tl.compute_ledger()
    assert due == pytest.approx(6000.0 + 12500.0)
    assert paid == pytest.approx(10000.0)
    assert debt == pytest.approx(8500.0)
    assert rows[-1]["FY"] == "FY2025-26"


def test_phase1_phase2_ride_50w_evaluation() -> None:
    # Phase 1: hold below +15%, above -25% SL
    w_hold = _synth_weekly([100.0, 92.0, 108.0], ema50s=[105.0, 104.0, 103.0])
    pos = {"id": "p1", "index_name": "NIFTY AUTO", "etf_ticker": "AUTOBEES", "buy_date": "2025-01-03", "buy_price": 200.0, "index_entry_px": 100.0, "qty": 1250.0, "total_cost": 250000.0, "armed_50w": False}
    ev = evaluate_etf_position(pos, w_hold, latest_etf_px=216.0)
    assert "HOLD 100% (Phase 1" in ev["action_status"]
    assert ev["arm_target_idx"] == 115.0
    assert ev["cat_sl_idx"] == 75.0

    # Phase 1: +15% hit -> ARM 50W EMA NOW
    w_arm = _synth_weekly([100.0, 110.0, 114.0], highs=[101.0, 112.0, 116.0], ema50s=[102.0, 103.0, 104.0])
    ev_arm = evaluate_etf_position(pos, w_arm)
    assert "ARM 50W EMA NOW" in ev_arm["action_status"]

    # Phase 1: -25% SL hit on closed Friday -> EXIT 100% MONDAY
    w_sl = _synth_weekly([100.0, 82.0, 74.0], ema50s=[102.0, 100.0, 98.0])
    ev_sl = evaluate_etf_position(pos, w_sl)
    assert "EXIT 100% MONDAY (-25% SL HIT)" in ev_sl["action_status"]

    # Phase 2: armed, riding above 50W EMA
    pos_armed = {**pos, "armed_50w": True, "armed_index_high": 130.0}
    w_ride = _synth_weekly([100.0, 120.0, 132.0, 128.0], ema50s=[102.0, 106.0, 112.0, 116.0])
    ev_ride = evaluate_etf_position(pos_armed, w_ride)
    assert "HOLD 100% (Ride 50W EMA)" in ev_ride["action_status"]

    # Phase 2: armed, closed < 50W EMA -> EXIT 100% MONDAY
    w_ex = _synth_weekly([100.0, 125.0, 114.0], ema50s=[102.0, 110.0, 116.0])
    ev_ex = evaluate_etf_position(pos_armed, w_ex)
    assert "EXIT 100% MONDAY (< 50W EMA)" in ev_ex["action_status"]


def test_full_portfolio_mtm_pool4_fifo_and_sector_cap(tmp_path: Path) -> None:
    pf_path = tmp_path / "etf_portfolio.json"
    # 1. Deposit Rs 10L into NIFTYBEES @ Rs 250
    record_etf_deposit_or_withdrawal(kind="DEPOSIT", amount_inr=1000000.0, tx_date="2025-01-06", niftybees_px=250.0, path=pf_path)
    pf = load_etf_portfolio(pf_path)
    ev0 = []
    m0 = compute_etf_portfolio_metrics(pf, niftybees_live_px=250.0, evaluated_open_positions=ev0, as_of_date=date(2025, 1, 10))
    assert m0["total_pool_inr"] == pytest.approx(1000000.0, abs=500.0)
    assert m0["next_lot_inr"] == pytest.approx(250000.0, abs=1000.0)

    # 2. Buy AUTOBEES Rs 2,50,000 funded from NIFTYBEES FIFO
    pos = record_etf_buy(
        index_name="NIFTY AUTO", etf_ticker="AUTOBEES", buy_price=250.0, qty=1000.0,
        index_entry_px=22000.0, ema_period=100, buy_date="2025-01-13",
        fund_from_niftybees=True, niftybees_px=250.0, path=pf_path,
    )
    assert mark_etf_armed_50w(pos["id"], armed_date="2025-06-01", armed_index_high=26000.0, path=pf_path)

    # 3. Check live MTM Pool/4 increases when AUTOBEES rises to Rs 350 (+1L gain!)
    pf1 = load_etf_portfolio(pf_path)
    w_auto = _synth_weekly([22000.0, 26000.0, 30800.0], ema50s=[21000.0, 23000.0, 25000.0])
    ev1 = [evaluate_etf_position(pf1["positions"][0], w_auto, latest_etf_px=350.0)]
    m1 = compute_etf_portfolio_metrics(pf1, niftybees_live_px=250.0, evaluated_open_positions=ev1, as_of_date=date(2025, 12, 1))
    assert m1["total_pool_inr"] == pytest.approx(1100000.0, abs=1000.0)
    assert m1["next_lot_inr"] == pytest.approx(275000.0, abs=1000.0)

    # 4. Sector-group cap blocks NIFTY EV (same AUTO_EV group as AUTOBEES!) and allows NIFTY IT
    scan_rows = [
        {"index_name": "NIFTY EV", "sector_group": "AUTO_EV", "suggested_etf": "EVINDIA", "signal_state": "BUY NOW", "ema_hit": 200, "rsi_14": 40.0},
        {"index_name": "NIFTY IT", "sector_group": "IT_DIGITAL", "suggested_etf": "ITBEES", "signal_state": "BUY NOW", "ema_hit": 100, "rsi_14": 42.0},
    ]
    alloc = allocate_etf_slots(scan_rows, m1)
    by_idx = {r["index_name"]: r for r in alloc}
    assert "Group Full" in by_idx["NIFTY EV"]["slot_action"]
    assert by_idx["NIFTY IT"]["recommended_inr"] == m1["next_lot_inr"]

    # 5. Close AUTOBEES at Rs 350 -> rotates net proceeds back to NIFTYBEES + records FY tax
    assert close_etf_position(pos["id"], exit_price=350.0, exit_date="2025-12-15", index_exit_px=30800.0, rotate_to_niftybees=True, niftybees_px=250.0, path=pf_path)
    pf2 = load_etf_portfolio(pf_path)
    m2 = compute_etf_portfolio_metrics(pf2, niftybees_live_px=250.0, evaluated_open_positions=[], as_of_date=date(2025, 12, 20))
    assert m2["closed_count"] == 1
    assert m2["closed_win_pct"] == 100.0
    assert m2["tax_due_total_inr"] > 19000.0  # ~20% STCG on ~1L gain
    assert m2["total_charges_inr"] > 100.0
    record_etf_tax_payment(fy=fy_label("2025-12-15"), amount_inr=m2["tax_due_total_inr"], paid_date="2025-12-20", fund_from_niftybees=True, niftybees_px=250.0, path=pf_path)
    pf3 = load_etf_portfolio(pf_path)
    m3 = compute_etf_portfolio_metrics(pf3, niftybees_live_px=250.0, evaluated_open_positions=[], as_of_date=date(2025, 12, 20))
    assert m3["tax_debt_inr"] == 0.0
    assert m3["xirr_post_pct"] > 0.0


def test_etf_rotation_telegram_formatting_all_states() -> None:
    metrics = {
        "divisor": 4,
        "niftybees_mtm_inr": 600000.0,
        "open_etf_mtm_inr": 400000.0,
        "total_pool_inr": 1000000.0,
        "next_lot_inr": 250000.0,
        "full_slots_free": 2,
        "partial_slot_ok": False,
        "held_groups": {"AUTO_EV": "AUTOBEES", "CYCLICAL": "METALIETF"},
        "held_symbols": {"NIFTY AUTO", "NIFTY METAL"},
        "xirr_post_pct": 14.52,
        "xirr_pre_pct": 15.80,
        "tax_debt_inr": 18500.0,
        "tax_due_total_inr": 25000.0,
        "tax_paid_total_inr": 6500.0,
    }
    scan_res = {
        "scanned_at": "2026-12-25 15:15 IST",
        "ready_count": 28,
        "maturing_count": 4,
        "buy_count": 2,
        "rows": [
            {
                "index_name": "NIFTY IT",
                "sector_group": "IT_DIGITAL",
                "suggested_etf": "ITBEES",
                "signal_state": "BUY NOW",
                "ema_hit": 100,
                "dist_pct": 1.2,
                "close": 32000.0,
                "ema_50": 33500.0,
                "rsi_14": 41.2,
                "rs_label": "ROTATION DIP",
                "checks": "Stack ✅ | Touch ✅ | Slope ✅ | RSI ✅ | RS ✅ | 1st ✅",
            },
            {
                "index_name": "NIFTY EV",
                "sector_group": "AUTO_EV",
                "suggested_etf": "EVINDIA",
                "signal_state": "BUY NOW",
                "ema_hit": 200,
                "dist_pct": -0.5,
                "close": 3100.0,
                "ema_50": 3200.0,
                "rsi_14": 44.0,
                "rs_label": "IN_LINE",
                "checks": "Stack ✅ | Touch ✅ | Slope ✅ | RSI ✅ | RS ✅ | 1st ✅",
            },
        ],
    }

    pos_base = {"id": "a", "buy_date": "2025-01-03", "buy_price": 200.0, "qty": 1000.0, "total_cost": 200000.0}
    ev_arm = evaluate_etf_position(
        {**pos_base, "index_name": "NIFTY AUTO", "etf_ticker": "AUTOBEES", "index_entry_px": 100.0, "armed_50w": False},
        _synth_weekly([100.0, 110.0, 114.0], highs=[101.0, 112.0, 116.0], ema50s=[102.0, 103.0, 104.0]),
    )
    ev_sl = evaluate_etf_position(
        {**pos_base, "index_name": "NIFTY METAL", "etf_ticker": "METALIETF", "index_entry_px": 100.0, "armed_50w": False},
        _synth_weekly([100.0, 82.0, 74.0], ema50s=[102.0, 100.0, 98.0]),
    )
    ev_50w = evaluate_etf_position(
        {**pos_base, "index_name": "NIFTY PHARMA", "etf_ticker": "PHARMABEES", "index_entry_px": 100.0, "armed_50w": True, "armed_index_high": 130.0},
        _synth_weekly([100.0, 125.0, 114.0], ema50s=[102.0, 110.0, 116.0]),
    )
    # Mid-week dip below 50W EMA (live week not closed) -> WATCH FRIDAY CLOSE
    w_watch = _synth_weekly([100.0, 125.0, 114.0], ema50s=[102.0, 110.0, 116.0])
    w_watch.loc[w_watch.index[-1], "IsClosed"] = False
    ev_watch = evaluate_etf_position(
        {**pos_base, "index_name": "NIFTY BANK", "etf_ticker": "BANKBEES", "index_entry_px": 100.0, "armed_50w": True, "armed_index_high": 130.0},
        w_watch,
    )

    msgs = format_etf_rotation_telegram_messages(scan_res, [ev_arm, ev_sl, ev_50w, ev_watch], metrics)
    full = "\n".join(msgs)
    assert all(len(m) <= 3850 for m in msgs)
    assert "Index values (NOT ETF prices)" in full
    assert "FY Tax Reserve Alert" in full and "18,500" in full
    assert "BUY #1: ₹250,000 in ITBEES" in full
    assert "SKIP — Group Full (AUTO_EV: AUTOBEES)" in full
    assert "+15% Arm ≥ 36,800.00" in full
    assert "-25% Fri-Close SL &lt; 24,000.00" in full
    assert "ARM 50W EMA NOW (+15% HIT!)" in full
    assert "SELL 0%!" in full
    assert "EXIT 100% MONDAY (-25% SL HIT)" in full
    assert "EXIT 100% MONDAY (&lt; 50W EMA)" in full
    assert "WATCH FRIDAY CLOSE (Testing 50W EMA)" in full
    # Markdown delimiters converted to Telegram HTML tags (no raw **)
    assert "**" not in full
    assert "<b>SELL 0%!</b>" in full

    # Zero BUY NOW + Near Zone preview + missing credentials check
    scan_zero = {
        "scanned_at": "2026-12-25 15:15 IST",
        "ready_count": 28,
        "maturing_count": 4,
        "buy_count": 0,
        "rows": [{"index_name": "NIFTY ENERGY", "sector_group": "ENERGY_CPSE", "suggested_etf": "ENERGY", "signal_state": "NEAR ZONE", "ema_hit": 100, "dist_pct": 3.4}],
    }
    zero_msgs = format_etf_rotation_telegram_messages(scan_zero, [], metrics)
    assert "BUY NOW SIGNALS (0)" in zero_msgs[0]
    assert "NIFTY ENERGY (+3.4% vs 100W)" in zero_msgs[0]

    ok, err = send_etf_rotation_telegram_alerts(scan_zero, [], metrics, {})
    assert not ok and "Missing Telegram" in err
