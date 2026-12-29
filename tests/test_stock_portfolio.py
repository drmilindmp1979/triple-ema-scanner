"""Unit tests for stock_portfolio.py (Dhan Personal: 0.1% STT both sides, Rs 0 brok, Rs 14.75 DP)."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from etf_rotation import calc_etf_side_charges  # noqa: E402
from stock_portfolio import (  # noqa: E402
    calc_stock_side_charges,
    compute_stock_portfolio_metrics,
    load_stock_portfolio,
    record_stock_cashflow,
    record_stock_tax_payment,
)


def test_dhan_stock_stt_vs_etf_stt() -> None:
    val = 250000.0
    # Dhan Personal direct STOCK delivery: Rs 0 brok, 0.1% STT on BOTH Buy & Sell, Rs 14.75 DP on sell
    sb = calc_stock_side_charges(val, "BUY", brokerage_flat=0.0, brokerage_pct=0.0, dp_charge_on_sell=14.75)
    ss = calc_stock_side_charges(val, "SELL", brokerage_flat=0.0, brokerage_pct=0.0, dp_charge_on_sell=14.75)
    assert sb["brokerage"] == 0.0
    assert sb["stt"] == pytest.approx(250.0)     # 0.1% of 2.5L
    assert sb["stamp"] == pytest.approx(37.50)   # 0.015% of 2.5L
    assert sb["dp"] == 0.0
    assert ss["brokerage"] == 0.0
    assert ss["stt"] == pytest.approx(250.0)     # 0.1% of 2.5L
    assert ss["stamp"] == 0.0
    assert ss["dp"] == pytest.approx(14.75)      # Dhan: 12.50 + 18% GST

    # Equity ETF (NIFTYBEES/MID150BEES): 0.001% STT on SELL ONLY (100x lower on sell, 0 on buy!)
    eb = calc_etf_side_charges(val, "BUY", brokerage_flat=0.0, brokerage_pct=0.0, dp_charge_on_sell=14.75, is_equity_etf=True)
    es = calc_etf_side_charges(val, "SELL", brokerage_flat=0.0, brokerage_pct=0.0, dp_charge_on_sell=14.75, is_equity_etf=True)
    assert eb["stt"] == 0.0
    assert es["stt"] == pytest.approx(2.50)      # 0.001% of 2.5L
    assert ss["stt"] == pytest.approx(es["stt"] * 100.0)


def test_stock_portfolio_sleeves_xirr_and_fy_tax(tmp_path: Path) -> None:
    p_l = tmp_path / "stk_large.json"
    record_stock_cashflow("LARGE_NEXT50", kind="DEPOSIT", amount_inr=1000000.0, tx_date="2025-01-06", path=p_l)
    pf = load_stock_portfolio("LARGE_NEXT50", path=p_l)

    trades = [
        # Closed Habit-D trade (50% booked +12%, 50% closed +25%)
        {
            "id": "c1",
            "symbol": "TCS",
            "playbook_key": "LARGE_NEXT50",
            "buy_date": "2025-01-10",
            "buy_price": 4000.0,
            "qty": 60.0,
            "capital_inr": 240000.0,
            "half_booked": True,
            "half_booked_price": 4480.0,
            "half_booked_date": "2025-04-15",
            "exit_price": 5000.0,
            "exit_date": "2025-11-10",
            "status": "CLOSED",
        },
        # Open trade in LARGE_NEXT50 (like MUTHOOTFIN)
        {
            "id": "o1",
            "symbol": "MUTHOOTFIN",
            "playbook_key": "LARGE_NEXT50",
            "buy_date": "2025-12-01",
            "buy_price": 2480.0,
            "qty": 100.0,
            "capital_inr": 248000.0,
            "half_booked": False,
            "status": "OPEN",
        },
        # Different sleeve (MIDCAP_150) — must NOT leak into LARGE_NEXT50!
        {
            "id": "m1",
            "symbol": "PERSISTENT",
            "playbook_key": "MIDCAP_150",
            "buy_date": "2025-02-01",
            "buy_price": 5000.0,
            "qty": 40.0,
            "capital_inr": 200000.0,
            "half_booked": False,
            "status": "OPEN",
        },
    ]
    eval_open = [{"id": "o1", "current_px": 2700.0, "days_held": 30}]
    m = compute_stock_portfolio_metrics(
        pf,
        playbook_key="LARGE_NEXT50",
        all_trades=trades,
        evaluated_open_trades=eval_open,
        as_of_date=date(2025, 12, 31),
    )
    assert m["closed_count"] == 1
    assert m["open_count"] == 1  # PERSISTENT excluded!
    assert m["closed_win_pct"] == 100.0
    assert m["total_brokerage_inr"] == 0.0
    assert m["total_stt_inr"] > 700.0  # 0.1% on both sides of TCS + buy side of MUTHOOTFIN
    assert m["total_dp_inr"] == pytest.approx(29.50)  # 2 sell legs × ₹14.75
    assert m["tax_due_total_inr"] > 8000.0  # ~20% STCG on TCS net gain (~43k)
    assert m["xirr_post_pct"] > 0.0
    assert m["total_pool_inr"] > 1050000.0
    assert m["divisor"] == 4
    assert m["idle_etf"] == "NIFTYBEES"

    # Paying FY tax clears tax_debt
    record_stock_tax_payment("LARGE_NEXT50", fy="FY2025-26", amount_inr=m["tax_due_total_inr"], paid_date="2025-12-31", path=p_l)
    pf2 = load_stock_portfolio("LARGE_NEXT50", path=p_l)
    m2 = compute_stock_portfolio_metrics(pf2, playbook_key="LARGE_NEXT50", all_trades=trades, evaluated_open_trades=eval_open, as_of_date=date(2025, 12, 31))
    assert m2["tax_debt_inr"] == 0.0
