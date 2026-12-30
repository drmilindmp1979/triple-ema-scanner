"""Dhan Personal Stock Portfolio, XIRR, FY Tax & Brokerage Engine.

Mirrors etf_rotation.py's built-in ledger for BOTH stock playbooks:
  - LARGE_NEXT50  -> data/stock_portfolio_large_next50.json (idle: NIFTYBEES, Pool ÷ 4)
  - MIDCAP_150    -> data/stock_portfolio_midcap_150.json   (idle: MID150BEES, Pool ÷ 5)

Key regulatory distinction (verified on zerodha.com / dhan.co):
  - Direct Equity Delivery STOCKS: STT = 0.1% on BOTH Buy & Sell sides
  - Equity ETFs (NIFTYBEES/MID150BEES): STT = 0.001% on SELL side only
  - Dhan Personal default: Rs 0 brokerage, Rs 14.75 DP charge on SELL (Rs 12.50 + 18% GST)

Trades are read directly from data/my_trades.json (filtered by playbook_key) so users
never double-enter any trade.
"""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from cloud_sync import is_github_sync_enabled, push_json_to_github
from config import DATA_DIR, STRATEGY_PROFILES


def _profile_by_key(playbook_key: str | None = None) -> dict[str, object]:
    pk = (playbook_key or "LARGE_NEXT50").upper().strip()
    return dict(STRATEGY_PROFILES.get(pk, STRATEGY_PROFILES["LARGE_NEXT50"]))
from etf_rotation import EtfTaxLedger, calc_xirr, fy_label

STOCK_PORTFOLIO_FILES: dict[str, Path] = {
    "LARGE_NEXT50": DATA_DIR / "stock_portfolio_large_next50.json",
    "MIDCAP_150": DATA_DIR / "stock_portfolio_midcap_150.json",
}

STOCK_BROKER_PRESETS: dict[str, tuple[float, float, float, bool] | None] = {
    "Dhan Personal": (0.0, 0.0, 14.75, False),
    "Zerodha Individual": (0.0, 0.0, 15.34, False),
    "Zerodha Female": (0.0, 0.0, 15.05, False),
    "Zerodha HUF": (20.0, 0.1, 15.34, True),
    "Custom": None,
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_stock_portfolio_path(playbook_key: str) -> Path:
    pk = str(playbook_key or "LARGE_NEXT50").upper()
    return STOCK_PORTFOLIO_FILES.get(pk, STOCK_PORTFOLIO_FILES["LARGE_NEXT50"])


def calc_stock_side_charges(
    trade_value: float,
    side: str,  # "BUY" or "SELL"
    *,
    brokerage_flat: float = 0.0,
    brokerage_pct: float = 0.0,
    brokerage_is_lower_of: bool = False,
    dp_charge_on_sell: float = 14.75,
) -> dict[str, float]:
    """Calculate exact Indian NSE equity-delivery STOCK charges (0.1% STT on BOTH Buy & Sell)."""
    v = max(0.0, float(trade_value))
    if v <= 0.0:
        return {"brokerage": 0.0, "stt": 0.0, "stamp": 0.0, "exch": 0.0, "sebi": 0.0, "gst": 0.0, "dp": 0.0, "total": 0.0}
    side_u = side.upper().strip()
    b_flat = max(0.0, float(brokerage_flat))
    b_pct_amt = v * (max(0.0, float(brokerage_pct)) / 100.0)
    if brokerage_is_lower_of and b_flat > 0.0 and b_pct_amt > 0.0:
        brok = min(b_flat, b_pct_amt)
    else:
        brok = b_flat + b_pct_amt
    # Direct equity delivery stocks in India: STT = 0.1% on BOTH BUY and SELL
    stt = 0.001 * v
    stamp = (0.00015 * v) if side_u == "BUY" else 0.0
    exch = 0.0000297 * v
    sebi = 0.000002 * v  # SEBI Rs10/Cr + IPFT Rs10/Cr
    gst = 0.18 * (brok + exch + sebi)
    dp = max(0.0, float(dp_charge_on_sell)) if side_u == "SELL" else 0.0
    total = brok + stt + stamp + exch + sebi + gst + dp
    return {
        "brokerage": round(brok, 2),
        "stt": round(stt, 2),
        "stamp": round(stamp, 2),
        "exch": round(exch, 2),
        "sebi": round(sebi, 2),
        "gst": round(gst, 2),
        "dp": round(dp, 2),
        "total": round(total, 2),
    }


def default_stock_portfolio(playbook_key: str) -> dict[str, Any]:
    prof = _profile_by_key(playbook_key)
    return {
        "playbook_key": str(prof["key"]),
        "settings": {
            "broker_preset": "Dhan Personal",
            "brokerage_flat_per_order": 0.0,
            "brokerage_pct": 0.0,
            "brokerage_is_lower_of": False,
            "dp_charge_on_sell": 14.75,
            "ltcg_exemption_inr": 125000.0,
            "pool_divisor": int(prof["pool_divisor"]),
            "idle_etf": str(prof["idle_vehicle"]),
        },
        "cashflows": [],      # External bank DEPOSIT / WITHDRAWAL only
        "tax_payments": [],   # Actual FY tax paid
        "updated_at": _utc_now_iso(),
    }


def load_stock_portfolio(playbook_key: str, path: Path | None = None) -> dict[str, Any]:
    p = path or get_stock_portfolio_path(playbook_key)
    base = default_stock_portfolio(playbook_key)
    if not p.exists():
        return base
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return base
    except Exception:
        return base
    base["settings"].update(raw.get("settings") or {})
    for k in ("cashflows", "tax_payments"):
        if isinstance(raw.get(k), list):
            base[k] = raw[k]
    base["updated_at"] = str(raw.get("updated_at") or _utc_now_iso())
    return base


def save_stock_portfolio(playbook_key: str, data: dict[str, Any], path: Path | None = None) -> None:
    p = path or get_stock_portfolio_path(playbook_key)
    p.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = _utc_now_iso()
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(p)
    if path is None and is_github_sync_enabled():
        push_json_to_github(f"data/{p.name}", data, commit_msg=f"Sync {playbook_key} stock portfolio")


def record_stock_cashflow(
    playbook_key: str,
    *,
    kind: str,
    amount_inr: float,
    tx_date: str,
    note: str = "",
    path: Path | None = None,
) -> dict[str, Any]:
    kind_u = kind.strip().upper()
    if kind_u not in ("DEPOSIT", "WITHDRAWAL"):
        raise ValueError("kind must be DEPOSIT or WITHDRAWAL")
    amt = float(amount_inr)
    if amt <= 0:
        raise ValueError("Amount must be positive.")
    data = load_stock_portfolio(playbook_key, path)
    data["cashflows"].append({
        "id": uuid.uuid4().hex[:8],
        "date": tx_date,
        "type": kind_u,
        "amount_inr": round(amt, 2),
        "note": note.strip(),
    })
    save_stock_portfolio(playbook_key, data, path)
    return data


def record_stock_tax_payment(
    playbook_key: str,
    *,
    fy: str,
    amount_inr: float,
    paid_date: str,
    note: str = "",
    path: Path | None = None,
) -> dict[str, Any]:
    amt = float(amount_inr)
    if amt <= 0:
        raise ValueError("Tax payment must be positive.")
    data = load_stock_portfolio(playbook_key, path)
    data["tax_payments"].append({
        "id": uuid.uuid4().hex[:8],
        "fy": fy.strip(),
        "date": paid_date,
        "amount_inr": round(amt, 2),
        "note": note.strip(),
    })
    save_stock_portfolio(playbook_key, data, path)
    return data


def update_stock_portfolio_settings(
    playbook_key: str,
    new_settings: dict[str, Any],
    path: Path | None = None,
) -> dict[str, Any]:
    data = load_stock_portfolio(playbook_key, path)
    data["settings"].update(new_settings)
    save_stock_portfolio(playbook_key, data, path)
    return data


def _charge_kwargs(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "brokerage_flat": float(settings.get("brokerage_flat_per_order", 0.0)),
        "brokerage_pct": float(settings.get("brokerage_pct", 0.0)),
        "brokerage_is_lower_of": bool(settings.get("brokerage_is_lower_of", False)),
        "dp_charge_on_sell": float(settings.get("dp_charge_on_sell", 14.75)),
    }


def _trade_qty(t: dict[str, Any]) -> float:
    q = float(t.get("qty") or 0.0)
    if q > 0:
        return q
    cap = float(t.get("capital_inr") or 0.0)
    bp = float(t.get("buy_price") or 0.0)
    return (cap / bp) if (cap > 0 and bp > 0) else 0.0


def compute_stock_portfolio_metrics(
    data: dict[str, Any],
    *,
    playbook_key: str,
    all_trades: list[dict[str, Any]],
    evaluated_open_trades: list[dict[str, Any]] | None = None,
    fallback_pool_inr: float = 0.0,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Compute live MTM Pool/N, exact Dhan stock charges (0.1% STT both sides), FY tax & XIRR."""
    today_dt = as_of_date or date.today()
    prof = _profile_by_key(playbook_key)
    settings = data.get("settings") or {}
    divisor = max(1, int(settings.get("pool_divisor", prof["pool_divisor"])))
    idle_etf = str(settings.get("idle_etf", prof["idle_vehicle"]))
    ltcg_ex = max(0.0, float(settings.get("ltcg_exemption_inr", 125000.0)))
    ck = _charge_kwargs(settings)

    pk = str(prof["key"])
    pb_trades = [t for t in all_trades if str(t.get("playbook_key") or "LARGE_NEXT50").upper() == pk and float(t.get("buy_price") or 0.0) > 0]
    open_trades = [t for t in pb_trades if t.get("status") != "CLOSED"]
    closed_trades = [t for t in pb_trades if t.get("status") == "CLOSED"]

    eval_by_id = {str(e.get("id")): e for e in (evaluated_open_trades or []) if e.get("id")}

    total_brok = 0.0
    total_stt = 0.0
    total_dp = 0.0
    total_charges = 0.0
    realized_net_pnl = 0.0
    closed_wins = 0
    closed_rows: list[dict[str, Any]] = []

    ledger = EtfTaxLedger(ltcg_exemption_inr=ltcg_ex)

    # Closed trades (handle optional Habit D 50% step-1 leg + final exit leg cleanly!)
    for t in closed_trades:
        bp = float(t.get("buy_price") or 0.0)
        ep = float(t.get("exit_price") or bp)
        qty = _trade_qty(t)
        buy_val = bp * qty
        bchg = calc_stock_side_charges(buy_val, "BUY", **ck)

        if t.get("half_booked") and float(t.get("half_booked_price") or 0.0) > 0:
            hq = qty * 0.5
            hp = float(t["half_booked_price"])
            sv1 = hp * hq
            sv2 = ep * (qty - hq)
            schg1 = calc_stock_side_charges(sv1, "SELL", **ck)
            schg2 = calc_stock_side_charges(sv2, "SELL", **ck)
            g1 = sv1 - (buy_val * 0.5) - (bchg["total"] * 0.5) - schg1["total"]
            g2 = sv2 - (buy_val * 0.5) - (bchg["total"] * 0.5) - schg2["total"]
            net_pnl = g1 + g2
            sell_chg_tot = schg1["total"] + schg2["total"]
            brok_tot = bchg["brokerage"] + schg1["brokerage"] + schg2["brokerage"]
            stt_tot = bchg["stt"] + schg1["stt"] + schg2["stt"]
            dp_tot = schg1["dp"] + schg2["dp"]
            if t.get("half_booked_date") and t.get("buy_date"):
                ledger.record_gain(t["half_booked_date"], t["buy_date"], g1)
            if t.get("exit_date") and t.get("buy_date"):
                ledger.record_gain(t["exit_date"], t["buy_date"], g2)
        else:
            sv = ep * qty
            schg = calc_stock_side_charges(sv, "SELL", **ck)
            net_pnl = sv - buy_val - bchg["total"] - schg["total"]
            sell_chg_tot = schg["total"]
            brok_tot = bchg["brokerage"] + schg["brokerage"]
            stt_tot = bchg["stt"] + schg["stt"]
            dp_tot = schg["dp"]
            if t.get("exit_date") and t.get("buy_date"):
                ledger.record_gain(t["exit_date"], t["buy_date"], net_pnl)

        tot_c = bchg["total"] + sell_chg_tot
        total_brok += brok_tot
        total_stt += stt_tot
        total_dp += dp_tot
        total_charges += tot_c
        realized_net_pnl += net_pnl
        if net_pnl > 0:
            closed_wins += 1
        closed_rows.append({
            "Symbol": t.get("symbol"),
            "Buy Date": t.get("buy_date"),
            "Buy ₹": round(bp, 2),
            "Qty": round(qty, 2),
            "Exit Date": t.get("exit_date"),
            "Exit ₹": round(ep, 2),
            "Charges ₹": round(tot_c, 2),
            "STT ₹": round(stt_tot, 2),
            "Net P&L ₹": round(net_pnl, 2),
        })

    # Open trades (include buy-side charges + partial 50% booked leg if half_booked!)
    open_cost_rem = 0.0
    open_mtm_val = 0.0
    open_unreal_pnl = 0.0
    est_unr_tax = 0.0

    for t in open_trades:
        bp = float(t.get("buy_price") or 0.0)
        qty = _trade_qty(t)
        buy_val = bp * qty
        bchg = calc_stock_side_charges(buy_val, "BUY", **ck)
        total_brok += bchg["brokerage"]
        total_stt += bchg["stt"]
        total_charges += bchg["total"]

        ev = eval_by_id.get(str(t.get("id")))
        cur_px = float((ev or {}).get("current_px") or bp)
        days_held = int((ev or {}).get("days_held") or max(0, (today_dt - pd.Timestamp(t["buy_date"]).date()).days)) if t.get("buy_date") else 0

        if t.get("half_booked") and float(t.get("half_booked_price") or 0.0) > 0:
            hq = qty * 0.5
            hp = float(t["half_booked_price"])
            sv1 = hp * hq
            schg1 = calc_stock_side_charges(sv1, "SELL", **ck)
            total_brok += schg1["brokerage"]
            total_stt += schg1["stt"]
            total_dp += schg1["dp"]
            total_charges += schg1["total"]
            g1 = sv1 - (buy_val * 0.5) - (bchg["total"] * 0.5) - schg1["total"]
            realized_net_pnl += g1
            if t.get("half_booked_date") and t.get("buy_date"):
                ledger.record_gain(t["half_booked_date"], t["buy_date"], g1)
            rem_q = qty - hq
        else:
            rem_q = qty

        rem_cost = bp * rem_q + (bchg["total"] * (rem_q / qty) if qty > 0 else 0.0)
        rem_mtm = cur_px * rem_q
        unr = rem_mtm - rem_cost
        open_cost_rem += rem_cost
        open_mtm_val += rem_mtm
        open_unreal_pnl += unr
        if unr > 0:
            est_unr_tax += unr * (0.125 if days_held > 365 else 0.20)

    # Tax payments
    for tp in data.get("tax_payments", []):
        ledger.record_payment(str(tp.get("fy") or fy_label(tp.get("date", today_dt))), float(tp.get("amount_inr") or 0.0))
    fy_rows, tax_due_total, tax_paid_total, tax_debt = ledger.compute_ledger()

    # External bank cashflows
    total_dep = 0.0
    total_wd = 0.0
    cfs_pre: list[tuple[pd.Timestamp, float]] = []
    for cf in data.get("cashflows", []):
        amt = float(cf.get("amount_inr") or 0.0)
        dt_ts = pd.Timestamp(cf["date"])
        if str(cf.get("type")).upper() == "DEPOSIT":
            total_dep += amt
            cfs_pre.append((dt_ts, -amt))
        else:
            total_wd += amt
            cfs_pre.append((dt_ts, amt))

    net_invested = total_dep - total_wd
    has_cashflows = len(data.get("cashflows", [])) > 0
    base_invested = net_invested if has_cashflows else float(fallback_pool_inr)

    # Idle cash parked in NIFTYBEES / MID150BEES
    idle_cash_inr = max(0.0, base_invested + realized_net_pnl - tax_paid_total - open_cost_rem)
    total_pool = idle_cash_inr + open_mtm_val
    next_lot_inr = float(round(total_pool / divisor, -3)) if total_pool >= 5000 else float(round(total_pool / divisor, 0))
    avail_after_tax = max(0.0, idle_cash_inr - tax_debt)
    full_slots_free = int(avail_after_tax // max(next_lot_inr, 1.0)) if next_lot_inr > 0 else 0

    abs_pnl_pre = (total_pool + tax_paid_total + total_wd) - (total_dep if has_cashflows else base_invested)
    abs_ret_pct = (abs_pnl_pre / base_invested * 100.0) if base_invested > 0 else 0.0

    # XIRR (exact when external bank cashflows are logged)
    xirr_pre = calc_xirr(cfs_pre + [(pd.Timestamp(today_dt), total_pool)]) if has_cashflows else 0.0
    post_terminal = max(0.0, total_pool - tax_debt - est_unr_tax)
    xirr_post = calc_xirr(cfs_pre + [(pd.Timestamp(today_dt), post_terminal)]) if has_cashflows else 0.0

    # Sample charge on 1 idle ETF buy (self-contained: 0% STT on buy, 0.015% stamp, NSE tx, SEBI+IPFT, 18% GST)
    _iv = max(next_lot_inr, 10000.0)
    _ib_flat = max(0.0, float(ck["brokerage_flat"]))
    _ib_pct = _iv * (max(0.0, float(ck["brokerage_pct"])) / 100.0)
    _ib = min(_ib_flat, _ib_pct) if (ck["brokerage_is_lower_of"] and _ib_flat > 0.0 and _ib_pct > 0.0) else (_ib_flat + _ib_pct)
    _i_stamp = 0.00015 * _iv
    _i_exch = 0.0000297 * _iv
    _i_sebi = 0.000002 * _iv
    _i_gst = 0.18 * (_ib + _i_exch + _i_sebi)
    idle_sample_buy = round(_ib + _i_stamp + _i_exch + _i_sebi + _i_gst, 2)

    return {
        "playbook_key": pk,
        "divisor": divisor,
        "idle_etf": idle_etf,
        "has_cashflows": has_cashflows,
        "net_invested_inr": round(base_invested, 0),
        "idle_cash_inr": round(idle_cash_inr, 0),
        "open_cost_inr": round(open_cost_rem, 0),
        "open_mtm_inr": round(open_mtm_val, 0),
        "open_unreal_pnl_inr": round(open_unreal_pnl, 0),
        "realized_net_pnl_inr": round(realized_net_pnl, 0),
        "total_pool_inr": round(total_pool, 0),
        "next_lot_inr": next_lot_inr,
        "full_slots_free": full_slots_free,
        "abs_pnl_pre_inr": round(abs_pnl_pre, 0),
        "abs_ret_pct": round(abs_ret_pct, 2),
        "xirr_pre_pct": xirr_pre,
        "xirr_post_pct": xirr_post,
        "total_brokerage_inr": round(total_brok, 2),
        "total_stt_inr": round(total_stt, 2),
        "total_dp_inr": round(total_dp, 2),
        "total_charges_inr": round(total_charges, 2),
        "idle_etf_sample_buy_chg": round(idle_sample_buy, 2),
        "fy_tax_rows": fy_rows,
        "tax_due_total_inr": tax_due_total,
        "tax_paid_total_inr": tax_paid_total,
        "tax_debt_inr": tax_debt,
        "est_unr_tax_inr": round(est_unr_tax, 0),
        "closed_count": len(closed_trades),
        "closed_win_pct": round((closed_wins / len(closed_trades) * 100.0), 1) if closed_trades else 0.0,
        "open_count": len(open_trades),
        "closed_rows": closed_rows,
        "holdings_rows": _build_stock_holdings_rows(
            open_trades=open_trades,
            eval_by_id=eval_by_id,
            ck=ck,
            idle_etf=idle_etf,
            idle_cash_inr=idle_cash_inr,
            closed_count=len(closed_trades),
            realized_net_pnl=realized_net_pnl,
            total_pool=total_pool,
            base_invested=base_invested,
            abs_pnl_pre=abs_pnl_pre,
            abs_ret_pct=abs_ret_pct,
            xirr_post=xirr_post,
            has_cashflows=has_cashflows,
        ),
    }


def _build_stock_holdings_rows(
    *,
    open_trades: list[dict[str, Any]],
    eval_by_id: dict[str, dict[str, Any]],
    ck: dict[str, Any],
    idle_etf: str,
    idle_cash_inr: float,
    closed_count: int,
    realized_net_pnl: float,
    total_pool: float,
    base_invested: float,
    abs_pnl_pre: float,
    abs_ret_pct: float,
    xirr_post: float,
    has_cashflows: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "Holding": f"{idle_etf} (Idle Cash)",
            "Type": "ETF",
            "Qty": "—",
            "Avg Buy ₹": "—",
            "Live ₹": "—",
            "Cost ₹": round(idle_cash_inr, 0),
            "Live MTM ₹": round(idle_cash_inr, 0),
            "Gain / Loss ₹": 0.0,
            "Return %": "0.00%",
            "Tax Tier": "ETF (0.001% STT sell)",
        }
    ]
    for t in open_trades:
        bp = float(t.get("buy_price") or 0.0)
        qty = _trade_qty(t)
        rem_q = qty * 0.5 if (t.get("half_booked") and float(t.get("half_booked_price") or 0.0) > 0) else qty
        bchg_tot = calc_stock_side_charges(bp * qty, "BUY", **ck)["total"]
        rem_cost = bp * rem_q + (bchg_tot * (rem_q / qty) if qty > 0 else 0.0)
        ev = eval_by_id.get(str(t.get("id"))) or {}
        cur_px = float(ev.get("current_px") or bp)
        rem_mtm = cur_px * rem_q
        unr = rem_mtm - rem_cost
        ret_p = (unr / rem_cost * 100.0) if rem_cost > 0 else 0.0
        rows.append({
            "Holding": str(t.get("symbol") or ""),
            "Type": "STOCK (Open)",
            "Qty": f"{rem_q:,.2f}",
            "Avg Buy ₹": f"₹{bp:,.2f}",
            "Live ₹": f"₹{cur_px:,.2f}",
            "Cost ₹": round(rem_cost, 0),
            "Live MTM ₹": round(rem_mtm, 0),
            "Gain / Loss ₹": round(unr, 0),
            "Return %": f"{ret_p:+.2f}%",
            "Tax Tier": str(ev.get("tax_tier") or "STCG (20%)"),
        })
    if closed_count > 0 or abs(realized_net_pnl) > 0.5:
        rows.append({
            "Holding": f"Realized ({closed_count} closed)",
            "Type": "CLOSED",
            "Qty": "—",
            "Avg Buy ₹": "—",
            "Live ₹": "—",
            "Cost ₹": 0.0,
            "Live MTM ₹": 0.0,
            "Gain / Loss ₹": round(realized_net_pnl, 0),
            "Return %": "—",
            "Tax Tier": "Settled in FY Ledger",
        })
    xirr_str = f" (XIRR {xirr_post:.2f}%)" if has_cashflows else ""
    rows.append({
        "Holding": "TOTAL PORTFOLIO",
        "Type": "SUMMARY",
        "Qty": "—",
        "Avg Buy ₹": "—",
        "Live ₹": "—",
        "Cost ₹": round(base_invested, 0),
        "Live MTM ₹": round(total_pool, 0),
        "Gain / Loss ₹": round(abs_pnl_pre, 0),
        "Return %": f"{abs_ret_pct:+.2f}%{xirr_str}",
        "Tax Tier": "Pre-Liq. MTM",
    })
    return rows
