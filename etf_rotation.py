"""ETF Rotation Playbook (All-32 · MTM Pool / 4 · Ride 50W EMA):
Scanner, strict step-by-step position guidance, built-in portfolio ledger with
FIFO NIFTYBEES idle cash, exact Indian ETF brokerage/statutory charges, FY STCG/LTCG
tax ledger (tax_debt aware), and NPV-verified XIRR.
"""

from __future__ import annotations

import html
import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yfinance as yf

from cloud_sync import is_github_sync_enabled, push_json_to_github
from config import (
    DATA_DIR,
    ETF_DISPLAY_TO_NSE,
    ETF_DISPLAY_TO_PROXY,
    ETF_PORTFOLIO_FILE,
    ETF_ROTATION_RULES,
    ETF_ROTATION_WATCHLIST,
    ETF_SECTOR_GROUP_MAP,
    INDEX_CACHE_DIR,
)

INDEX_BACKFILL_DIR = DATA_DIR / "index_backfill"
INDEX_BACKFILL_DIR.mkdir(parents=True, exist_ok=True)
from data_manager import (
    _normalize_ohlc_df,
    _nse_session,
    _safe_slug,
    build_weekly_bars,
    fetch_index_ohlc,
)
from config import INDEX_CACHE_DIR
from episode_engine import find_touch_episodes, is_bar_touching_ema
from indicators import classify_ema_stack, enrich_weekly_indicators
from verdict_engine import compute_relative_strength

# ---------------------------------------------------------------------------
# Constants (mirroring audited All-32 · Pool/4 · Ride 50W backtest)
# ---------------------------------------------------------------------------
ZONE_PCT: float = float(ETF_ROTATION_RULES["zone_pct"])
ELIGIBLE_EMAS: tuple[int, ...] = tuple(int(x) for x in ETF_ROTATION_RULES["eligible_emas"])  # type: ignore[arg-type]
MIN_SWING_PCT: float = float(ETF_ROTATION_RULES["min_swing_pct"])
RSI_MAX: float = float(ETF_ROTATION_RULES["rsi_max"])
ARM_50W_PCT: float = float(ETF_ROTATION_RULES["arm_50w_pct"])
EXIT_EMA_PERIOD: int = int(ETF_ROTATION_RULES["exit_ema_period"])
CAT_SL_PCT: float = float(ETF_ROTATION_RULES["catastrophe_sl_pct"])
POOL_DIVISOR: int = int(ETF_ROTATION_RULES["pool_divisor"])
MIN_PARTIAL_RATIO: float = float(ETF_ROTATION_RULES["min_partial_slot_ratio"])
MAX_PER_GROUP: int = int(ETF_ROTATION_RULES["max_per_sector_group"])
IDLE_ETF: str = str(ETF_ROTATION_RULES["idle_vehicle"])


class EtfPortfolioCorruptedError(RuntimeError):
    """Raised when data/etf_portfolio.json exists but cannot be parsed cleanly."""


# ---------------------------------------------------------------------------
# Helpers: Dates, FY, XIRR, Indian ETF Charges
# ---------------------------------------------------------------------------
def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fy_label(dt: date | pd.Timestamp | str) -> str:
    ts = pd.Timestamp(dt)
    yr = ts.year
    return f"FY{yr}-{str(yr + 1)[-2:]}" if ts.month >= 4 else f"FY{yr - 1}-{str(yr)[-2:]}"


def calc_etf_side_charges(
    trade_value: float,
    side: str,  # "BUY" or "SELL"
    *,
    brokerage_flat: float = 20.0,
    brokerage_pct: float = 0.1,
    brokerage_is_lower_of: bool = True,
    dp_charge_on_sell: float = 15.34,
    is_equity_etf: bool = True,
) -> dict[str, float]:
    """Calculate exact Indian NSE equity-ETF delivery charges for one leg."""
    v = max(0.0, float(trade_value))
    if v <= 0.0:
        return {"brokerage": 0.0, "stt": 0.0, "stamp": 0.0, "exch": 0.0, "sebi": 0.0, "gst": 0.0, "dp": 0.0, "total": 0.0}
    side_u = side.upper().strip()
    b_flat = max(0.0, float(brokerage_flat))
    b_pct_amt = v * (max(0.0, float(brokerage_pct)) / 100.0)
    if brokerage_is_lower_of and b_flat > 0.0 and b_pct_amt > 0.0:
        # Zerodha HUF / non-individual rule: 0.1% or Rs 20 per executed order, whichever is LOWER
        brok = min(b_flat, b_pct_amt)
    else:
        brok = b_flat + b_pct_amt
    # Equity ETFs in India: STT = 0.001% on SELL delivery only (stocks are 0.1% both sides)
    stt = (0.00001 * v) if (is_equity_etf and side_u == "SELL") else 0.0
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


def calc_xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    """Compute annualized XIRR (%) via bisection; returns 0.0 if undefined."""
    clean = [(pd.Timestamp(d), float(a)) for d, a in cashflows if abs(float(a)) > 1e-6]
    if len(clean) < 2:
        return 0.0
    amts = np.array([a for _, a in clean], dtype=float)
    if not (np.any(amts < 0) and np.any(amts > 0)):
        return 0.0
    t0 = min(d for d, _ in clean)
    yrs = np.array([(d - t0).days / 365.25 for d, _ in clean], dtype=float)
    if float(np.max(yrs)) <= 1e-6:
        return 0.0
    lo, hi = -0.95, 5.0

    def _npv(r: float) -> float:
        return float(np.sum(amts / np.power(1.0 + r, yrs)))

    f_lo, f_hi = _npv(lo), _npv(hi)
    if f_lo * f_hi > 0:
        return 0.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if _npv(mid) > 0:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi) * 100.0, 2)


# ---------------------------------------------------------------------------
# FY Indian Capital Gains Tax Engine (STCG 20% / LTCG 12.5% + Rs1.25L ex.)
# ---------------------------------------------------------------------------
@dataclass
class EtfTaxLedger:
    ltcg_exemption_inr: float = 125000.0
    fy_stcg: dict[str, float] = field(default_factory=dict)
    fy_ltcg: dict[str, float] = field(default_factory=dict)
    fy_tax_paid: dict[str, float] = field(default_factory=dict)

    def record_gain(self, sell_dt: date | str, buy_dt: date | str, net_gain_inr: float) -> None:
        sd = pd.Timestamp(sell_dt).date()
        bd = pd.Timestamp(buy_dt).date()
        fy = fy_label(sd)
        if (sd - bd).days > 365:
            self.fy_ltcg[fy] = self.fy_ltcg.get(fy, 0.0) + float(net_gain_inr)
        else:
            self.fy_stcg[fy] = self.fy_stcg.get(fy, 0.0) + float(net_gain_inr)

    def record_payment(self, fy: str, amount_inr: float) -> None:
        self.fy_tax_paid[fy] = self.fy_tax_paid.get(fy, 0.0) + float(amount_inr)

    def compute_ledger(self) -> tuple[list[dict[str, Any]], float, float, float]:
        """Return (fy_rows, total_tax_due, total_tax_paid, outstanding_tax_debt)."""
        all_fys = sorted(set(self.fy_stcg) | set(self.fy_ltcg) | set(self.fy_tax_paid))
        cf_stcl = 0.0
        cf_ltcl = 0.0
        rows: list[dict[str, Any]] = []
        total_due = 0.0
        total_paid = 0.0
        for fy in all_fys:
            raw_st = self.fy_stcg.get(fy, 0.0)
            raw_lt = self.fy_ltcg.get(fy, 0.0)
            st, lt = raw_st, raw_lt
            if st > 0 and cf_stcl > 0:
                u = min(st, cf_stcl); st -= u; cf_stcl -= u
            if lt > 0 and cf_ltcl > 0:
                u = min(lt, cf_ltcl); lt -= u; cf_ltcl -= u
            if lt > 0 and cf_stcl > 0:
                u = min(lt, cf_stcl); lt -= u; cf_stcl -= u
            if st < 0 and lt > 0:
                off = min(lt, -st); lt -= off; st += off
            if st < 0:
                cf_stcl += -st; st = 0.0
            if lt < 0:
                cf_ltcl += -lt; lt = 0.0
            taxable_st = max(0.0, st)
            taxable_lt = max(0.0, lt - max(0.0, self.ltcg_exemption_inr))
            tax_due = 0.20 * taxable_st + 0.125 * taxable_lt
            paid = self.fy_tax_paid.get(fy, 0.0)
            total_due += tax_due
            total_paid += paid
            rows.append({
                "FY": fy,
                "Raw STCG (₹)": round(raw_st, 0),
                "Raw LTCG (₹)": round(raw_lt, 0),
                "Taxable STCG (₹)": round(taxable_st, 0),
                "Taxable LTCG (₹)": round(taxable_lt, 0),
                "Est. Tax Due (₹)": round(tax_due, 0),
                "Tax Paid (₹)": round(paid, 0),
                "Balance Due (₹)": round(max(0.0, tax_due - paid), 0),
                "CF Loss End (₹)": round(cf_stcl + cf_ltcl, 0),
            })
        return rows, round(total_due, 0), round(total_paid, 0), round(max(0.0, total_due - total_paid), 0)


# ---------------------------------------------------------------------------
# Portfolio Storage (JSON + atomic write + GitHub sync)
# ---------------------------------------------------------------------------
def default_etf_portfolio() -> dict[str, Any]:
    return {
        "settings": {
            "pool_divisor": POOL_DIVISOR,
            "idle_etf": IDLE_ETF,
            "brokerage_flat_per_order": 20.0,
            "brokerage_pct": 0.1,
            "brokerage_is_lower_of": True,
            "broker_preset": "Zerodha HUF",
            "dp_charge_on_sell": 15.34,
            "ltcg_exemption_inr": 125000.0,
            "is_equity_etf": True,
            "max_inav_spread_pct": 0.25,
            "max_per_sector_group": MAX_PER_GROUP,
        },
        "cashflows": [],       # DEPOSIT / WITHDRAWAL
        "niftybees_lots": [],  # FIFO lots: {id, buy_date, buy_price, qty, buy_value, charges_buy, source}
        "niftybees_sales": [], # Realized NIFTYBEES sales for FY tax & charges ledger
        "positions": [],       # Sector ETF trades
        "tax_payments": [],    # Actual FY tax paid
        "updated_at": _utc_now_iso(),
    }


def load_etf_portfolio(path: Path = ETF_PORTFOLIO_FILE) -> dict[str, Any]:
    if not path.exists():
        return default_etf_portfolio()
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:
        raise EtfPortfolioCorruptedError(f"{path.name} could not be read: {exc}") from exc
    if not text.strip():
        raise EtfPortfolioCorruptedError(f"{path.name} is empty/truncated.")
    try:
        data = json.loads(text)
    except Exception as exc:
        raise EtfPortfolioCorruptedError(f"{path.name} has invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise EtfPortfolioCorruptedError(f"{path.name} must contain a JSON object.")
    base = default_etf_portfolio()
    base["settings"].update(data.get("settings") or {})
    for k in ("cashflows", "niftybees_lots", "niftybees_sales", "positions", "tax_payments"):
        if isinstance(data.get(k), list):
            base[k] = data[k]
    base["updated_at"] = str(data.get("updated_at") or _utc_now_iso())
    return base


def save_etf_portfolio(data: dict[str, Any], path: Path = ETF_PORTFOLIO_FILE) -> None:
    if path.exists():
        load_etf_portfolio(path)  # Refuse destructive overwrite on corrupted file
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = _utc_now_iso()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)
    if path.resolve() == ETF_PORTFOLIO_FILE.resolve() and is_github_sync_enabled():
        push_json_to_github("data/etf_portfolio.json", data, commit_msg="Sync ETF Rotation portfolio")


def _settings_charge_kwargs(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "brokerage_flat": float(settings.get("brokerage_flat_per_order", 20.0)),
        "brokerage_pct": float(settings.get("brokerage_pct", 0.1)),
        "brokerage_is_lower_of": bool(settings.get("brokerage_is_lower_of", True)),
        "dp_charge_on_sell": float(settings.get("dp_charge_on_sell", 15.34)),
        "is_equity_etf": bool(settings.get("is_equity_etf", True)),
    }


def _add_niftybees_lot(data: dict[str, Any], amt_inr: float, px: float, dt_iso: str, source: str) -> float:
    if amt_inr <= 0 or px <= 0:
        return 0.0
    ck = _settings_charge_kwargs(data["settings"])
    # Gross amt = buy_value + charges; solve buy_value slightly below amt_inr
    est_chg = calc_etf_side_charges(amt_inr, "BUY", **ck)["total"]
    net_val = max(0.0, amt_inr - est_chg)
    chg = calc_etf_side_charges(net_val, "BUY", **ck)
    qty = net_val / px
    data["niftybees_lots"].append({
        "id": uuid.uuid4().hex[:8],
        "buy_date": dt_iso,
        "buy_price": round(float(px), 4),
        "qty": round(float(qty), 6),
        "buy_value": round(float(net_val), 2),
        "charges_buy": round(float(chg["total"]), 2),
        "brokerage_buy": round(float(chg["brokerage"]), 2),
        "source": source,
    })
    return chg["total"]


def _sell_niftybees_fifo(data: dict[str, Any], need_net_inr: float, px: float, dt_iso: str, reason: str) -> dict[str, float]:
    """Sell FIFO NIFTYBEES lots to raise `need_net_inr` (net of sell charges). Returns drawn & charges."""
    if need_net_inr <= 0 or px <= 0:
        return {"drawn": 0.0, "qty_sold": 0.0, "charges": 0.0, "realized_pnl": 0.0}
    ck = _settings_charge_kwargs(data["settings"])
    # First compute available gross across all FIFO lots
    lots = sorted(data.get("niftybees_lots", []), key=lambda x: str(x.get("buy_date", "")))
    remaining_lots: list[dict[str, Any]] = []
    target_gross = need_net_inr + calc_etf_side_charges(need_net_inr, "SELL", **ck)["total"]
    rem_gross = target_gross
    tot_qty = 0.0
    tot_cost = 0.0
    tot_gross = 0.0
    tot_buy_chg = 0.0
    sell_records: list[dict[str, Any]] = []

    for lot in lots:
        q = float(lot.get("qty") or 0.0)
        if q <= 1e-8:
            continue
        lot_gross = q * px
        if rem_gross <= 1e-4:
            remaining_lots.append(lot)
            continue
        unit_cost = float(lot.get("buy_value") or 0.0) / q
        unit_bchg = float(lot.get("charges_buy") or 0.0) / q
        if lot_gross <= rem_gross:
            rem_gross -= lot_gross
            tot_qty += q
            tot_cost += q * unit_cost
            tot_buy_chg += q * unit_bchg
            tot_gross += lot_gross
            sell_records.append({
                "buy_date": lot["buy_date"],
                "qty": q,
                "cost_val": q * unit_cost,
                "buy_chg": q * unit_bchg,
                "gross_val": lot_gross,
            })
        else:
            take_q = rem_gross / px
            left_q = q - take_q
            tot_qty += take_q
            tot_cost += take_q * unit_cost
            tot_buy_chg += take_q * unit_bchg
            tot_gross += rem_gross
            sell_records.append({
                "buy_date": lot["buy_date"],
                "qty": take_q,
                "cost_val": take_q * unit_cost,
                "buy_chg": take_q * unit_bchg,
                "gross_val": rem_gross,
            })
            remaining_lots.append({
                **lot,
                "qty": round(left_q, 6),
                "buy_value": round(left_q * unit_cost, 2),
                "charges_buy": round(left_q * unit_bchg, 2),
            })
            rem_gross = 0.0

    data["niftybees_lots"] = remaining_lots
    if tot_qty <= 0 or tot_gross <= 0:
        return {"drawn": 0.0, "qty_sold": 0.0, "charges": 0.0, "realized_pnl": 0.0}

    sell_chg = calc_etf_side_charges(tot_gross, "SELL", **ck)
    net_drawn = max(0.0, tot_gross - sell_chg["total"])
    total_real_pnl = 0.0
    for sr in sell_records:
        share = sr["gross_val"] / tot_gross
        alloc_schg = sell_chg["total"] * share
        alloc_brok = sell_chg["brokerage"] * share
        leg_net = (sr["gross_val"] - sr["cost_val"]) - sr["buy_chg"] - alloc_schg
        total_real_pnl += leg_net
        data["niftybees_sales"].append({
            "id": uuid.uuid4().hex[:8],
            "buy_date": sr["buy_date"],
            "sell_date": dt_iso,
            "qty": round(sr["qty"], 6),
            "sell_price": round(px, 4),
            "cost_value": round(sr["cost_val"], 2),
            "sell_value": round(sr["gross_val"], 2),
            "charges_sell": round(alloc_schg, 2),
            "brokerage_sell": round(alloc_brok, 2),
            "net_pnl_inr": round(leg_net, 2),
            "reason": reason,
        })
    return {
        "drawn": round(net_drawn, 2),
        "qty_sold": round(tot_qty, 6),
        "charges": round(sell_chg["total"], 2),
        "realized_pnl": round(total_real_pnl, 2),
    }


def record_etf_deposit_or_withdrawal(
    *,
    kind: str,  # "DEPOSIT" or "WITHDRAWAL"
    amount_inr: float,
    tx_date: str,
    niftybees_px: float,
    note: str = "",
    path: Path = ETF_PORTFOLIO_FILE,
) -> dict[str, Any]:
    data = load_etf_portfolio(path)
    kind_u = kind.upper().strip()
    amt = float(amount_inr)
    if amt <= 0:
        raise ValueError("Amount must be positive.")
    data["cashflows"].append({
        "id": uuid.uuid4().hex[:8],
        "date": tx_date,
        "type": kind_u,
        "amount_inr": round(amt, 2),
        "niftybees_px": round(float(niftybees_px), 4),
        "note": note.strip(),
    })
    if kind_u == "DEPOSIT":
        _add_niftybees_lot(data, amt, float(niftybees_px), tx_date, f"Deposit ({note or 'capital'})")
    else:
        _sell_niftybees_fifo(data, amt, float(niftybees_px), tx_date, f"Withdrawal ({note or 'cash out'})")
    save_etf_portfolio(data, path)
    return data


def record_etf_buy(
    *,
    index_name: str,
    etf_ticker: str,
    buy_price: float,
    qty: float,
    index_entry_px: float,
    ema_period: int,
    buy_date: str,
    fund_from_niftybees: bool = True,
    niftybees_px: float = 0.0,
    notes: str = "",
    path: Path = ETF_PORTFOLIO_FILE,
) -> dict[str, Any]:
    data = load_etf_portfolio(path)
    buy_val = round(float(buy_price) * float(qty), 2)
    ck = _settings_charge_kwargs(data["settings"])
    chg = calc_etf_side_charges(buy_val, "BUY", **ck)
    total_cost = round(buy_val + chg["total"], 2)
    idx_u = index_name.strip().upper()
    if fund_from_niftybees and niftybees_px > 0:
        _sell_niftybees_fifo(data, total_cost, float(niftybees_px), buy_date, f"Fund {etf_ticker.upper()}")
    pos = {
        "id": uuid.uuid4().hex[:8],
        "index_name": idx_u,
        "etf_ticker": etf_ticker.strip().upper(),
        "sector_group": ETF_SECTOR_GROUP_MAP.get(idx_u, idx_u),
        "ema_period": int(ema_period),
        "buy_date": buy_date,
        "buy_price": round(float(buy_price), 4),
        "index_entry_px": round(float(index_entry_px), 2),
        "qty": round(float(qty), 4),
        "buy_value": buy_val,
        "brokerage_buy": chg["brokerage"],
        "charges_buy": chg["total"],
        "total_cost": total_cost,
        "armed_50w": False,
        "armed_date": None,
        "armed_index_high": round(float(index_entry_px), 2),
        "status": "OPEN",
        "exit_date": None,
        "exit_price": None,
        "index_exit_px": None,
        "brokerage_sell": 0.0,
        "charges_sell": 0.0,
        "net_proceeds": 0.0,
        "net_pnl_inr": 0.0,
        "notes": notes.strip(),
        "updated_at": _utc_now_iso(),
    }
    data["positions"].append(pos)
    save_etf_portfolio(data, path)
    return pos


def mark_etf_armed_50w(
    position_id: str,
    *,
    armed_date: str | None = None,
    armed_index_high: float | None = None,
    path: Path = ETF_PORTFOLIO_FILE,
) -> bool:
    data = load_etf_portfolio(path)
    for p in data["positions"]:
        if p.get("id") == position_id and p.get("status") == "OPEN":
            p["armed_50w"] = True
            p["armed_date"] = armed_date or date.today().isoformat()
            if armed_index_high is not None and armed_index_high > 0:
                p["armed_index_high"] = round(float(armed_index_high), 2)
            p["updated_at"] = _utc_now_iso()
            save_etf_portfolio(data, path)
            return True
    return False


def close_etf_position(
    position_id: str,
    *,
    exit_price: float,
    exit_date: str,
    index_exit_px: float = 0.0,
    rotate_to_niftybees: bool = True,
    niftybees_px: float = 0.0,
    path: Path = ETF_PORTFOLIO_FILE,
) -> bool:
    data = load_etf_portfolio(path)
    ck = _settings_charge_kwargs(data["settings"])
    for p in data["positions"]:
        if p.get("id") == position_id and p.get("status") == "OPEN":
            qty = float(p.get("qty") or 0.0)
            sell_val = round(float(exit_price) * qty, 2)
            schg = calc_etf_side_charges(sell_val, "SELL", **ck)
            net_proc = round(sell_val - schg["total"], 2)
            net_pnl = round(net_proc - float(p.get("total_cost") or p.get("buy_value") or 0.0), 2)
            p["status"] = "CLOSED"
            p["exit_date"] = exit_date
            p["exit_price"] = round(float(exit_price), 4)
            p["index_exit_px"] = round(float(index_exit_px), 2)
            p["sell_value"] = sell_val
            p["brokerage_sell"] = schg["brokerage"]
            p["charges_sell"] = schg["total"]
            p["net_proceeds"] = net_proc
            p["net_pnl_inr"] = net_pnl
            p["updated_at"] = _utc_now_iso()
            if rotate_to_niftybees and niftybees_px > 0 and net_proc > 0:
                _add_niftybees_lot(data, net_proc, float(niftybees_px), exit_date, f"Exit {p['etf_ticker']}")
            save_etf_portfolio(data, path)
            return True
    return False


def delete_etf_position(position_id: str, path: Path = ETF_PORTFOLIO_FILE) -> bool:
    data = load_etf_portfolio(path)
    before = len(data["positions"])
    data["positions"] = [p for p in data["positions"] if p.get("id") != position_id]
    if len(data["positions"]) == before:
        return False
    save_etf_portfolio(data, path)
    return True


def record_etf_tax_payment(
    *,
    fy: str,
    amount_inr: float,
    paid_date: str,
    fund_from_niftybees: bool = False,
    niftybees_px: float = 0.0,
    note: str = "",
    path: Path = ETF_PORTFOLIO_FILE,
) -> dict[str, Any]:
    data = load_etf_portfolio(path)
    amt = float(amount_inr)
    if amt <= 0:
        raise ValueError("Tax payment must be positive.")
    data["tax_payments"].append({
        "id": uuid.uuid4().hex[:8],
        "fy": fy.strip(),
        "date": paid_date,
        "amount_inr": round(amt, 2),
        "note": note.strip(),
    })
    if fund_from_niftybees and niftybees_px > 0:
        _sell_niftybees_fifo(data, amt, float(niftybees_px), paid_date, f"Tax {fy}")
    save_etf_portfolio(data, path)
    return data


def update_etf_settings(new_settings: dict[str, Any], path: Path = ETF_PORTFOLIO_FILE) -> dict[str, Any]:
    data = load_etf_portfolio(path)
    data["settings"].update(new_settings)
    save_etf_portfolio(data, path)
    return data


# ---------------------------------------------------------------------------
# Position Evaluator (Zero-Memory Step-by-Step Guide)
# ---------------------------------------------------------------------------
def evaluate_etf_position(
    pos: dict[str, Any],
    index_weekly_df: pd.DataFrame | None,
    latest_etf_px: float | None = None,
) -> dict[str, Any]:
    """Evaluate an open ETF Rotation position strictly using underlying index's weekly Close & 50W EMA."""
    buy_px = float(pos.get("buy_price") or 0.0)
    idx_entry = float(pos.get("index_entry_px") or buy_px)
    qty = float(pos.get("qty") or 0.0)
    buy_val = float(pos.get("buy_value") or (buy_px * qty))
    tot_cost = float(pos.get("total_cost") or buy_val)
    buy_ts = pd.Timestamp(pos["buy_date"])
    armed = bool(pos.get("armed_50w", False))

    arm_target_idx = round(idx_entry * (1.0 + ARM_50W_PCT / 100.0), 2)
    cat_sl_idx = round(idx_entry * (1.0 - CAT_SL_PCT / 100.0), 2)
    arm_target_etf = round(buy_px * (1.0 + ARM_50W_PCT / 100.0), 2)
    cat_sl_etf = round(buy_px * (1.0 - CAT_SL_PCT / 100.0), 2)

    if index_weekly_df is None or index_weekly_df.empty:
        cur_etf = float(latest_etf_px or buy_px)
        mtm_val = qty * cur_etf
        return {
            **pos,
            "current_idx_px": idx_entry,
            "ema_50_idx": None,
            "peak_idx_high": idx_entry,
            "current_etf_px": round(cur_etf, 2),
            "mtm_value_inr": round(mtm_val, 2),
            "unrealized_pnl_inr": round(mtm_val - tot_cost, 2),
            "unrealized_pct": round((mtm_val / tot_cost - 1.0) * 100.0, 2) if tot_cost > 0 else 0.0,
            "idx_ret_pct": 0.0,
            "arm_target_idx": arm_target_idx,
            "cat_sl_idx": cat_sl_idx,
            "arm_target_etf": arm_target_etf,
            "cat_sl_etf": cat_sl_etf,
            "days_held": 0,
            "tax_tier": "STCG (20%)",
            "ltcg_progress": "0d / 366d",
            "action_status": "NO DATA — REFRESH SCAN",
            "status_tone": "gray",
            "next_instruction": "Run **Scan All 32 ETF Indices** to load latest Friday Close & 50W EMA.",
            "phase_label": "Phase 2 (Armed · Ride 50W)" if armed else "Phase 1 (Waiting +15%)",
        }

    cur_idx = float(index_weekly_df["Close"].iloc[-1])
    latest_ts = pd.Timestamp(index_weekly_df.index[-1])
    days_held = max(0, int((latest_ts - buy_ts).days))
    tax_tier = "LTCG (12.5%)" if days_held > 365 else "STCG (20%)"
    ltcg_progress = f"{min(days_held, 366)}d / 366d"
    ema_50_raw = index_weekly_df["EMA_50"].iloc[-1] if "EMA_50" in index_weekly_df.columns else np.nan
    ema_50_idx = float(ema_50_raw) if pd.notna(ema_50_raw) else None

    entry_fri = buy_ts if buy_ts.weekday() == 4 else (buy_ts + pd.offsets.Week(weekday=4))
    after_entry = index_weekly_df[index_weekly_df.index > entry_fri]
    peak_idx = max(idx_entry, cur_idx, float(pos.get("armed_index_high") or idx_entry))
    if not after_entry.empty:
        peak_idx = max(peak_idx, float(after_entry["High"].max()))

    if "IsClosed" in index_weekly_df.columns and index_weekly_df["IsClosed"].any():
        closed_df = index_weekly_df[index_weekly_df["IsClosed"]]
        latest_closed_close = float(closed_df["Close"].iloc[-1])
        latest_closed_ts = pd.Timestamp(closed_df.index[-1])
        latest_closed_ema50 = float(closed_df["EMA_50"].iloc[-1]) if ("EMA_50" in closed_df.columns and pd.notna(closed_df["EMA_50"].iloc[-1])) else ema_50_idx
        closed_after_entry = latest_closed_ts > entry_fri
    else:
        latest_closed_close = cur_idx
        latest_closed_ema50 = ema_50_idx
        closed_after_entry = not after_entry.empty

    # Estimate ETF live price if not explicitly supplied (mirrors index move cleanly)
    idx_ret_pct = ((cur_idx / idx_entry) - 1.0) * 100.0 if idx_entry > 0 else 0.0
    cur_etf = float(latest_etf_px) if (latest_etf_px is not None and latest_etf_px > 0) else (buy_px * (cur_idx / idx_entry) if idx_entry > 0 else buy_px)
    mtm_val = qty * cur_etf
    unreal_pnl = mtm_val - tot_cost
    unreal_pct = (mtm_val / tot_cost - 1.0) * 100.0 if tot_cost > 0 else 0.0

    # Strict Phase 1 / Phase 2 guidance
    if not armed:
        phase_label = "Phase 1 (Waiting +15% · -25% SL)"
        if peak_idx >= arm_target_idx or cur_idx >= arm_target_idx:
            action_status = "ARM 50W EMA NOW (+15% HIT!)"
            status_tone = "green"
            next_instr = (
                f"**SELL 0%!** Index reached **{peak_idx:,.2f}** (target **≥ {arm_target_idx:,.2f}** / ETF ~₹{arm_target_etf:,.2f}). "
                f"Click **Mark 50W EMA Armed** now — from this point, hold 100% until a **Friday Close < 50W EMA** "
                f"(currently **{ema_50_idx:,.2f}**)."
                if ema_50_idx is not None
                else f"**SELL 0%!** Click **Mark 50W EMA Armed** now."
            )
        elif closed_after_entry and latest_closed_close < cat_sl_idx:
            action_status = "EXIT 100% MONDAY (-25% SL HIT)"
            status_tone = "red"
            next_instr = (
                f"Friday Close (**{latest_closed_close:,.2f}**) broke below `-25%` SL (**{cat_sl_idx:,.2f}**). "
                f"Sell **100%** ({qty:g} units) Monday morning with an **iNAV limit order (≤ 0.25% spread)**, "
                f"then click **Close Trade** to rotate cash back into `{IDLE_ETF}`."
            )
        elif cur_idx < cat_sl_idx:
            action_status = "WATCH FRIDAY CLOSE (Testing -25% SL)"
            status_tone = "orange"
            next_instr = (
                f"Index ({cur_idx:,.2f}) is below `-25%` SL ({cat_sl_idx:,.2f}) mid-week. "
                f"**Do NOT panic-sell intraday** — exit 100% Monday **only if Friday closes below {cat_sl_idx:,.2f}**."
            )
        else:
            to_arm = ((arm_target_idx / cur_idx) - 1.0) * 100.0 if cur_idx > 0 else 0.0
            to_sl = ((cat_sl_idx / cur_idx) - 1.0) * 100.0 if cur_idx > 0 else 0.0
            action_status = "HOLD 100% (Phase 1 · Waiting +15%)"
            status_tone = "blue"
            next_instr = (
                f"Do nothing this week. **+15% Arm Target:** {arm_target_idx:,.2f} ({to_arm:+.1f}% away) | "
                f"**-25% Fri-Close SL:** < {cat_sl_idx:,.2f} ({to_sl:+.1f}% cushion). "
                f"Do **NOT** exit on 50W EMA yet."
            )
    else:
        phase_label = "Phase 2 (Armed · Ride 50W EMA)"
        if latest_closed_ema50 is not None and closed_after_entry and latest_closed_close < latest_closed_ema50:
            action_status = "EXIT 100% MONDAY (< 50W EMA)"
            status_tone = "red"
            next_instr = (
                f"Friday Close (**{latest_closed_close:,.2f}**) broke below **50W EMA ({latest_closed_ema50:,.2f})**. "
                f"Sell **100%** ({qty:g} units) Monday morning using an **iNAV limit order**, "
                f"then click **Close Trade** to auto-rotate proceeds into `{IDLE_ETF}`. Tax tier: **{tax_tier}**."
            )
        elif ema_50_idx is not None and cur_idx < ema_50_idx:
            action_status = "WATCH FRIDAY CLOSE (Testing 50W EMA)"
            status_tone = "orange"
            next_instr = (
                f"Mid-week price ({cur_idx:,.2f}) dipped below **50W EMA ({ema_50_idx:,.2f})**. "
                f"**Ignore mid-week dips** — sell 100% Monday **only if Friday closes below {ema_50_idx:,.2f}**."
            )
        else:
            cush = ((cur_idx / ema_50_idx) - 1.0) * 100.0 if (ema_50_idx and ema_50_idx > 0) else 0.0
            action_status = "HOLD 100% (Ride 50W EMA)"
            status_tone = "violet"
            next_instr = (
                f"Keep riding! Friday Close (**{cur_idx:,.2f}**) is **{cush:+.1f}%** above **50W EMA ({ema_50_idx:,.2f})**. "
                f"Tax progress: **{ltcg_progress}** ({tax_tier}). Only exit on a **Friday Close < {ema_50_idx:,.2f}**."
                if ema_50_idx is not None
                else "Keep riding — waiting for 50W EMA refresh."
            )

    return {
        **pos,
        "phase_label": phase_label,
        "current_idx_px": round(cur_idx, 2),
        "ema_50_idx": round(ema_50_idx, 2) if ema_50_idx is not None else None,
        "peak_idx_high": round(peak_idx, 2),
        "idx_ret_pct": round(idx_ret_pct, 2),
        "current_etf_px": round(cur_etf, 2),
        "mtm_value_inr": round(mtm_val, 2),
        "unrealized_pnl_inr": round(unreal_pnl, 2),
        "unrealized_pct": round(unreal_pct, 2),
        "arm_target_idx": arm_target_idx,
        "cat_sl_idx": cat_sl_idx,
        "arm_target_etf": arm_target_etf,
        "cat_sl_etf": cat_sl_etf,
        "days_held": days_held,
        "tax_tier": tax_tier,
        "ltcg_progress": ltcg_progress,
        "action_status": action_status,
        "status_tone": status_tone,
        "next_instruction": next_instr,
    }


# ---------------------------------------------------------------------------
# Portfolio Metrics: Live MTM Pool/4, XIRR, Brokerage, Charges, FY Tax Ledger
# ---------------------------------------------------------------------------
def compute_etf_portfolio_metrics(
    data: dict[str, Any],
    *,
    niftybees_live_px: float,
    evaluated_open_positions: list[dict[str, Any]],
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Compute exact live MTM Pool/4 sizing, XIRR (pre & post-tax), charges, and FY tax ledger."""
    today_dt = as_of_date or date.today()
    settings = data.get("settings") or {}
    divisor = max(1, int(settings.get("pool_divisor", POOL_DIVISOR)))
    ltcg_ex = max(0.0, float(settings.get("ltcg_exemption_inr", 125000.0)))
    ck = _settings_charge_kwargs(settings)

    # 1. Idle NIFTYBEES MTM value
    nb_qty = sum(float(l.get("qty") or 0.0) for l in data.get("niftybees_lots", []))
    nb_cost = sum(float(l.get("buy_value") or 0.0) + float(l.get("charges_buy") or 0.0) for l in data.get("niftybees_lots", []))
    nb_px = max(0.01, float(niftybees_live_px))
    nb_mtm = nb_qty * nb_px
    nb_unreal = nb_mtm - nb_cost

    # 2. Open sector ETFs MTM value
    open_mtm = sum(float(p.get("mtm_value_inr") or 0.0) for p in evaluated_open_positions)
    open_cost = sum(float(p.get("total_cost") or p.get("buy_value") or 0.0) for p in evaluated_open_positions)
    open_unreal = open_mtm - open_cost

    # 3. Exact audited MTM Pool / 4 sizing
    total_pool = nb_mtm + open_mtm
    next_lot_inr = float(round(total_pool / divisor, -3)) if total_pool >= 5000 else float(round(total_pool / divisor, 0))
    full_slots_free = int(nb_mtm // max(next_lot_inr, 1.0)) if next_lot_inr > 0 else 0
    partial_ok = (nb_mtm >= next_lot_inr * MIN_PARTIAL_RATIO) and (full_slots_free == 0) and (next_lot_inr > 0)

    # 4. Charges & Brokerage breakdown across everything
    total_brok = 0.0
    total_charges = 0.0
    for l in data.get("niftybees_lots", []):
        total_brok += float(l.get("brokerage_buy") or 0.0)
        total_charges += float(l.get("charges_buy") or 0.0)
    for s in data.get("niftybees_sales", []):
        total_brok += float(s.get("brokerage_sell") or 0.0)
        total_charges += float(s.get("charges_sell") or 0.0)
    for p in data.get("positions", []):
        total_brok += float(p.get("brokerage_buy") or 0.0) + float(p.get("brokerage_sell") or 0.0)
        total_charges += float(p.get("charges_buy") or 0.0) + float(p.get("charges_sell") or 0.0)

    # 5. FY Tax Ledger (realized sector ETF exits + realized NIFTYBEES sales)
    ledger = EtfTaxLedger(ltcg_exemption_inr=ltcg_ex)
    realized_sector_pnl = 0.0
    closed_positions = [p for p in data.get("positions", []) if p.get("status") == "CLOSED"]
    for p in closed_positions:
        gain = float(p.get("net_pnl_inr") or 0.0)
        realized_sector_pnl += gain
        if p.get("exit_date") and p.get("buy_date"):
            ledger.record_gain(p["exit_date"], p["buy_date"], gain)
    realized_nb_pnl = 0.0
    for s in data.get("niftybees_sales", []):
        gain = float(s.get("net_pnl_inr") or 0.0)
        realized_nb_pnl += gain
        if s.get("sell_date") and s.get("buy_date"):
            ledger.record_gain(s["sell_date"], s["buy_date"], gain)
    for tp in data.get("tax_payments", []):
        ledger.record_payment(str(tp.get("fy") or fy_label(tp.get("date", today_dt))), float(tp.get("amount_inr") or 0.0))

    fy_rows, tax_due_total, tax_paid_total, tax_debt = ledger.compute_ledger()

    # 6. Cashflow & XIRR (Pre-Tax & Est. Post-Tax including unrealized liquidation tax)
    total_deposited = 0.0
    total_withdrawn = 0.0
    cfs_pre: list[tuple[pd.Timestamp, float]] = []
    for cf in data.get("cashflows", []):
        amt = float(cf.get("amount_inr") or 0.0)
        dt_ts = pd.Timestamp(cf["date"])
        if str(cf.get("type")).upper() == "DEPOSIT":
            total_deposited += amt
            cfs_pre.append((dt_ts, -amt))
        else:
            total_withdrawn += amt
            cfs_pre.append((dt_ts, amt))
    net_invested = total_deposited - total_withdrawn

    # Estimate unrealized tax if liquidated today
    est_unr_tax = 0.0
    for l in data.get("niftybees_lots", []):
        q = float(l.get("qty") or 0.0)
        g = (q * nb_px) - (float(l.get("buy_value") or 0.0) + float(l.get("charges_buy") or 0.0))
        if g > 0:
            days = (today_dt - pd.Timestamp(l["buy_date"]).date()).days
            est_unr_tax += g * (0.125 if days > 365 else 0.20)
    for p in evaluated_open_positions:
        g = float(p.get("unrealized_pnl_inr") or 0.0)
        if g > 0:
            days = int(p.get("days_held") or 0)
            est_unr_tax += g * (0.125 if days > 365 else 0.20)

    # Subtract already-paid taxes as cash outflows only if funded externally; if funded from NIFTYBEES, total_pool already fell!
    # For clean investor XIRR, value terminal portfolio net of outstanding tax_debt + est_unr_tax
    pre_xirr_cfs = cfs_pre + [(pd.Timestamp(today_dt), total_pool)]
    post_terminal = max(0.0, total_pool - tax_debt - est_unr_tax)
    post_xirr_cfs = cfs_pre + [(pd.Timestamp(today_dt), post_terminal)]

    xirr_pre = calc_xirr(pre_xirr_cfs)
    xirr_post = calc_xirr(post_xirr_cfs)
    abs_pnl_pre = (total_pool + total_withdrawn) - total_deposited
    abs_ret_pct = (abs_pnl_pre / net_invested * 100.0) if net_invested > 0 else 0.0

    # Closed win rate
    closed_wins = sum(1 for p in closed_positions if float(p.get("net_pnl_inr") or 0.0) > 0)
    closed_win_pct = (closed_wins / len(closed_positions) * 100.0) if closed_positions else 0.0

    held_symbols = {str(p.get("index_name", "")).upper() for p in evaluated_open_positions}
    held_groups: dict[str, str] = {}
    for p in evaluated_open_positions:
        g = str(p.get("sector_group") or ETF_SECTOR_GROUP_MAP.get(str(p.get("index_name", "")).upper(), ""))
        if g:
            held_groups[g] = str(p.get("etf_ticker") or p.get("index_name"))

    return {
        "divisor": divisor,
        "net_invested_inr": round(net_invested, 0),
        "total_deposited_inr": round(total_deposited, 0),
        "total_withdrawn_inr": round(total_withdrawn, 0),
        "niftybees_qty": round(nb_qty, 4),
        "niftybees_px": round(nb_px, 2),
        "niftybees_mtm_inr": round(nb_mtm, 0),
        "niftybees_unreal_inr": round(nb_unreal, 0),
        "open_etf_mtm_inr": round(open_mtm, 0),
        "open_etf_unreal_inr": round(open_unreal, 0),
        "total_pool_inr": round(total_pool, 0),
        "next_lot_inr": next_lot_inr,
        "full_slots_free": full_slots_free,
        "partial_slot_ok": partial_ok,
        "partial_slot_amt": float(round(nb_mtm, -3)) if partial_ok else 0.0,
        "realized_sector_pnl_inr": round(realized_sector_pnl, 0),
        "realized_nb_pnl_inr": round(realized_nb_pnl, 0),
        "abs_pnl_pre_inr": round(abs_pnl_pre, 0),
        "abs_ret_pct": round(abs_ret_pct, 2),
        "xirr_pre_pct": xirr_pre,
        "xirr_post_pct": xirr_post,
        "total_brokerage_inr": round(total_brok, 2),
        "total_charges_inr": round(total_charges, 2),
        "fy_tax_rows": fy_rows,
        "tax_due_total_inr": tax_due_total,
        "tax_paid_total_inr": tax_paid_total,
        "tax_debt_inr": tax_debt,
        "est_unr_tax_inr": round(est_unr_tax, 0),
        "closed_count": len(closed_positions),
        "closed_win_pct": round(closed_win_pct, 1),
        "open_count": len(evaluated_open_positions),
        "held_symbols": held_symbols,
        "held_groups": held_groups,
    }


# ---------------------------------------------------------------------------
# Live ETF Rotation Scanner (All 32 Watchlist Indices)
# ---------------------------------------------------------------------------
def _fetch_watchlist_item_daily(disp: str, nse_name: str, yf_ticker: str | None, sess: Any, force_refresh: bool) -> pd.DataFrame:
    if nse_name.startswith("ETF:") and yf_ticker:
        try:
            raw = yf.Ticker(yf_ticker).history(period="10y", auto_adjust=False, actions=False)
            return _normalize_ohlc_df(raw)
        except Exception:
            return pd.DataFrame()
    live_df = fetch_index_ohlc(nse_name, years=10, force_refresh=force_refresh, nse_session=sess)
    # Prepend any official pre-launch / archived backfill committed in data/index_backfill/
    bf_path = INDEX_BACKFILL_DIR / f"{_safe_slug(nse_name)}.parquet"
    if bf_path.exists():
        try:
            bf_df = pd.read_parquet(bf_path)
            bf_df.index = pd.to_datetime(bf_df.index).tz_localize(None).normalize()
            if live_df.empty:
                return _normalize_ohlc_df(bf_df)
            live_df = live_df.copy()
            live_df.index = pd.to_datetime(live_df.index).tz_localize(None).normalize()
            missing = bf_df[~bf_df.index.isin(live_df.index)]
            if not missing.empty:
                return _normalize_ohlc_df(pd.concat([missing, live_df]).sort_index())
        except Exception:
            pass
    return live_df


def fetch_latest_etf_price(ticker: str) -> float | None:
    """Quick live/latest close fetch for an NSE ETF ticker (e.g., NIFTYBEES -> NIFTYBEES.NS)."""
    tk = ticker.strip().upper()
    if not tk:
        return None
    yfs = tk if tk.endswith(".NS") else f"{tk}.NS"
    try:
        hist = yf.Ticker(yfs).history(period="5d", auto_adjust=False, actions=False)
        if not hist.empty and "Close" in hist.columns:
            val = float(hist["Close"].dropna().iloc[-1])
            return round(val, 2) if val > 0 else None
    except Exception:
        return None
    return None


def fetch_etf_weekly_chart_df(etf_ticker: str, years: int = 10) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch weekly OHLC + 50/100/200W EMAs + RSI + Volume for an actual NSE ETF ticker (e.g. MODEFENCE)."""
    tk = etf_ticker.strip().upper()
    yfs = tk if tk.endswith(".NS") else f"{tk}.NS"
    try:
        raw = yf.Ticker(yfs).history(period=f"{years}y", auto_adjust=False, actions=False)
        daily = _normalize_ohlc_df(raw)
        if daily.empty:
            return pd.DataFrame(), {}
        w_raw, is_live, pace = build_weekly_bars(daily)
        if w_raw.empty:
            return pd.DataFrame(), {}
        return enrich_weekly_indicators(w_raw, is_live_week=is_live, live_pace_ratio=pace, prefer_turnover_for_rvol=False)
    except Exception:
        return pd.DataFrame(), {}


def import_index_history_csv(display_name: str, csv_bytes: bytes) -> tuple[int, str, str]:
    """Merge a user-uploaded backfilled index CSV (niftyindices.com or TradingView export)
    permanently into data/ohlc_indices/<slug>.parquet to unlock 200W EMA history.
    Returns (total_rows, start_date_str, end_date_str).
    """
    import io

    disp_u = display_name.strip().upper()
    nse_name = ETF_DISPLAY_TO_NSE.get(disp_u, disp_u)
    if nse_name.startswith("ETF:"):
        raise ValueError(f"{disp_u} is an ETF symbol, not an NSE index.")

    df = pd.read_csv(io.BytesIO(csv_bytes))
    if df.empty:
        raise ValueError("Uploaded CSV is empty.")

    # Normalize flexible column names (niftyindices.com, NSE, or TradingView exports)
    col_map: dict[str, str] = {}
    for col in df.columns:
        cl = str(col).strip().lower()
        if cl in ("date", "time", "timestamp", "historicaldate", "eod_timestamp"):
            col_map[col] = "Date"
        elif cl.startswith("open"):
            col_map[col] = "Open"
        elif cl.startswith("high"):
            col_map[col] = "High"
        elif cl.startswith("low"):
            col_map[col] = "Low"
        elif cl.startswith("close") or cl == "ltp":
            col_map[col] = "Close"
        elif "share" in cl or "volume" in cl or "qty" in cl:
            col_map[col] = "Volume"
        elif "turnover" in cl:
            col_map[col] = "Turnover"
    renamed = df.rename(columns=col_map)
    for req in ("Date", "Open", "High", "Low", "Close"):
        if req not in renamed.columns:
            raise ValueError(f"CSV missing required column '{req}'. Found: {list(df.columns)}")

    parsed = pd.DataFrame({
        "Date": pd.to_datetime(renamed["Date"].astype(str).str.strip(), format="mixed", dayfirst=True, errors="coerce"),
        "Open": pd.to_numeric(renamed["Open"].astype(str).str.replace(",", ""), errors="coerce"),
        "High": pd.to_numeric(renamed["High"].astype(str).str.replace(",", ""), errors="coerce"),
        "Low": pd.to_numeric(renamed["Low"].astype(str).str.replace(",", ""), errors="coerce"),
        "Close": pd.to_numeric(renamed["Close"].astype(str).str.replace(",", ""), errors="coerce"),
        "Volume": pd.to_numeric(renamed["Volume"].astype(str).str.replace(",", ""), errors="coerce").fillna(0.0) if "Volume" in renamed.columns else 0.0,
        "Turnover": pd.to_numeric(renamed["Turnover"].astype(str).str.replace(",", ""), errors="coerce").fillna(0.0) if "Turnover" in renamed.columns else 0.0,
    }).dropna(subset=["Date", "Open", "High", "Low", "Close"])
    if parsed.empty:
        raise ValueError("No valid OHLC rows could be parsed from the CSV.")
    parsed["Date"] = pd.to_datetime(parsed["Date"]).dt.tz_localize(None).dt.normalize()
    uploaded_df = parsed.set_index("Date").sort_index()
    uploaded_df = uploaded_df[~uploaded_df.index.duplicated(keep="last")]

    cache_path = INDEX_CACHE_DIR / f"{_safe_slug(nse_name)}.parquet"
    if cache_path.exists():
        try:
            existing = pd.read_parquet(cache_path)
            existing.index = pd.to_datetime(existing.index).tz_localize(None).normalize()
            merged = pd.concat([uploaded_df[~uploaded_df.index.isin(existing.index)], existing]).sort_index()
        except Exception:
            merged = uploaded_df
    else:
        merged = uploaded_df

    merged = _normalize_ohlc_df(merged)
    merged.to_parquet(cache_path)
    # Also persist uploaded older rows to data/index_backfill/ so they survive cache refreshes
    merged.to_parquet(INDEX_BACKFILL_DIR / f"{_safe_slug(nse_name)}.parquet")
    return len(merged), merged.index.min().strftime("%Y-%m-%d"), merged.index.max().strftime("%Y-%m-%d")


def allocate_etf_slots(rows: list[dict[str, Any]], metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach exact step-by-step slot recommendation & ₹ amount to every BUY signal."""
    out = [dict(r) for r in rows]
    held_syms: set[str] = set(metrics.get("held_symbols") or set())
    assigned_groups: dict[str, str] = dict(metrics.get("held_groups") or {})
    rem_cash = float(metrics.get("niftybees_mtm_inr") or 0.0)
    next_lot = float(metrics.get("next_lot_inr") or 0.0)
    tax_debt = float(metrics.get("tax_debt_inr") or 0.0)
    # Reserve unpaid FY tax_debt before allocating new lots!
    rem_cash_after_tax = max(0.0, rem_cash - tax_debt)

    buy_indices = [i for i, r in enumerate(out) if r["signal_state"] == "BUY NOW"]
    # Tie-break: deeper EMA (200W over 100W), then lower RSI (deeper pullback)
    buy_indices.sort(key=lambda i: (int(out[i].get("ema_hit") or 0), -(float(out[i].get("rsi_14") or 50.0))), reverse=True)

    rank = 0
    for idx in buy_indices:
        r = out[idx]
        sym = str(r["index_name"]).upper()
        grp = str(r["sector_group"])
        etf = str(r["suggested_etf"])
        if sym in held_syms:
            r["slot_action"] = "SKIP — Already Open"
            r["recommended_inr"] = 0.0
            continue
        if grp in assigned_groups:
            r["slot_action"] = f"SKIP — Group Full ({grp}: {assigned_groups[grp]})"
            r["recommended_inr"] = 0.0
            continue
        if next_lot <= 0:
            r["slot_action"] = "DEPOSIT CAPITAL FIRST (Add ₹ in Portfolio)"
            r["recommended_inr"] = 0.0
            continue
        if rem_cash_after_tax >= next_lot:
            rank += 1
            rem_cash_after_tax -= next_lot
            assigned_groups[grp] = etf
            r["slot_action"] = f"BUY #{rank}: ₹{next_lot:,.0f} in {etf} (Mon iNAV Limit ≤ 0.25%)"
            r["recommended_inr"] = next_lot
        elif rem_cash_after_tax >= next_lot * MIN_PARTIAL_RATIO:
            rank += 1
            part = float(round(rem_cash_after_tax, -3)) if rem_cash_after_tax >= 5000 else float(round(rem_cash_after_tax, 0))
            rem_cash_after_tax = 0.0
            assigned_groups[grp] = etf
            r["slot_action"] = f"PARTIAL BUY #{rank}: ₹{part:,.0f} in {etf} (≥40% rule)"
            r["recommended_inr"] = part
        else:
            r["slot_action"] = f"SKIP — Pool Full (<40% slot; hold {IDLE_ETF})"
            r["recommended_inr"] = 0.0

    for r in out:
        r.setdefault("slot_action", "—")
        r.setdefault("recommended_inr", 0.0)
    return out


def scan_etf_rotation_watchlist(
    *,
    force_refresh: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Scan all 32 watchlist ETF indices strictly under All-32 · Pool/4 · Ride 50W rules."""
    sess = _nse_session()
    nifty_daily = fetch_index_ohlc("NIFTY 50", years=10, force_refresh=force_refresh, nse_session=sess)
    nifty_w_raw, nl, np_ = build_weekly_bars(nifty_daily) if not nifty_daily.empty else (pd.DataFrame(), False, 1.0)
    nifty_w, _ = enrich_weekly_indicators(nifty_w_raw, nl, np_, prefer_turnover_for_rvol=True) if not nifty_w_raw.empty else (pd.DataFrame(), {})

    n13_val = n26_val = None
    if len(nifty_w) >= 14:
        c0 = float(nifty_w["Close"].iloc[-1])
        c13 = float(nifty_w["Close"].iloc[-14])
        if c13 > 0:
            n13_val = ((c0 / c13) - 1.0) * 100.0
    if len(nifty_w) >= 27:
        c0 = float(nifty_w["Close"].iloc[-1])
        c26 = float(nifty_w["Close"].iloc[-27])
        if c26 > 0:
            n26_val = ((c0 / c26) - 1.0) * 100.0

    rows: list[dict[str, Any]] = []
    weekly_map: dict[str, pd.DataFrame] = {}
    total = len(ETF_ROTATION_WATCHLIST)

    def _work(item: tuple[str, str, str | None, str, str]) -> tuple[dict[str, Any], pd.DataFrame]:
        disp, nse_nm, yf_t, grp, proxy_etf = item
        daily = _fetch_watchlist_item_daily(disp, nse_nm, yf_t, sess, force_refresh)
        if daily.empty:
            return ({
                "index_name": disp, "sector_group": grp, "suggested_etf": proxy_etf,
                "signal_state": "NO DATA", "weeks": 0, "close": None, "ema_50": None,
                "ema_100": None, "ema_200": None, "ema_hit": None, "dist_pct": None,
                "rsi_14": None, "ema_stack": "N/A", "rs_label": "N/A", "rs_26w": None,
                "reasons": "Could not load OHLC data", "checks": "",
            }, pd.DataFrame())
        w_raw, is_live, pace = build_weekly_bars(daily)
        enr, meta = enrich_weekly_indicators(w_raw, is_live, pace, prefer_turnover_for_rvol=True)
        closed_enr = enr[enr["IsClosed"]] if ("IsClosed" in enr.columns and enr["IsClosed"].any()) else enr
        wks = len(closed_enr)
        last = closed_enr.iloc[-1]
        c_px = float(last["Close"])
        l_px = float(last["Low"])
        h_px = float(last["High"])
        e50 = float(last["EMA_50"]) if pd.notna(last.get("EMA_50")) else None
        e100 = float(last["EMA_100"]) if pd.notna(last.get("EMA_100")) else None
        e200 = float(last["EMA_200"]) if pd.notna(last.get("EMA_200")) else None
        rsi = float(last["RSI_14"]) if pd.notna(last.get("RSI_14")) else None
        cpos = float(last["Close_Pos"]) if pd.notna(last.get("Close_Pos")) else 0.5
        rvol = float(last["RVOL_Adj"]) if pd.notna(last.get("RVOL_Adj")) else None

        if wks < 200:
            return ({
                "index_name": disp, "sector_group": grp, "suggested_etf": proxy_etf,
                "signal_state": "MATURING (<200W)", "weeks": wks, "close": round(c_px, 2),
                "ema_50": round(e50, 2) if e50 else None, "ema_100": round(e100, 2) if e100 else None,
                "ema_200": None, "ema_hit": None, "dist_pct": None,
                "rsi_14": round(rsi, 1) if rsi is not None else None, "ema_stack": f"{wks}/200W",
                "rs_label": "N/A", "rs_26w": None,
                "reasons": f"Waiting for 200W history ({200 - wks} wks left — auto-joins pool)",
                "checks": f"History {wks}/200W",
            }, enr)

        elig = [p for p in (50, 100, 200) if pd.notna(last.get(f"EMA_{p}"))]
        stack = classify_ema_stack(last, elig)
        is_bull = stack == "BULLISH_STACK"

        # Check deeper EMA first (200W then 100W)
        matched_ema: int | None = None
        matched_dist: float | None = None
        matched_slope: float | None = None
        matched_touch_type = ""
        matched_first_touch = False
        nearest_ema: int | None = None
        nearest_dist: float | None = None

        for p in (200, 100):
            ev = float(last[f"EMA_{p}"])
            touched, tdist, ttype = is_bar_touching_ema(l_px, h_px, c_px, ev, zone_pct=ZONE_PCT)
            cdist = ((c_px / ev) - 1.0) * 100.0
            if nearest_dist is None or abs(cdist) < abs(nearest_dist):
                nearest_ema, nearest_dist = p, round(cdist, 2)
            if touched and matched_ema is None:
                eps_res = find_touch_episodes(closed_enr, ema_period=p, zone_pct=ZONE_PCT, min_swing_away_pct=MIN_SWING_PCT)
                last_closed_dt = closed_enr.index[-1].strftime("%Y-%m-%d")
                act = eps_res.get("active_episode")
                comp = eps_res.get("completed_episodes") or []
                is_first = (
                    (act is not None and act.get("start_date") == last_closed_dt)
                    or (comp and comp[-1].touch_date == last_closed_dt)
                )
                matched_ema = p
                matched_dist = round(tdist, 2)
                sv = last.get(f"EMA_{p}_Slope_Pct")
                matched_slope = round(float(sv), 2) if pd.notna(sv) else 0.0
                matched_touch_type = ttype
                matched_first_touch = bool(is_first)

        eval_ema = matched_ema or nearest_ema or 100
        eval_slope = matched_slope if matched_slope is not None else (float(last[f"EMA_{eval_ema}_Slope_Pct"]) if pd.notna(last.get(f"EMA_{eval_ema}_Slope_Pct")) else 0.0)
        _, rs26, rs_lbl = compute_relative_strength(
            symbol=disp, weekly_df=closed_enr, eval_pos=wks - 1, close_px=c_px,
            nifty_ret_13w=n13_val, nifty_ret_26w=n26_val, best_ema=eval_ema,
            ema_stack=stack, ema_slope=eval_slope, has_vol=bool(meta.get("has_volume")),
            rvol_adj=rvol, close_pos=cpos, deliv_pct=None,
        )
        slope_ok = eval_slope > 0.0
        rsi_ok = (rsi is None) or (rsi <= RSI_MAX)
        rs_ok = rs_lbl != "VALUE TRAP"

        first_ok = bool(matched_ema and matched_first_touch)
        checks = (
            f"Stack {'✅' if is_bull else '❌'} | "
            f"Touch {'✅' if matched_ema else '❌'} | "
            f"Slope {'✅' if slope_ok else '❌'} | "
            f"RSI {'✅' if rsi_ok else '❌'} | "
            f"RS {'✅' if rs_ok else '❌'} | "
            f"1st {'✅' if (not matched_ema or first_ok) else '❌'}"
        )

        if matched_ema and is_bull and slope_ok and rsi_ok and rs_ok and matched_first_touch:
            state = "BUY NOW"
            reasons = f"ALL RULES PASSED ({matched_ema}W {matched_touch_type} · Slope {eval_slope:+.2f}% · RS {rs_lbl})"
        elif matched_ema:
            fails = []
            if not is_bull: fails.append(f"Stack={stack}")
            if not slope_ok: fails.append(f"Slope={eval_slope:+.2f}%")
            if not rsi_ok: fails.append(f"RSI={rsi:.1f}>60")
            if not rs_ok: fails.append("VALUE TRAP")
            if not matched_first_touch: fails.append("Repeat week of active touch")
            state = "BLOCKED"
            reasons = " | ".join(fails)
        elif is_bull and nearest_dist is not None and abs(nearest_dist) <= 6.0:
            state = "NEAR ZONE"
            reasons = f"{nearest_dist:+.1f}% from {nearest_ema}W EMA (watch ±2%)"
        else:
            state = "WAIT"
            reasons = f"{nearest_dist:+.1f}% from {nearest_ema}W EMA" if nearest_dist is not None else stack

        return ({
            "index_name": disp,
            "sector_group": grp,
            "suggested_etf": proxy_etf,
            "signal_state": state,
            "weeks": wks,
            "last_bar_date": closed_enr.index[-1].strftime("%Y-%m-%d"),
            "close": round(c_px, 2),
            "ema_50": round(e50, 2) if e50 else None,
            "ema_100": round(e100, 2) if e100 else None,
            "ema_200": round(e200, 2) if e200 else None,
            "ema_hit": matched_ema or nearest_ema,
            "dist_pct": matched_dist if matched_dist is not None else nearest_dist,
            "slope_pct": round(eval_slope, 2),
            "rsi_14": round(rsi, 1) if rsi is not None else None,
            "ema_stack": stack,
            "rs_label": rs_lbl,
            "rs_26w": rs26,
            "checks": checks,
            "reasons": reasons,
        }, enr)

    done = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_work, item): item[0] for item in ETF_ROTATION_WATCHLIST}
        for fut in as_completed(futs):
            nm = futs[fut]
            done += 1
            if progress_cb:
                progress_cb(done, total, nm)
            try:
                row, enr = fut.result()
                rows.append(row)
                if not enr.empty:
                    weekly_map[nm] = enr
            except Exception as exc:
                rows.append({
                    "index_name": nm, "sector_group": ETF_SECTOR_GROUP_MAP.get(nm, nm),
                    "suggested_etf": ETF_DISPLAY_TO_PROXY.get(nm, ""), "signal_state": "ERROR",
                    "weeks": 0, "reasons": str(exc), "checks": "",
                })

    order = {"BUY NOW": 0, "BLOCKED": 1, "NEAR ZONE": 2, "WAIT": 3, "MATURING (<200W)": 4, "NO DATA": 5, "ERROR": 6}
    rows.sort(key=lambda r: (order.get(r["signal_state"], 9), abs(float(r["dist_pct"])) if r.get("dist_pct") is not None else 999.0))
    return {
        "rows": rows,
        "weekly_map": weekly_map,
        "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
        "ready_count": sum(1 for r in rows if r["weeks"] >= 200),
        "maturing_count": sum(1 for r in rows if r["signal_state"] == "MATURING (<200W)"),
        "buy_count": sum(1 for r in rows if r["signal_state"] == "BUY NOW"),
    }


# ---------------------------------------------------------------------------
# Telegram Alert Formatting & Dispatch (Index-Value Signals + Open ETF Trades)
# ---------------------------------------------------------------------------
def _md_inline_to_tg_html(text: str) -> str:
    """Escape text for Telegram HTML and convert simple **bold** / `code` spans."""
    safe = html.escape(str(text))
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"`([^`]+)`", r"<code>\1</code>", safe)
    return safe


def _append_tg_chunk(chunks: list[str], current: str, block: str, max_len: int = 3800) -> str:
    if len(current) + len(block) > max_len and current.strip():
        chunks.append(current)
        return block
    return current + block


def format_etf_rotation_telegram_messages(
    scan_res: dict[str, Any],
    eval_open: list[dict[str, Any]],
    metrics: dict[str, Any],
    *,
    max_inav_spread_pct: float = 0.25,
) -> list[str]:
    """Format complete ETF Rotation Telegram alerts (BUY NOW, Near Zone, Open Trade Phase 1/2, Sizing & Tax)."""
    divisor = int(metrics.get("divisor") or POOL_DIVISOR)
    nb_mtm = float(metrics.get("niftybees_mtm_inr") or 0.0)
    open_mtm = float(metrics.get("open_etf_mtm_inr") or 0.0)
    total_pool = float(metrics.get("total_pool_inr") or 0.0)
    next_lot = float(metrics.get("next_lot_inr") or 0.0)
    tax_debt = float(metrics.get("tax_debt_inr") or 0.0)
    tax_due = float(metrics.get("tax_due_total_inr") or 0.0)
    tax_paid = float(metrics.get("tax_paid_total_inr") or 0.0)
    full_free = int(metrics.get("full_slots_free") or 0)
    partial_ok = bool(metrics.get("partial_slot_ok"))
    held_groups = metrics.get("held_groups") or {}

    slot_txt = f"{full_free} full slot(s)" + (" + 1 partial (≥40%)" if partial_ok else "")
    groups_txt = ", ".join(f"{g} ({t})" for g, t in sorted(held_groups.items())) or "None"
    scanned_at = str(scan_res.get("scanned_at") or "N/A")
    ready_cnt = int(scan_res.get("ready_count") or 0)
    mat_cnt = int(scan_res.get("maturing_count") or 0)

    tax_line = ""
    if tax_debt > 0:
        tax_line = (
            f"\n⚠️ <b>FY Tax Reserve Alert:</b> Unpaid ₹{tax_debt:,.0f} "
            f"(Due ₹{tax_due:,.0f} − Paid ₹{tax_paid:,.0f}) — held back from new slot sizing!"
        )

    header = (
        f"📊 <b>ETF ROTATION · ALL-32 · POOL ÷ {divisor} · RIDE 50W EMA</b>\n"
        f"<i>Alerts strictly on NSE Index values (NOT ETF prices)</i>\n"
        f"Scanned: {html.escape(scanned_at)} · Active: {ready_cnt}/32 · Maturing: {mat_cnt}\n\n"
        f"💰 <b>PORTFOLIO &amp; LOT SIZING</b>\n"
        f"• <b>Total Pool (MTM):</b> ₹{total_pool:,.0f} (NB ₹{nb_mtm:,.0f} + Open ₹{open_mtm:,.0f})\n"
        f"• <b>Next New Lot:</b> <code>₹{next_lot:,.0f}</code>  ({slot_txt})\n"
        f"• <b>Held Groups:</b> {html.escape(groups_txt)}\n"
        f"• <b>XIRR:</b> Post-tax {float(metrics.get('xirr_post_pct') or 0.0):.2f}% | "
        f"Pre-tax {float(metrics.get('xirr_pre_pct') or 0.0):.2f}%"
        f"{tax_line}\n\n"
    )

    chunks: list[str] = []
    current = header

    # Allocate slots on scan rows so BUY/SKIP rupee instructions match the UI exactly
    rows = allocate_etf_slots(list(scan_res.get("rows") or []), metrics)
    buy_rows = [r for r in rows if r.get("signal_state") == "BUY NOW"]

    if buy_rows:
        buy_hdr = f"🟢 <b>BUY NOW SIGNALS ({len(buy_rows)})</b>\n"
        current = _append_tg_chunk(chunks, current, buy_hdr)
        for idx, r in enumerate(buy_rows, start=1):
            rec_amt = float(r.get("recommended_inr") or 0.0)
            act_icon = "✅" if rec_amt > 0 else "⏸"
            close_px = r.get("close")
            ema50 = r.get("ema_50")
            dist_pct = r.get("dist_pct")
            rsi = r.get("rsi_14")
            close_s = f"{float(close_px):,.2f}" if close_px is not None else "N/A"
            ema50_s = f"{float(ema50):,.2f}" if ema50 is not None else "N/A"
            dist_s = f"{float(dist_pct):+.2f}%" if dist_pct is not None else "N/A"
            rsi_s = f"{float(rsi):.1f}" if rsi is not None else "N/A"
            levels_line = ""
            if close_px is not None and float(close_px) > 0:
                cp = float(close_px)
                arm_lvl = cp * (1.0 + ARM_50W_PCT / 100.0)
                sl_lvl = cp * (1.0 - CAT_SL_PCT / 100.0)
                levels_line = (
                    f"• <b>Index Levels:</b> +{ARM_50W_PCT:.0f}% Arm ≥ {arm_lvl:,.2f} · "
                    f"-{CAT_SL_PCT:.0f}% Fri-Close SL &lt; {sl_lvl:,.2f}\n"
                )
            exec_note = (
                f"• <i>Order: Monday morning iNAV limit (≤ {max_inav_spread_pct:.2f}% spread). Log fill in app.</i>\n"
                if rec_amt > 0
                else ""
            )
            block = (
                f"<b>{idx}. {html.escape(str(r.get('index_name', '')))} → "
                f"{html.escape(str(r.get('suggested_etf', '')))}</b> "
                f"({html.escape(str(r.get('ema_hit', '')))}W · {html.escape(str(r.get('sector_group', '')))})\n"
                f"• {act_icon} <b>{html.escape(str(r.get('slot_action', '—')))}</b>\n"
                f"• <b>Index:</b> {close_s} ({dist_s} vs {html.escape(str(r.get('ema_hit', '')))}W) · "
                f"50W {ema50_s} · RSI {rsi_s} · RS {html.escape(str(r.get('rs_label', 'N/A')))}\n"
                f"{levels_line}"
                f"• <i>{html.escape(str(r.get('checks', '')))}</i>\n"
                f"{exec_note}\n"
            )
            current = _append_tg_chunk(chunks, current, block)
    else:
        near_rows = [r for r in rows if r.get("signal_state") == "NEAR ZONE"]
        near_line = ""
        if near_rows:
            preview = ", ".join(
                f"{html.escape(str(r.get('index_name', '')))} ({float(r['dist_pct']):+.1f}% vs {r.get('ema_hit')}W)"
                for r in near_rows[:5]
                if r.get("dist_pct") is not None
            )
            if preview:
                near_line = f"\n<i>Near Zone (watch ±2%): {preview}</i>"
        no_buy_block = (
            f"🟡 <b>BUY NOW SIGNALS (0)</b>\n"
            f"No fresh first-touch Index setups this week — stay parked in <b>{html.escape(IDLE_ETF)}</b>."
            f"{near_line}\n\n"
        )
        current = _append_tg_chunk(chunks, current, no_buy_block)

    # Open ETF positions — strictly Index-value triggered Phase 1 / Phase 2 guidance
    open_hdr = f"💼 <b>OPEN ETF POSITIONS ({len(eval_open)})</b>\n"
    if not eval_open:
        current = _append_tg_chunk(chunks, current, open_hdr + "No open sector ETF positions currently tracked.\n")
    else:
        current = _append_tg_chunk(chunks, current, open_hdr)
        for idx, p in enumerate(eval_open, start=1):
            st_txt = str(p.get("action_status") or "")
            st_up = st_txt.upper()
            if "ARM 50W EMA NOW" in st_up:
                icon = "🟢"
            elif "EXIT 100% MONDAY" in st_up:
                icon = "🔴"
            elif "WATCH FRIDAY CLOSE" in st_up:
                icon = "🟠"
            elif "RIDE 50W" in st_up:
                icon = "🟣"
            elif "PHASE 1" in st_up:
                icon = "🔵"
            else:
                icon = "⚪"

            ema50_val = p.get("ema_50_idx")
            ema50_txt = f" · 50W EMA {float(ema50_val):,.2f}" if ema50_val is not None else ""
            instr_html = _md_inline_to_tg_html(p.get("next_instruction") or "")
            block = (
                f"{icon} <b>{idx}. {html.escape(str(p.get('etf_ticker', '')))}</b> "
                f"({html.escape(str(p.get('index_name', '')))}) · <code>{html.escape(st_txt)}</code>\n"
                f"• <b>Phase:</b> {html.escape(str(p.get('phase_label', '')))}\n"
                f"• <b>Index:</b> Entry {float(p.get('index_entry_px') or 0.0):,.2f} → "
                f"<b>{float(p.get('current_idx_px') or 0.0):,.2f}</b> "
                f"({float(p.get('idx_ret_pct') or 0.0):+.1f}%) · Peak {float(p.get('peak_idx_high') or 0.0):,.2f}\n"
                f"• <b>Levels (Index):</b> +{ARM_50W_PCT:.0f}% Arm {float(p.get('arm_target_idx') or 0.0):,.2f} · "
                f"-{CAT_SL_PCT:.0f}% SL {float(p.get('cat_sl_idx') or 0.0):,.2f}{ema50_txt}\n"
                f"• <b>ETF MTM:</b> {float(p.get('qty') or 0.0):g} sh @ ₹{float(p.get('current_etf_px') or 0.0):,.2f} = "
                f"₹{float(p.get('mtm_value_inr') or 0.0):,.0f} "
                f"(<b>{'+' if float(p.get('unrealized_pnl_inr') or 0.0) >= 0 else '-'}₹{abs(float(p.get('unrealized_pnl_inr') or 0.0)):,.0f}</b> / "
                f"<b>{float(p.get('unrealized_pct') or 0.0):+.1f}%</b>)\n"
                f"• <b>Tax:</b> {html.escape(str(p.get('ltcg_progress', '0d / 366d')))} "
                f"({html.escape(str(p.get('tax_tier', 'STCG (20%)')))})\n"
                f"<blockquote><i>{instr_html}</i></blockquote>\n\n"
            )
            current = _append_tg_chunk(chunks, current, block)

    if current.strip():
        chunks.append(current)
    return chunks


def send_etf_rotation_telegram_alerts(
    scan_res: dict[str, Any],
    eval_open: list[dict[str, Any]],
    metrics: dict[str, Any],
    settings: dict[str, Any],
    *,
    max_inav_spread_pct: float = 0.25,
) -> tuple[bool, str]:
    """Send formatted ETF Rotation signals & open-trade alerts to Telegram."""
    from alerts import _post_telegram_messages

    messages = format_etf_rotation_telegram_messages(
        scan_res,
        eval_open,
        metrics,
        max_inav_spread_pct=max_inav_spread_pct,
    )
    item_count = max(1, int(scan_res.get("buy_count") or 0) + len(eval_open))
    return _post_telegram_messages(messages, settings, item_count)
