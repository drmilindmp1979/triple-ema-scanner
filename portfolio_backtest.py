"""Reproducible 10-Year Active Portfolio, NIFTYBEES Rotation, Charges & Tax Backtest.

Fetches 15 years of NSE/Yahoo OHLC (first ~3.85 yrs warms up the 200W EMA, leaving a true
10.0-year active window ending on the latest CLOSED Friday weekly candle), simulates:
- Exact live Strict Bullish-Stack 200W Sniper rule (verdict_engine.is_sniper_setup_fields)
- Sweet Spot B Habit D exits (50% @ +12% GTT, 50% @ -15% Friday-close Trailing SL, floor Entry)
- Pool / 4 sizing with all 4 Slot Priority Rules + idle NIFTYBEES rotation
- Full NSE zero-brokerage STT/stamp/SEBI/DP charges, slippage, and FY 20% STCG / 12.5% LTCG tax
- Survivorship-bias stress test injecting fallen/demoted ex-NIFTY 50 / Next 50 names
- Benchmarks: UTI Nifty 50 Direct (TRI), Parag Parikh Flexi Cap Direct, HDFC Flexi Cap Direct
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from config import DATA_DIR, HABIT_D_STEP1_PCT, HABIT_D_TRAIL_PCT, POOL_DIVISOR, get_strategy_profile
from data_manager import _normalize_ohlc_df, build_weekly_bars, get_index_constituents
from episode_engine import find_touch_episodes
from indicators import enrich_weekly_indicators
from trade_tracker import _build_symbol_industry_map, _canonical_sector
from verdict_engine import is_sniper_setup_fields, score_historical_episodes

BT_15Y_DIR = DATA_DIR / "backtest_15y_cache"
BT_15Y_DIR.mkdir(parents=True, exist_ok=True)

# Former NIFTY 50 / NIFTY NEXT 50 stocks removed between 2016–2026 with (Industry, active_until)
# cutoffs so survivorship-aware runs stop eligibility after index removal instead of through 2026.
HISTORICAL_REMOVED_N100: dict[str, tuple[str, str]] = {
    "YESBANK": ("Financial Services", "2020-03-27"),
    "ZEEL": ("Media Entertainment & Publication", "2020-09-25"),
    "IDEA": ("Telecommunication", "2020-03-27"),
    "SAMMAANCAP": ("Financial Services", "2020-03-27"),  # Formerly Indiabulls Housing Finance
    "PEL": ("Financial Services", "2023-09-29"),
    "BANDHANBNK": ("Financial Services", "2024-03-28"),
    "PAYTM": ("Financial Services", "2024-09-30"),
    "UPL": ("Chemicals", "2024-03-28"),
    "BIOCON": ("Healthcare", "2023-09-29"),
    "LUPIN": ("Healthcare", "2023-03-31"),
    "AUROPHARMA": ("Healthcare", "2023-03-31"),
    "GLAND": ("Healthcare", "2023-09-29"),
    "ACC": ("Construction Materials", "2024-03-28"),
    "BERGEPAINT": ("Consumer Durables", "2024-09-30"),
    "MARICO": ("Fast Moving Consumer Goods", "2024-09-30"),
    "COLPAL": ("Fast Moving Consumer Goods", "2024-09-30"),
    "PGHH": ("Fast Moving Consumer Goods", "2024-03-28"),
    "MUTHOOTFIN": ("Financial Services", "2024-03-28"),
    "SBICARD": ("Financial Services", "2024-09-30"),
    "INDUSINDBK": ("Financial Services", "2025-09-30"),
    "INFRATEL": ("Telecommunication", "2020-11-30"),
    "INDUSTOWER": ("Telecommunication", "2023-09-29"),
    "ASHOKLEY": ("Automobile and Auto Components", "2020-09-25"),
    "MOTHERSON": ("Automobile and Auto Components", "2024-03-28"),
    "BHEL": ("Capital Goods", "2019-09-27"),
    "NMDC": ("Metals & Mining", "2023-03-31"),
    "SAIL": ("Metals & Mining", "2023-09-29"),
    "RPOWER": ("Power", "2018-09-28"),
    "RELINFRA": ("Power", "2018-09-28"),
    "TATAMOTORS": ("Automobile and Auto Components", "2026-12-31"),
    "LTIM": ("Information Technology", "2026-12-31"),
    "MPHASIS": ("Information Technology", "2023-09-29"),
    "NYKAA": ("Consumer Services", "2024-09-30"),
    "POLICYBZR": ("Financial Services", "2024-03-28"),
    "ZOMATO": ("Consumer Services", "2026-12-31"),
    "ETERNAL": ("Consumer Services", "2026-12-31"),
    "RAMCOCEM": ("Construction Materials", "2023-09-29"),
    "GUJGASLTD": ("Oil Gas & Consumable Fuels", "2023-09-29"),
    "ATGL": ("Oil Gas & Consumable Fuels", "2025-03-28"),
    "ABFRL": ("Consumer Services", "2023-09-29"),
}
FALLEN_EX_NIFTY_TICKERS: dict[str, str] = {k: v[0] for k, v in HISTORICAL_REMOVED_N100.items()}

# Fallen / demoted ex-Midcap 150 / Midcap 100 cohort for Midcap survivorship audits
FALLEN_EX_MIDCAP_EXTRA: dict[str, tuple[str, str]] = {
    "RELAXO": ("Consumer Durables", "2024-09-30"),
    "BATAINDIA": ("Consumer Durables", "2024-09-30"),
    "VIPIND": ("Consumer Durables", "2023-09-29"),
    "TTKPRESTIG": ("Consumer Durables", "2023-09-29"),
    "QUESS": ("Services", "2023-03-31"),
    "RBLBANK": ("Financial Services", "2022-09-30"),
    "GRANULES": ("Healthcare", "2022-09-30"),
    "LAOPALA": ("Consumer Durables", "2020-03-27"),
    "TRIDENT": ("Textiles", "2023-09-29"),
    "GRAPHITE": ("Capital Goods", "2021-03-31"),
    "HEG": ("Capital Goods", "2021-03-31"),
    "SUNTV": ("Media Entertainment & Publication", "2024-09-30"),
    "VGUARD": ("Consumer Durables", "2022-09-30"),
    "FINCABLES": ("Capital Goods", "2021-09-30"),
    "RAJESHEXPO": ("Consumer Durables", "2024-03-28"),
    "WHIRLPOOL": ("Consumer Durables", "2024-09-30"),
    "JUBLFOOD": ("Consumer Services", "2025-03-28"),
    "VAKRANGEE": ("Information Technology", "2019-03-29"),
    "SUZLON": ("Capital Goods", "2019-03-29"),
    "JETAIRWAYS": ("Services", "2019-06-28"),
    "PCJEWELLER": ("Consumer Durables", "2018-09-28"),
}


def calc_delivery_charges(buy_val: float, sell_val: float, sell_legs: int = 1) -> float:
    stt = 0.001 * buy_val + 0.001 * sell_val
    stamp = 0.00015 * buy_val
    exch = 0.0000297 * (buy_val + sell_val)
    sebi = 0.000001 * (buy_val + sell_val)
    ipft = 0.000001 * (buy_val + sell_val)
    gst = 0.18 * (exch + sebi + ipft)
    dp = 15.93 * sell_legs
    return stt + stamp + exch + sebi + ipft + gst + dp


@dataclass
class IndianTaxEngine:
    ltcg_exemption_inr: float = 0.0
    fy_stcg: dict[str, float] = field(default_factory=dict)
    fy_ltcg: dict[str, float] = field(default_factory=dict)
    cf_stcl: float = 0.0
    cf_ltcl: float = 0.0
    total_tax_paid: float = 0.0
    fy_ledger: list[dict[str, Any]] = field(default_factory=list)

    def record_gain(self, sell_dt: date, buy_dt: date, gain_inr: float) -> None:
        fy = fy_label(pd.Timestamp(sell_dt))
        if (sell_dt - buy_dt).days > 365:
            self.fy_ltcg[fy] = self.fy_ltcg.get(fy, 0.0) + gain_inr
        else:
            self.fy_stcg[fy] = self.fy_stcg.get(fy, 0.0) + gain_inr

    def settle_fy(self, fy: str) -> float:
        st = self.fy_stcg.get(fy, 0.0)
        lt = self.fy_ltcg.get(fy, 0.0)
        if st > 0 and self.cf_stcl > 0:
            used = min(st, self.cf_stcl)
            st -= used
            self.cf_stcl -= used
        if lt > 0 and self.cf_ltcl > 0:
            used = min(lt, self.cf_ltcl)
            lt -= used
            self.cf_ltcl -= used
        if lt > 0 and self.cf_stcl > 0:
            used = min(lt, self.cf_stcl)
            lt -= used
            self.cf_stcl -= used
        if st < 0 and lt > 0:
            offset = min(lt, -st)
            lt -= offset
            st += offset
        if st < 0:
            self.cf_stcl += -st
            st = 0.0
        if lt < 0:
            self.cf_ltcl += -lt
            lt = 0.0

        taxable_st = max(0.0, st)
        taxable_lt = max(0.0, lt - self.ltcg_exemption_inr)
        total_tax = 0.20 * taxable_st + 0.125 * taxable_lt
        self.total_tax_paid += total_tax
        self.fy_ledger.append({
            "fy": fy,
            "raw_stcg": self.fy_stcg.get(fy, 0.0),
            "raw_ltcg": self.fy_ltcg.get(fy, 0.0),
            "taxable_stcg": taxable_st,
            "taxable_ltcg": taxable_lt,
            "tax_paid": total_tax,
        })
        return total_tax


def fy_label(dt: pd.Timestamp) -> str:
    yr = dt.year
    return f"FY{yr}-{str(yr + 1)[-2:]}" if dt.month >= 4 else f"FY{yr - 1}-{str(yr)[-2:]}"


def calc_xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    if not cashflows:
        return 0.0
    t0 = min(d for d, _ in cashflows)
    yrs = np.array([(d - t0).days / 365.25 for d, _ in cashflows], dtype=float)
    amts = np.array([a for _, a in cashflows], dtype=float)
    if not (np.any(amts < 0) and np.any(amts > 0)):
        return 0.0
    lo, hi = -0.95, 5.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(amts / np.power(1.0 + mid, yrs)))
        if val > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * 100.0


def fetch_15y_cached(symbols: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    need: list[str] = []
    for sym in symbols:
        p = BT_15Y_DIR / f"{sym}.parquet"
        if p.exists():
            try:
                out[sym] = pd.read_parquet(p)
                continue
            except Exception:
                pass
        need.append(sym)
    for i in range(0, len(need), 25):
        chunk = need[i : i + 25]
        yf_syms = [f"{s}.NS" for s in chunk]
        try:
            raw = yf.download(yf_syms, period="15y", group_by="ticker", auto_adjust=False, actions=False, progress=False, threads=True)
        except Exception:
            raw = pd.DataFrame()
        for sym in chunk:
            yfs = f"{sym}.NS"
            sub = pd.DataFrame()
            if not raw.empty:
                if len(chunk) == 1 and not isinstance(raw.columns, pd.MultiIndex):
                    sub = raw
                elif isinstance(raw.columns, pd.MultiIndex) and yfs in raw.columns.get_level_values(0):
                    sub = raw[yfs]
            df = _normalize_ohlc_df(sub)
            if df.empty:
                try:
                    time.sleep(0.4)
                    single = yf.Ticker(yfs).history(period="15y", auto_adjust=False, actions=False)
                    df = _normalize_ohlc_df(single)
                except Exception:
                    df = pd.DataFrame()
            if not df.empty:
                df.to_parquet(BT_15Y_DIR / f"{sym}.parquet")
                out[sym] = df
    return out


def fetch_nifty_15y() -> pd.DataFrame:
    p = BT_15Y_DIR / "_NIFTY50.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = _normalize_ohlc_df(yf.Ticker("^NSEI").history(period="15y", auto_adjust=False, actions=False))
    if not df.empty:
        df.to_parquet(p)
    return df


def fetch_amfi_nav_cached(scheme_code: int) -> tuple[str, pd.Series]:
    p = BT_15Y_DIR / f"_amfi_{scheme_code}.parquet"
    if p.exists():
        df = pd.read_parquet(p)
        return str(scheme_code), df["nav"].sort_index()
    for _ in range(3):
        try:
            r = requests.get(f"https://api.mfapi.in/mf/{scheme_code}", timeout=30).json()
            name = r.get("meta", {}).get("scheme_name", str(scheme_code))
            df = pd.DataFrame(r["data"])
            df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
            df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
            ser = df.dropna().set_index("date")["nav"].sort_index()
            ser.to_frame("nav").to_parquet(p)
            return name, ser
        except Exception:
            time.sleep(1.5)
    raise RuntimeError(f"Failed AMFI NAV fetch for {scheme_code}")


def nav_on_or_after(nav: pd.Series, dt: pd.Timestamp) -> float:
    sub = nav[nav.index >= dt]
    return float(sub.iloc[0]) if not sub.empty else float(nav.iloc[-1])


def simulate_trade(
    wdf: pd.DataFrame,
    symbol: str,
    universe: str,
    touch_date: str,
    sl_px: float,
    closed_end_dt: pd.Timestamp,
    slip: float = 0.0015,
    capital: float = 100000.0,
    entry_mode: str = "FRI_CLOSE",
    step1_pct: float = HABIT_D_STEP1_PCT,
    trail_pct: float = HABIT_D_TRAIL_PCT,
) -> tuple[list[dict[str, Any]], str, float | None]:
    dt = pd.Timestamp(touch_date)
    if dt not in wdf.index or dt > closed_end_dt:
        return [], "MISSING", None
    pos = int(wdf.index.get_loc(dt))
    future = wdf.iloc[pos + 1 :]
    if "IsClosed" in future.columns:
        future = future[future["IsClosed"]]
    future = future[future.index <= closed_end_dt]
    if future.empty:
        return [], "NO_FUTURE", None

    if entry_mode == "MON_OPEN":
        raw_entry = float(future["Open"].iloc[0])
        if raw_entry <= 0 or np.isnan(raw_entry):
            return [], "MISSING", None
        buy_dt = future.index[0] - pd.Timedelta(days=4)  # Monday entry date for LTCG clock
        eval_bars = future
    else:
        raw_entry = float(wdf["Close"].iloc[pos])
        buy_dt = dt
        eval_bars = future

    entry = raw_entry * (1.0 + slip)
    sl_eff = sl_px if sl_px > 0 else raw_entry * 0.94

    half_booked = False
    peak_high = raw_entry
    legs: list[dict[str, Any]] = []
    worst_sl_pct: float | None = None
    trail_mult = 1.0 - float(trail_pct) / 100.0
    tp_mult = 1.0 + float(step1_pct) / 100.0

    for bar_dt, row in eval_bars.iterrows():
        h = float(row["High"])
        c = float(row["Close"])
        days_held = (bar_dt - buy_dt).days
        if not half_booked:
            if c < sl_eff:
                ex_px = c * (1.0 - slip)
                s_val = capital * (ex_px / entry)
                chg_var = calc_delivery_charges(capital, s_val, sell_legs=0)
                worst_sl_pct = ((ex_px / entry) - 1.0) * 100.0
                legs.append({
                    "symbol": symbol, "universe": universe, "buy_date": buy_dt, "sell_date": bar_dt,
                    "buy_val": capital, "sell_val": s_val, "net_ex_dp": (s_val - capital) - chg_var,
                    "dp": 15.93, "charges": chg_var + 15.93, "is_ltcg": days_held > 365, "reason": "SL", "entry_px": entry,
                })
                return legs, "SL_FIRST", worst_sl_pct
            if (h / entry - 1.0) * 100.0 >= float(step1_pct):
                half_booked = True
                peak_high = max(peak_high, h)
                s1_px = entry * tp_mult * (1.0 - slip)
                b1, s1 = capital * 0.5, capital * 0.5 * (s1_px / entry)
                chg1_var = calc_delivery_charges(b1, s1, sell_legs=0)
                legs.append({
                    "symbol": symbol, "universe": universe, "buy_date": buy_dt, "sell_date": bar_dt,
                    "buy_val": b1, "sell_val": s1, "net_ex_dp": (s1 - b1) - chg1_var,
                    "dp": 15.93, "charges": chg1_var + 15.93, "is_ltcg": days_held > 365, "reason": f"TP{int(round(step1_pct))}_HALF1", "entry_px": entry,
                })
            else:
                peak_high = max(peak_high, h)
        else:
            peak_high = max(peak_high, h)
            trail_stop = max(entry, peak_high * trail_mult)
            if c <= trail_stop:
                ex_px = c * (1.0 - slip)
                b2, s2 = capital * 0.5, capital * 0.5 * (ex_px / entry)
                chg2_var = calc_delivery_charges(b2, s2, sell_legs=0)
                legs.append({
                    "symbol": symbol, "universe": universe, "buy_date": buy_dt, "sell_date": bar_dt,
                    "buy_val": b2, "sell_val": s2, "net_ex_dp": (s2 - b2) - chg2_var,
                    "dp": 15.93, "charges": chg2_var + 15.93, "is_ltcg": days_held > 365, "reason": "TRAIL_HALF2", "entry_px": entry,
                })
                return legs, "TP12_FIRST", None

    end_c = float(eval_bars["Close"].iloc[-1]) * (1.0 - slip)
    end_bar = eval_bars.index[-1]
    days_held = (end_bar - buy_dt).days
    frac = 0.5 if half_booked else 1.0
    b_l, s_l = capital * frac, capital * frac * (end_c / entry)
    chg_l_var = calc_delivery_charges(b_l, s_l, sell_legs=0)
    legs.append({
        "symbol": symbol, "universe": universe, "buy_date": buy_dt, "sell_date": end_bar,
        "buy_val": b_l, "sell_val": s_l, "net_ex_dp": (s_l - b_l) - chg_l_var,
        "dp": 15.93, "charges": chg_l_var + 15.93, "is_ltcg": days_held > 365, "reason": "OPEN_MTM", "entry_px": entry,
    })
    return legs, ("TP12_FIRST" if half_booked else "OPEN"), None


def run_niftybees_portfolio(
    signals: pd.DataFrame,
    w_cache: dict[str, pd.DataFrame],
    nifty_w: pd.DataFrame,
    uti_s: pd.Series,
    ind_map: dict[str, str],
    anchor_start: pd.Timestamp,
    closed_end_dt: pd.Timestamp,
    annual_topup: float,
    etf_friction_per_side: float = 0.0012,
    divisor: float = float(POOL_DIVISOR),
    annual_tax_settlement: bool = True,
    mtm_pool_sizing: bool = True,
    ltcg_exemption_inr: float = 0.0,
    entry_mode: str = "FRI_CLOSE",
    step1_pct: float = HABIT_D_STEP1_PCT,
    trail_pct: float = HABIT_D_TRAIL_PCT,
) -> dict[str, Any]:
    cand_rows = []
    tp12_cnt = sl_cnt = tot = 0
    sl_losses: list[float] = []
    taken_sl_losses: list[float] = []
    for _, r in signals.iterrows():
        s = r["symbol"]
        if s not in w_cache:
            continue
        legs, out, sl_pct = simulate_trade(
            w_cache[s], s, r["universe"], r["touch_date"], float(r.get("invalidation_px") or 0),
            closed_end_dt, entry_mode=entry_mode, step1_pct=step1_pct, trail_pct=trail_pct,
        )
        if not legs:
            continue
        tot += 1
        if out == "TP12_FIRST":
            tp12_cnt += 1
        elif out == "SL_FIRST":
            sl_cnt += 1
            if sl_pct is not None:
                sl_losses.append(sl_pct)
        cand_rows.append({
            "touch_date": pd.Timestamp(r["touch_date"]),
            "symbol": s,
            "universe": r["universe"],
            "sector": _canonical_sector(ind_map.get(s, "")),
            "score": int(r.get("hist_score") or 75),
            "rvol": float(r.get("rvol_at_touch") or 1.0),
            "legs": legs,
            "is_tp12_win": out == "TP12_FIRST",
            "is_sl_loss": out == "SL_FIRST",
            "sl_pct": sl_pct,
        })

    topup_dates = [
        anchor_start + pd.Timedelta(days=365 * k)
        for k in range(1, 12)
        if annual_topup > 0 and anchor_start + pd.Timedelta(days=365 * k) < closed_end_dt - pd.Timedelta(days=30)
    ]

    n0 = nav_on_or_after(uti_s, anchor_start)
    lots: list[tuple[pd.Timestamp, float, float]] = [
        (anchor_start, n0 * (1.0 + etf_friction_per_side), (1000000.0 * (1.0 - etf_friction_per_side)) / n0)
    ]
    cashflows = [(anchor_start, -1000000.0)] + [(td, -annual_topup) for td in topup_dates]
    weekly_grid = nifty_w[(nifty_w.index >= anchor_start) & (nifty_w.index <= closed_end_dt)].index
    cbd: dict[pd.Timestamp, list[dict]] = {}
    for row in cand_rows:
        cbd.setdefault(row["touch_date"], []).append(row)

    open_pos: list[dict] = []
    realized_legs: list[dict] = []
    taken_logs: list[dict] = []
    tax_engine = IndianTaxEngine(ltcg_exemption_inr=ltcg_exemption_inr)
    tax_debt = 0.0
    current_fy = fy_label(weekly_grid[0])
    taken = taken_tp12 = taken_sl = topup_i = 0
    processed: set[pd.Timestamp] = set()

    def buy_nifty(amt: float, dt: pd.Timestamp) -> None:
        if amt <= 0:
            return
        px = nav_on_or_after(uti_s, dt)
        lots.append((dt, px * (1.0 + etf_friction_per_side), (amt * (1.0 - etf_friction_per_side)) / px))

    def sell_nifty(need: float, dt: pd.Timestamp) -> float:
        px = nav_on_or_after(uti_s, dt)
        eff = px * (1.0 - etf_friction_per_side)
        new_lots = []
        drawn = 0.0
        for bd, bp, u in lots:
            if need <= 1e-6:
                new_lots.append((bd, bp, u))
                continue
            lv = u * eff
            if lv <= need:
                need -= lv
                drawn += lv
                gain = lv - u * bp
                tax_engine.record_gain(dt.date(), bd.date(), gain)
                realized_legs.append({"sell_date": dt, "net_pre_tax": gain, "is_ltcg": (dt - bd).days > 365})
            else:
                su = need / eff
                gain = need - su * bp
                tax_engine.record_gain(dt.date(), bd.date(), gain)
                realized_legs.append({"sell_date": dt, "net_pre_tax": gain, "is_ltcg": (dt - bd).days > 365})
                new_lots.append((bd, bp, u - su))
                drawn += need
                need = 0.0
        lots[:] = new_lots
        return drawn

    def stock_mtm_value(dt: pd.Timestamp) -> float:
        total = 0.0
        for p in open_pos:
            wdf_s = w_cache[p["s"]]
            prior_c = wdf_s.loc[:dt, "Close"].dropna()
            cur_c = float(prior_c.iloc[-1]) if not prior_c.empty else float(p["lp"][0]["entry_px"])
            for lg in p["lp"]:
                total += ((lg["buy_val"] * lg["_sc"]) / lg["entry_px"]) * cur_c
        return total

    def _pay_tax_debt(dt: pd.Timestamp) -> None:
        nonlocal tax_debt
        if tax_debt > 1e-6:
            drawn_t = sell_nifty(tax_debt, dt)
            tax_debt = max(0.0, tax_debt - drawn_t)

    for cur in weekly_grid:
        wk_fy = fy_label(cur)
        if annual_tax_settlement and wk_fy != current_fy:
            tax_due = tax_engine.settle_fy(current_fy)
            if tax_due > 0:
                tax_debt += tax_due
                _pay_tax_debt(cur)
            current_fy = wk_fy

        while topup_i < len(topup_dates) and topup_dates[topup_i] <= cur:
            buy_nifty(annual_topup, cur)
            topup_i += 1
        _pay_tax_debt(cur)
        nop = []
        for p in open_pos:
            rem = []
            for lg in p["lp"]:
                if lg["sell_date"] <= cur:
                    sc = lg["_sc"]
                    leg_net = lg["net_ex_dp"] * sc - lg["dp"]
                    buy_nifty(lg["buy_val"] * sc + leg_net, cur)
                    tax_engine.record_gain(lg["sell_date"].date(), lg["buy_date"].date(), leg_net)
                    realized_legs.append({"sell_date": lg["sell_date"], "net_pre_tax": leg_net, "is_ltcg": lg["is_ltcg"]})
                    taken_logs.append({
                        "symbol": p["s"], "universe": p["u"], "leg": lg["reason"],
                        "buy_date": lg["buy_date"].strftime("%Y-%m-%d"), "sell_date": lg["sell_date"].strftime("%Y-%m-%d"),
                        "buy_inr": round(lg["buy_val"] * sc, 2), "net_pnl_inr": round(leg_net, 2),
                        "is_ltcg": lg["is_ltcg"],
                    })
                else:
                    rem.append(lg)
            if rem:
                p["lp"] = rem
                nop.append(p)
        open_pos = nop
        _pay_tax_debt(cur)

        due = []
        for k in sorted(cbd):
            if k <= cur and k not in processed:
                due.extend(cbd[k])
                processed.add(k)
        if due:
            rem_c = list(due)
            while rem_c:
                hs = {p["s"] for p in open_pos}
                hsec = {p["sec"] for p in open_pos if p["sec"]}
                rem_c.sort(
                    key=lambda c: (0 if c["symbol"] in hs else 1, 0 if (c["sector"] and c["sector"] in hsec) else 1, c["score"], 1 if c["universe"] == "NIFTY 50" else 0, c["rvol"]),
                    reverse=True,
                )
                c = rem_c.pop(0)
                if c["symbol"] in hs:
                    continue
                px = nav_on_or_after(uti_s, cur)
                nv = sum(u * px for _, _, u in lots) * (1.0 - etf_friction_per_side)
                if mtm_pool_sizing:
                    ov = stock_mtm_value(cur)
                else:
                    ov = sum(lg["buy_val"] * lg["_sc"] for p in open_pos for lg in p["lp"])
                tsz = round((nv + ov) / divisor, -3)
                ts = tsz if nv >= tsz else (round(nv, -3) if nv >= tsz * 0.40 else 0.0)
                if ts <= 0:
                    continue
                dr = sell_nifty(ts, cur)
                if dr <= 0:
                    continue
                taken += 1
                if c["is_tp12_win"]:
                    taken_tp12 += 1
                elif c["is_sl_loss"]:
                    taken_sl += 1
                    if c.get("sl_pct") is not None:
                        taken_sl_losses.append(float(c["sl_pct"]))
                sc = dr / 100000.0
                open_pos.append({"s": c["symbol"], "u": c["universe"], "sec": c["sector"], "lp": [{**lg, "_sc": sc} for lg in c["legs"]]})

    for p in open_pos:
        for lg in p["lp"]:
            sc = lg["_sc"]
            leg_net = lg["net_ex_dp"] * sc - lg["dp"]
            buy_nifty(lg["buy_val"] * sc + leg_net, closed_end_dt)
            tax_engine.record_gain(closed_end_dt.date(), lg["buy_date"].date(), leg_net)
            realized_legs.append({"sell_date": closed_end_dt, "net_pre_tax": leg_net, "is_ltcg": lg["is_ltcg"]})
            taken_logs.append({
                "symbol": p["s"], "universe": p["u"], "leg": lg["reason"],
                "buy_date": lg["buy_date"].strftime("%Y-%m-%d"), "sell_date": closed_end_dt.strftime("%Y-%m-%d"),
                "buy_inr": round(lg["buy_val"] * sc, 2), "net_pnl_inr": round(leg_net, 2),
                "is_ltcg": lg["is_ltcg"],
            })

    epx = nav_on_or_after(uti_s, closed_end_dt)
    fpre = 0.0
    for bd, bp, u in lots:
        val = u * epx
        fpre += val
        tax_engine.record_gain(closed_end_dt.date(), bd.date(), val - u * bp)
        realized_legs.append({"sell_date": closed_end_dt, "net_pre_tax": val - u * bp, "is_ltcg": (closed_end_dt - bd).days > 365})

    if annual_tax_settlement:
        final_tax = tax_engine.settle_fy(current_fy)
        tax_debt += final_tax
        fpost = fpre - tax_debt
        total_tax = tax_engine.total_tax_paid
        tax_debt = 0.0
    else:
        rdf = pd.DataFrame(realized_legs)
        rdf["fy"] = rdf["sell_date"].apply(fy_label)
        cs = cl = tax = 0.0
        for _, g in rdf.groupby("fy", sort=True):
            sn = g[~g["is_ltcg"]]["net_pre_tax"].sum() - cs
            cs = -sn if sn < 0 else 0.0
            st = max(0.0, sn)
            ln = g[g["is_ltcg"]]["net_pre_tax"].sum() - cl
            cl = -ln if ln < 0 else 0.0
            lt = max(0.0, ln)
            tax += 0.20 * st + 0.125 * lt
        fpost = fpre - tax
        total_tax = tax

    cashflows.append((closed_end_dt, fpost))
    return {
        "n": tot,
        "taken": taken,
        "tp12_pct": tp12_cnt / max(tot, 1) * 100.0,
        "taken_tp12_pct": taken_tp12 / max(taken, 1) * 100.0,
        "sl_pct": sl_cnt / max(tot, 1) * 100.0,
        "worst_sl_pct": min(sl_losses) if sl_losses else 0.0,
        "worst_taken_sl_pct": min(taken_sl_losses) if taken_sl_losses else 0.0,
        "final_post": fpost,
        "total_tax": total_tax,
        "xirr_pct": calc_xirr(cashflows),
        "trade_log": pd.DataFrame(taken_logs),
        "fy_ledger": pd.DataFrame(tax_engine.fy_ledger),
    }


def _load_pit_overrides(pit_csv: str | None) -> dict[str, dict[str, Any]]:
    overrides: dict[str, dict[str, Any]] = {}
    if pit_csv and Path(pit_csv).exists():
        pit_df = pd.read_csv(pit_csv)
        for _, r in pit_df.iterrows():
            sym = str(r["symbol"]).strip().upper()
            au_raw = r.get("active_until")
            au = pd.Timestamp(str(au_raw)) if pd.notna(au_raw) and str(au_raw).strip() else None
            overrides[sym] = {
                "universe": str(r.get("universe", "NIFTY NEXT 50")),
                "sector": str(r.get("sector", "")),
                "active_until": au,
            }
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Year Active Portfolio, ETF Rotation & Survivorship Backtest")
    parser.add_argument("--universe", choices=["N50_NEXT50", "MIDCAP150"], default="N50_NEXT50", help="Locked playbook to backtest")
    parser.add_argument("--pit-csv", type=str, default=None, help="Optional CSV with columns symbol,universe,sector,active_until")
    parser.add_argument("--ltcg-exemption", type=float, default=0.0, help="Annual LTCG exemption in INR (default 0 conservative)")
    parser.add_argument("--export-csv", action="store_true", help="Export summary, trade log, and FY tax ledger CSVs")
    args = parser.parse_args()

    is_midcap = args.universe == "MIDCAP150"
    if is_midcap:
        prof = get_strategy_profile("NIFTY MIDCAP 150")
        u150, _ = get_index_constituents("NIFTY MIDCAP 150", False)
        uni_map = {"NIFTY MIDCAP 150": u150["symbol"].tolist()}
        cur_set = set(uni_map["NIFTY MIDCAP 150"])
        fallen_dict = {**HISTORICAL_REMOVED_N100, **FALLEN_EX_MIDCAP_EXTRA}
    else:
        prof = get_strategy_profile("NIFTY 50 + NIFTY NEXT 50 (Combined)")
        u50, _ = get_index_constituents("NIFTY 50", False)
        unx, _ = get_index_constituents("NIFTY NEXT 50", False)
        uni_map = {"NIFTY 50": u50["symbol"].tolist(), "NIFTY NEXT 50": unx["symbol"].tolist()}
        cur_set = set(uni_map["NIFTY 50"]) | set(uni_map["NIFTY NEXT 50"])
        fallen_dict = HISTORICAL_REMOVED_N100

    zone_pct_bt = float(prof["zone_pct"])
    min_swing_bt = float(prof["min_swing_pct"])
    step1_bt = float(prof["step1_pct"])
    trail_bt = float(prof["trail_pct"])
    div_bt = float(prof["pool_divisor"])

    pit_overrides = _load_pit_overrides(args.pit_csv)
    extra_sector_map: dict[str, str] = {}
    active_until_map: dict[str, pd.Timestamp | None] = {}
    extra_fallen_syms: list[str] = []

    if pit_overrides:
        for sym, info in pit_overrides.items():
            if sym not in cur_set:
                extra_fallen_syms.append(sym)
                extra_sector_map[sym] = info["sector"]
                active_until_map[sym] = info["active_until"]
    else:
        for sym, (sector_nm, until_str) in fallen_dict.items():
            if sym not in cur_set:
                extra_fallen_syms.append(sym)
                extra_sector_map[sym] = sector_nm
                active_until_map[sym] = pd.Timestamp(until_str)

    all_syms = sorted(cur_set | set(extra_fallen_syms))
    ohlc = fetch_15y_cached(all_syms)
    nw_raw, nl, np_ = build_weekly_bars(fetch_nifty_15y())
    nw_enr, _ = enrich_weekly_indicators(nw_raw, nl, np_, prefer_turnover_for_rvol=True)
    closed_nw = nw_enr[nw_enr["IsClosed"]]
    closed_end_dt = pd.Timestamp(closed_nw.index[-1])
    anchor_start = closed_end_dt - pd.DateOffset(years=10)
    _, uti_s = fetch_amfi_nav_cached(120716)
    _, ppfas_s = fetch_amfi_nav_cached(122639)
    _, hdfc_s = fetch_amfi_nav_cached(118955)
    mid150_s = fetch_amfi_nav_cached(147622)[1] if is_midcap else None
    hdfc_mid_s = fetch_amfi_nav_cached(118989)[1] if is_midcap else None
    nippon_mid_s = fetch_amfi_nav_cached(118668)[1] if is_midcap else None
    edel_mid_s = fetch_amfi_nav_cached(140228)[1] if is_midcap else None

    w_cache: dict[str, pd.DataFrame] = {}
    meta_map: dict[str, dict] = {}
    for sym, d in ohlc.items():
        if d.empty:
            continue
        w, il, pc = build_weekly_bars(d)
        if len(w) >= 50:
            enr, m = enrich_weekly_indicators(w, il, pc, prefer_turnover_for_rvol=False)
            w_cache[sym] = enr
            meta_map[sym] = m

    def build_signals(extra_fallen: bool = False, enforce_active_until: bool = True) -> pd.DataFrame:
        rows = []
        target_map = dict(uni_map)
        if extra_fallen:
            target_map["EX_INDEX_FALLEN"] = list(extra_fallen_syms)
        for uni_nm, syms in target_map.items():
            for sym in syms:
                if sym not in w_cache:
                    continue
                enr = w_cache[sym]
                m = meta_map[sym]
                elig = m.get("eligible_emas", [])
                for p in elig:
                    eps = find_touch_episodes(enr, ema_period=p, zone_pct=zone_pct_bt, min_swing_away_pct=min_swing_bt)["completed_episodes"]
                    scored = score_historical_episodes(
                        sym, enr, eps, m["has_volume"], elig, zone_pct=zone_pct_bt, nifty_weekly=nw_enr,
                        universe_name=(("NIFTY MIDCAP 150" if is_midcap else "NIFTY NEXT 50") if uni_nm == "EX_INDEX_FALLEN" else uni_nm),
                    )
                    for r in scored:
                        r["universe"] = uni_nm
                        rows.append(r)
        df = pd.DataFrame(rows)
        df["dt"] = pd.to_datetime(df["touch_date"])
        df = df[(df["dt"] >= anchor_start) & (df["dt"] <= closed_end_dt)].copy().sort_values("dt")
        if enforce_active_until:
            df = df[df.apply(lambda r: active_until_map.get(r["symbol"]) is None or r["dt"] <= active_until_map[r["symbol"]], axis=1)].copy()
        mask = df.apply(
            lambda r: is_sniper_setup_fields(
                ema_stack=r["ema_stack"], ema_period=r["ema_period"], ema_slope_pct=r["ema_slope_pct"],
                close_pos=r["close_pos"], is_green=r["is_green_candle"], rs_label=r["rs_label"], rsi_14=r["rsi_at_touch"],
            ) and (pd.isna(r["rsi_at_touch"]) or float(r["rsi_at_touch"]) <= 60.0),
            axis=1,
        )
        return df[mask].copy().reset_index(drop=True)

    ind_map = {**_build_symbol_industry_map(), **extra_sector_map}
    sn_clean = build_signals(extra_fallen=False, enforce_active_until=False)
    sn_surv_cutoff = build_signals(extra_fallen=True, enforce_active_until=True)
    fallen_only = sn_surv_cutoff[sn_surv_cutoff["universe"] == "EX_INDEX_FALLEN"]

    print(f"=== PLAYBOOK: {prof['label']} (±{zone_pct_bt}% / >={min_swing_bt}% / Pool/{int(div_bt)} / +{step1_bt}% / -{trail_bt}% / Idle={prof['idle_vehicle']}) ===")
    print(f"=== CLOSED-BAR 10.0-YR WINDOW: {anchor_start.date()} -> {closed_end_dt.date()} ===")
    print(f"1. Current signals: n={len(sn_clean)} ({len(sn_clean)/10:.1f}/yr)")
    print(f"2. Fallen/Removed ex-index cohort (with active_until cutoffs, {len(extra_fallen_syms)} tracked): n={len(fallen_only)}")
    for _, fr in fallen_only.iterrows():
        _, f_out, f_sl = simulate_trade(w_cache[fr["symbol"]], fr["symbol"], fr["universe"], fr["touch_date"], float(fr.get("invalidation_px") or 0), closed_end_dt, step1_pct=step1_bt, trail_pct=trail_bt)
        au = active_until_map.get(fr["symbol"])
        au_lbl = au.date().isoformat() if au is not None else "Active"
        print(f"   - {fr['touch_date']} {fr['symbol']:12s} (Exit<= {au_lbl}) | MFE={fr['mfe_pct']:+5.1f}% MAE={fr['mae_pct']:+5.1f}% | Outcome={f_out} (SL={f_sl})")

    runs = [
        ("CLEAN (Old: Cost-Basis + End-Tax)", sn_clean, False, False, "FRI_CLOSE"),
        ("CLEAN (Upgraded: MTM + Apr Tax, Fri Close)", sn_clean, True, True, "FRI_CLOSE"),
        ("CLEAN (Stress Test B: MTM + Apr Tax, Mon Open)", sn_clean, True, True, "MON_OPEN"),
        ("SURVIVORSHIP-AWARE (Cutoffs + MTM + Apr Tax, Fri Close)", sn_surv_cutoff, True, True, "FRI_CLOSE"),
        ("SURVIVORSHIP-AWARE (Stress Test B: Mon Open)", sn_surv_cutoff, True, True, "MON_OPEN"),
    ]
    export_res = None
    summary_rows: list[dict[str, Any]] = []
    for cohort_lbl, sig_df, ann_tx, mtm_sz, emode in runs:
        r_nav_x = run_niftybees_portfolio(sig_df, w_cache, nw_enr, uti_s, ind_map, anchor_start, closed_end_dt, 1e6, etf_friction_per_side=0.0, divisor=div_bt, annual_tax_settlement=ann_tx, mtm_pool_sizing=mtm_sz, ltcg_exemption_inr=args.ltcg_exemption, entry_mode=emode, step1_pct=step1_bt, trail_pct=trail_bt)
        r_nav_c = run_niftybees_portfolio(sig_df, w_cache, nw_enr, uti_s, ind_map, anchor_start, closed_end_dt, 0.0, etf_friction_per_side=0.0, divisor=div_bt, annual_tax_settlement=ann_tx, mtm_pool_sizing=mtm_sz, ltcg_exemption_inr=args.ltcg_exemption, entry_mode=emode, step1_pct=step1_bt, trail_pct=trail_bt)
        r_fr_x = run_niftybees_portfolio(sig_df, w_cache, nw_enr, uti_s, ind_map, anchor_start, closed_end_dt, 1e6, etf_friction_per_side=0.0012, divisor=div_bt, annual_tax_settlement=ann_tx, mtm_pool_sizing=mtm_sz, ltcg_exemption_inr=args.ltcg_exemption, entry_mode=emode, step1_pct=step1_bt, trail_pct=trail_bt)
        r_fr_c = run_niftybees_portfolio(sig_df, w_cache, nw_enr, uti_s, ind_map, anchor_start, closed_end_dt, 0.0, etf_friction_per_side=0.0012, divisor=div_bt, annual_tax_settlement=ann_tx, mtm_pool_sizing=mtm_sz, ltcg_exemption_inr=args.ltcg_exemption, entry_mode=emode, step1_pct=step1_bt, trail_pct=trail_bt)
        if cohort_lbl.startswith("CLEAN (Upgraded"):
            export_res = r_fr_x
        summary_rows.append({
            "Scenario": cohort_lbl,
            "Taken": r_fr_x["taken"],
            "Taken_HitTarget_Pct": round(r_fr_x["taken_tp12_pct"], 1),
            "XIRR_NAV_Pct": round(r_nav_x["xirr_pct"], 2),
            "XIRR_ETF024_Pct": round(r_fr_x["xirr_pct"], 2),
            "CAGR_ETF024_Pct": round(r_fr_c["xirr_pct"], 2),
            "Final_PostTax_ETF024_INR": round(r_fr_x["final_post"], 0),
        })
        print(
            f"\n[{cohort_lbl}] Signals={r_nav_x['n']} ({r_nav_x['n']/10:.1f}/yr) | "
            f"Taken={r_nav_x['taken']} ({r_nav_x['taken']/10:.1f}/yr) | "
            f"Signal Hit+{step1_bt:.0f}%={r_nav_x['tp12_pct']:.1f}% | Taken Hit+{step1_bt:.0f}%={r_nav_x['taken_tp12_pct']:.1f}% | "
            f"Worst Exec SL={r_nav_x['worst_taken_sl_pct']:.1f}% (All Sig={r_nav_x['worst_sl_pct']:.1f}%)"
        )
        print(f"  NAV Rotation:      XIRR={r_nav_x['xirr_pct']:.2f}% (Rs {r_nav_x['final_post']:,.0f}, Tax Rs {r_nav_x['total_tax']:,.0f}) | CAGR={r_nav_c['xirr_pct']:.2f}% (Rs {r_nav_c['final_post']:,.0f})")
        print(f"  +0.24% ETF STT/Slp: XIRR={r_fr_x['xirr_pct']:.2f}% (Rs {r_fr_x['final_post']:,.0f}, Tax Rs {r_fr_x['total_tax']:,.0f}) | CAGR={r_fr_c['xirr_pct']:.2f}% (Rs {r_fr_c['final_post']:,.0f})")

    def _print_benchmarks(bm_items: list[tuple[str, pd.Series | None]], win_start: pd.Timestamp, header: str) -> None:
        print(f"\n=== {header} ({win_start.date()} -> {closed_end_dt.date()}) ===")
        for nm, ser in bm_items:
            if ser is None:
                continue
            res_rows = []
            for ann in (1e6, 0.0):
                dates = [win_start] + ([win_start + pd.Timedelta(days=365 * k) for k in range(1, 12) if win_start + pd.Timedelta(days=365 * k) < closed_end_dt - pd.Timedelta(days=30)] if ann > 0 else [])
                epx = nav_on_or_after(ser, closed_end_dt)
                cfs = []
                fp = st_g = lt_g = 0.0
                for i, d in enumerate(dates):
                    amt = 1e6 if i == 0 else ann
                    p0 = nav_on_or_after(ser, d)
                    v_e = amt * (epx / p0)
                    g = v_e - amt
                    if (closed_end_dt - d).days > 365:
                        lt_g += g
                    else:
                        st_g += g
                    fp += v_e
                    cfs.append((d, -amt))
                tx = max(0.0, st_g) * 0.20 + max(0.0, lt_g - args.ltcg_exemption) * 0.125
                cfs.append((closed_end_dt, fp - tx))
                res_rows.append((calc_xirr(cfs), fp - tx))
            print(f"  {nm:32s}: XIRR={res_rows[0][0]:.2f}% (Rs {res_rows[0][1]:,.0f}) | CAGR={res_rows[1][0]:.2f}% (Rs {res_rows[1][1]:,.0f})")

    if is_midcap and mid150_s is not None:
        s7 = pd.Timestamp("2019-09-13")
        sn7_clean = sn_clean[sn_clean["dt"] >= s7].copy()
        sn7_surv = sn_surv_cutoff[sn_surv_cutoff["dt"] >= s7].copy()
        r7_c = run_niftybees_portfolio(sn7_clean, w_cache, nw_enr, mid150_s, ind_map, s7, closed_end_dt, 1e6, etf_friction_per_side=0.0012, divisor=div_bt, annual_tax_settlement=True, mtm_pool_sizing=True, ltcg_exemption_inr=args.ltcg_exemption, entry_mode="FRI_CLOSE", step1_pct=step1_bt, trail_pct=trail_bt)
        r7_s = run_niftybees_portfolio(sn7_surv, w_cache, nw_enr, mid150_s, ind_map, s7, closed_end_dt, 1e6, etf_friction_per_side=0.0012, divisor=div_bt, annual_tax_settlement=True, mtm_pool_sizing=True, ltcg_exemption_inr=args.ltcg_exemption, entry_mode="MON_OPEN", step1_pct=step1_bt, trail_pct=trail_bt)
        print(f"\n=== EXACT MID150BEES WINDOW ({s7.date()} -> {closed_end_dt.date()}) ===")
        print(f"  Clean (Fri + 0.24% MID150):         Taken={r7_c['taken']} | Hit+{step1_bt:.0f}%={r7_c['taken_tp12_pct']:.1f}% | Worst Exec SL={r7_c['worst_taken_sl_pct']:.1f}% | XIRR={r7_c['xirr_pct']:.2f}% (Rs {r7_c['final_post']:,.0f})")
        print(f"  Survivorship (Mon + 0.24% MID150):  Taken={r7_s['taken']} | Hit+{step1_bt:.0f}%={r7_s['taken_tp12_pct']:.1f}% | Worst Exec SL={r7_s['worst_taken_sl_pct']:.1f}% | XIRR={r7_s['xirr_pct']:.2f}% (Rs {r7_s['final_post']:,.0f})")
        _print_benchmarks(
            [("Motilal Midcap 150 Direct", mid150_s), ("HDFC Mid Cap Direct", hdfc_mid_s), ("Nippon India Growth Direct", nippon_mid_s), ("Edelweiss Mid Cap Direct", edel_mid_s), ("UTI Nifty 50 Direct (TRI)", uti_s)],
            s7,
            "7.26Y BENCHMARKS (SAME EXACT MID150BEES WINDOW)",
        )

    bm_list = (
        [("UTI Nifty 50 Direct (TRI)", uti_s), ("HDFC Mid Cap Direct", hdfc_mid_s), ("Nippon India Growth Direct", nippon_mid_s), ("Edelweiss Mid Cap Direct", edel_mid_s)]
        if is_midcap
        else [("UTI Nifty 50 Direct (TRI)", uti_s), ("Parag Parikh Flexi Cap Direct", ppfas_s), ("HDFC Flexi Cap Direct", hdfc_s)]
    )
    _print_benchmarks(bm_list, anchor_start, "10.0Y BENCHMARKS (EXACT SAME CLOSED-BAR WINDOW)")

    if args.export_csv and export_res is not None:
        pd.DataFrame(summary_rows).to_csv("bt_summary_comparison.csv", index=False)
        export_res["trade_log"].to_csv("bt_trade_log.csv", index=False)
        export_res["fy_ledger"].to_csv("bt_fy_tax_ledger.csv", index=False)
        print("\nExported: bt_summary_comparison.csv, bt_trade_log.csv, bt_fy_tax_ledger.csv")


if __name__ == "__main__":
    main()
