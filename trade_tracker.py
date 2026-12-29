"""Local Habit D (50% @ +12%, Trail -15% Peak) trade storage, NIFTYBEES Pool/4 slot allocator, and evaluator."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from cloud_sync import is_github_sync_enabled, push_json_to_github
from config import (
    DEFAULT_SNIPER_POOL_INR,
    HABIT_D_STEP1_PCT,
    HABIT_D_TRAIL_PCT,
    IDLE_PARK_VEHICLE,
    INDUSTRY_TO_SECTOR_INDEX,
    POOL_DIVISOR,
    PORTFOLIO_CONFIG_FILE,
    STRATEGY_PROFILES,
    TRADES_FILE,
    get_strategy_profile,
)
from data_manager import build_weekly_bars, fetch_index_ohlc, fetch_stock_ohlc, get_index_constituents


class TradesFileCorruptedError(RuntimeError):
    """Raised when my_trades.json exists but cannot be parsed cleanly (blocks destructive overwrites)."""


class PortfolioConfigCorruptedError(RuntimeError):
    """Raised when portfolio_config.json exists but cannot be parsed cleanly (blocks destructive overwrites)."""


def _load_raw_portfolio_config(path: Path = PORTFOLIO_CONFIG_FILE) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw_text = path.read_text(encoding="utf-8")
    except Exception as exc:
        raise PortfolioConfigCorruptedError(f"{path.name} could not be read ({exc}).") from exc
    if not raw_text.strip():
        raise PortfolioConfigCorruptedError(f"{path.name} exists but is empty/truncated. Refusing to overwrite pool budget.")
    try:
        data = json.loads(raw_text)
    except Exception as exc:
        raise PortfolioConfigCorruptedError(f"{path.name} contains invalid JSON ({exc}). Fix or restore from GitHub before saving.") from exc
    if not isinstance(data, dict):
        raise PortfolioConfigCorruptedError(f"{path.name} must contain a JSON object, got {type(data).__name__}.")
    return data


def _safe_float(val: Any, default: float) -> float:
    try:
        out = float(val)
        return out if pd.notna(out) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _parse_trade_ts(raw: Any) -> pd.Timestamp | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        ts = pd.Timestamp(raw)
        return None if pd.isna(ts) else ts
    except Exception:
        return None


def validate_trade_record(trade: Any) -> tuple[bool, str]:
    """Validate required fields on a single trade dict; returns (is_valid, reason)."""
    if not isinstance(trade, dict):
        return False, f"trade entry is {type(trade).__name__}, expected dict"
    sym = str(trade.get("symbol") or "").strip()
    if not sym:
        return False, "missing 'symbol'"
    raw_px = trade.get("buy_price")
    try:
        buy_px = float(raw_px)
    except (TypeError, ValueError):
        return False, "missing or invalid 'buy_price'"
    if not pd.notna(buy_px) or buy_px <= 0:
        return False, f"invalid 'buy_price' ({raw_px!r})"
    buy_ts = _parse_trade_ts(trade.get("buy_date"))
    if buy_ts is None:
        return False, f"missing or invalid 'buy_date' ({trade.get('buy_date')!r})"
    raw_sl = trade.get("initial_sl")
    if raw_sl is not None:
        try:
            sl_val = float(raw_sl)
            if not pd.notna(sl_val) or sl_val < 0:
                return False, f"invalid 'initial_sl' ({raw_sl!r})"
        except (TypeError, ValueError):
            return False, f"invalid 'initial_sl' ({raw_sl!r})"
    if trade.get("status") == "CLOSED" and trade.get("exit_date") not in (None, ""):
        if _parse_trade_ts(trade.get("exit_date")) is None:
            return False, f"invalid 'exit_date' ({trade.get('exit_date')!r})"
    if trade.get("half_booked") and trade.get("half_booked_date") not in (None, ""):
        if _parse_trade_ts(trade.get("half_booked_date")) is None:
            return False, f"invalid 'half_booked_date' ({trade.get('half_booked_date')!r})"
    return True, ""


def load_portfolio_budget(
    path: Path = PORTFOLIO_CONFIG_FILE,
    playbook_key: str = "LARGE_NEXT50",
) -> dict[str, Any]:
    prof = STRATEGY_PROFILES.get(playbook_key, STRATEGY_PROFILES["LARGE_NEXT50"])
    default_pool = float(DEFAULT_SNIPER_POOL_INR)
    default_div = int(prof["pool_divisor"])
    defaults = {
        "total_pool_inr": default_pool,
        "pool_divisor": default_div,
        "idle_vehicle": str(prof["idle_vehicle"]),
        "playbook_key": str(prof["key"]),
    }
    if not path.exists():
        return defaults
    try:
        data = _load_raw_portfolio_config(path)
        profiles = data.get("profiles")
        if isinstance(profiles, dict) and playbook_key in profiles and isinstance(profiles[playbook_key], dict):
            defaults.update(profiles[playbook_key])
        elif playbook_key == "LARGE_NEXT50":
            for k in ("total_pool_inr", "pool_divisor"):
                if k in data:
                    defaults[k] = data[k]
    except Exception:
        pass
    defaults["total_pool_inr"] = max(10000.0, _safe_float(defaults.get("total_pool_inr"), default_pool))
    defaults["pool_divisor"] = max(1, _safe_int(defaults.get("pool_divisor"), default_div))
    return defaults


def save_portfolio_budget(
    total_pool_inr: float,
    pool_divisor: int | None = None,
    playbook_key: str = "LARGE_NEXT50",
    path: Path = PORTFOLIO_CONFIG_FILE,
) -> None:
    prof = STRATEGY_PROFILES.get(playbook_key, STRATEGY_PROFILES["LARGE_NEXT50"])
    div = int(pool_divisor if pool_divisor is not None else prof["pool_divisor"])
    existing = _load_raw_portfolio_config(path) if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    now_iso = _utc_now_iso()
    profiles = existing.get("profiles") if isinstance(existing.get("profiles"), dict) else {}
    profiles[playbook_key] = {
        "total_pool_inr": round(float(total_pool_inr), 0),
        "pool_divisor": div,
        "idle_vehicle": str(prof["idle_vehicle"]),
        "updated_at": now_iso,
    }
    existing["profiles"] = profiles
    existing["updated_at"] = now_iso
    if playbook_key == "LARGE_NEXT50":
        existing["total_pool_inr"] = round(float(total_pool_inr), 0)
        existing["pool_divisor"] = div
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    tmp_path.replace(path)
    if path.resolve() == PORTFOLIO_CONFIG_FILE.resolve() and is_github_sync_enabled():
        push_json_to_github("data/portfolio_config.json", existing, commit_msg=f"Update {playbook_key} pool budget")


def _build_symbol_industry_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for uni in ("NIFTY 50", "NIFTY NEXT 50", "NIFTY 500"):
        try:
            cdf, _ = get_index_constituents(uni, force_refresh=False)
            if not cdf.empty and "industry" in cdf.columns:
                for _, row in cdf.iterrows():
                    sym = str(row.get("symbol", "")).strip().upper()
                    ind = str(row.get("industry", "")).strip()
                    if sym and ind and sym not in mapping:
                        mapping[sym] = ind
        except Exception:
            continue
    return mapping


def _canonical_sector(industry: str) -> str:
    ind = (industry or "").strip()
    if not ind:
        return ""
    return INDUSTRY_TO_SECTOR_INDEX.get(ind, ind)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_raw_trades(path: Path = TRADES_FILE) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        raw_text = path.read_text(encoding="utf-8")
    except Exception as exc:
        raise TradesFileCorruptedError(f"{path.name} could not be read ({exc}). Fix or restore from GitHub before saving.") from exc
    if not raw_text.strip():
        raise TradesFileCorruptedError(f"{path.name} exists but is empty/truncated. Refusing to overwrite trade history.")
    try:
        data = json.loads(raw_text)
    except Exception as exc:
        raise TradesFileCorruptedError(f"{path.name} contains invalid JSON ({exc}). Fix or restore from GitHub before saving.") from exc
    if not isinstance(data, list):
        raise TradesFileCorruptedError(f"{path.name} must contain a JSON list, got {type(data).__name__}.")
    return data


def load_trades(path: Path = TRADES_FILE, include_deleted: bool = False) -> list[dict[str, Any]]:
    data = _load_raw_trades(path)
    if include_deleted:
        return data
    return [t for t in data if not (isinstance(t, dict) and t.get("deleted"))]


def save_trades(trades: list[dict[str, Any]], path: Path = TRADES_FILE) -> None:
    if path.exists():
        _load_raw_trades(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(trades, indent=2), encoding="utf-8")
    tmp_path.replace(path)
    if path.resolve() == TRADES_FILE.resolve() and is_github_sync_enabled():
        push_json_to_github("data/my_trades.json", trades, commit_msg="Sync Habit D trades from app")


def add_trade(
    *,
    symbol: str,
    buy_price: float,
    initial_sl: float,
    buy_date: str | None = None,
    capital_inr: float = 250000.0,
    asset_type: str = "STOCK",
    ema_period: int = 200,
    industry: str = "",
    notes: str = "",
    playbook_key: str = "LARGE_NEXT50",
    step1_pct: float | None = None,
    trail_pct: float | None = None,
    idle_vehicle: str | None = None,
    path: Path = TRADES_FILE,
) -> dict[str, Any]:
    trades = load_trades(path, include_deleted=True)
    sym_u = symbol.strip().upper()
    if not industry and asset_type == "STOCK":
        industry = _build_symbol_industry_map().get(sym_u, "")
    prof = STRATEGY_PROFILES.get(playbook_key, STRATEGY_PROFILES["LARGE_NEXT50"])
    s1 = float(step1_pct if step1_pct is not None else prof["step1_pct"])
    tr_pct = float(trail_pct if trail_pct is not None else prof["trail_pct"])
    idle_v = str(idle_vehicle or prof["idle_vehicle"])
    entry_px = round(float(buy_price), 2)
    qty = round(float(capital_inr) / entry_px, 2) if (entry_px > 0 and capital_inr > 0) else 0.0
    trade = {
        "id": uuid.uuid4().hex[:8],
        "symbol": sym_u,
        "asset_type": asset_type,
        "ema_period": int(ema_period),
        "industry": industry.strip(),
        "playbook_key": str(prof["key"]),
        "step1_pct": s1,
        "trail_pct": tr_pct,
        "idle_vehicle": idle_v,
        "buy_date": buy_date or date.today().isoformat(),
        "buy_price": entry_px,
        "initial_sl": round(float(initial_sl), 2),
        "capital_inr": round(float(capital_inr), 2),
        "qty": qty,
        "half_booked": False,
        "half_booked_price": None,
        "half_booked_date": None,
        "status": "OPEN",
        "exit_price": None,
        "exit_date": None,
        "notes": notes.strip(),
        "updated_at": _utc_now_iso(),
    }
    trades.append(trade)
    save_trades(trades, path)
    return trade


def mark_half_booked(
    trade_id: str,
    *,
    booked_price: float | None = None,
    booked_date: str | None = None,
    path: Path = TRADES_FILE,
) -> bool:
    trades = load_trades(path, include_deleted=True)
    for t in trades:
        if t.get("id") == trade_id and not t.get("deleted"):
            s1 = float(t.get("step1_pct") or HABIT_D_STEP1_PCT)
            t["half_booked"] = True
            t["half_booked_price"] = (
                round(float(booked_price), 2)
                if booked_price is not None
                else round(t["buy_price"] * (1.0 + s1 / 100.0), 2)
            )
            t["half_booked_date"] = booked_date or date.today().isoformat()
            t["updated_at"] = _utc_now_iso()
            save_trades(trades, path)
            return True
    return False


def close_trade(
    trade_id: str,
    *,
    exit_price: float,
    exit_date: str | None = None,
    path: Path = TRADES_FILE,
) -> bool:
    trades = load_trades(path, include_deleted=True)
    for t in trades:
        if t.get("id") == trade_id and not t.get("deleted"):
            t["status"] = "CLOSED"
            t["exit_price"] = round(float(exit_price), 2)
            t["exit_date"] = exit_date or date.today().isoformat()
            t["updated_at"] = _utc_now_iso()
            save_trades(trades, path)
            return True
    return False


def delete_trade(trade_id: str, path: Path = TRADES_FILE) -> bool:
    trades = load_trades(path, include_deleted=True)
    now_iso = _utc_now_iso()
    found = False
    for t in trades:
        if t.get("id") == trade_id and not t.get("deleted"):
            t["deleted"] = True
            t["deleted_at"] = now_iso
            t["updated_at"] = now_iso
            found = True
            break
    if not found:
        return False
    save_trades(trades, path)
    return True


def _post_tax_pct(ret_pct: float, days_held: int) -> float:
    if ret_pct <= 0.0:
        return ret_pct
    tax_rate = 0.125 if days_held > 365 else 0.20
    return ret_pct * (1.0 - tax_rate)


def load_trade_weekly_df(symbol: str, asset_type: str = "STOCK") -> pd.DataFrame:
    daily = fetch_index_ohlc(symbol, years=5, force_refresh=False) if asset_type == "INDEX" else fetch_stock_ohlc(symbol, years=5, force_refresh=False)
    if daily.empty:
        return pd.DataFrame()
    weekly, _, _ = build_weekly_bars(daily)
    return weekly


def evaluate_habit_d_trade(trade: dict[str, Any], weekly_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate a tracked trade under its locked playbook (N50/Next50: +12%/-15% | Midcap 150: +13%/-20%)."""
    is_valid, invalid_reason = validate_trade_record(trade)
    if not is_valid:
        base = dict(trade) if isinstance(trade, dict) else {}
        sym = str(base.get("symbol") or "UNKNOWN")
        return {
            **base,
            "id": str(base.get("id") or ""),
            "symbol": sym,
            "buy_price": 0.0,
            "initial_sl": 0.0,
            "current_px": 0.0,
            "step1_target_px": 0.0,
            "peak_high": 0.0,
            "trail_sl": None,
            "active_sl": 0.0,
            "unrealized_pct": 0.0,
            "post_tax_pct": 0.0,
            "est_net_inr": 0.0,
            "weeks_held": 0,
            "days_held": 0,
            "tax_tier": "N/A",
            "ltcg_progress": "N/A",
            "invalid_trade": True,
            "invalid_reason": invalid_reason,
            "action_status": "INVALID TRADE — SKIPPED",
            "status_tone": "red",
            "next_instruction": f"Skipped {sym}: {invalid_reason}. Repair or delete this entry in data/my_trades.json.",
        }

    entry = float(trade["buy_price"])
    init_sl = _safe_float(trade.get("initial_sl"), 0.0)
    buy_ts = _parse_trade_ts(trade["buy_date"])
    assert buy_ts is not None
    pb_key = str(trade.get("playbook_key") or "LARGE_NEXT50")
    prof = STRATEGY_PROFILES.get(pb_key, STRATEGY_PROFILES["LARGE_NEXT50"])
    step1_pct = float(trade.get("step1_pct") or prof["step1_pct"])
    trail_pct = float(trade.get("trail_pct") or prof["trail_pct"])
    idle_vehicle = str(trade.get("idle_vehicle") or prof["idle_vehicle"])
    cat_sl_pct = float(trade.get("catastrophe_sl_pct") or prof.get("catastrophe_sl_pct") or (28.0 if pb_key == "MIDCAP_150" else 25.0))
    step1_mult = 1.0 + (step1_pct / 100.0)
    trail_mult = 1.0 - (trail_pct / 100.0)
    step1_px = round(entry * step1_mult, 2)
    cat_trigger_px = round(entry * (1.0 - cat_sl_pct / 100.0), 2)
    cat_limit_px = round(cat_trigger_px * 0.98, 2)
    cap = float(trade.get("capital_inr") or 250000.0)
    total_qty = int(cap // entry) if (cap > 0 and entry > 0) else 0
    half_qty = max(1, total_qty // 2) if total_qty > 0 else 0
    rem_qty = max(0, total_qty - half_qty) if total_qty > 0 else 0

    if trade.get("status") == "CLOSED":
        ex_px = float(trade.get("exit_price") or entry)
        ex_ts = pd.Timestamp(trade.get("exit_date") or trade["buy_date"])
        days_held = max(0, int((ex_ts - buy_ts).days))
        wks = days_held // 7
        if trade.get("half_booked"):
            b1_px = float(trade.get("half_booked_price") or step1_px)
            b1_ts = pd.Timestamp(trade.get("half_booked_date") or trade["buy_date"])
            d1 = max(0, int((b1_ts - buy_ts).days))
            r1 = (b1_px / entry - 1.0) * 100.0
            r2 = (ex_px / entry - 1.0) * 100.0
            pre_pct = 0.5 * r1 + 0.5 * r2
            post_pct = 0.5 * _post_tax_pct(r1, d1) + 0.5 * _post_tax_pct(r2, days_held)
        else:
            pre_pct = (ex_px / entry - 1.0) * 100.0
            post_pct = _post_tax_pct(pre_pct, days_held)
        return {
            **trade,
            "playbook_key": pb_key,
            "step1_pct": step1_pct,
            "trail_pct": trail_pct,
            "idle_vehicle": idle_vehicle,
            "current_px": ex_px,
            "step1_target_px": step1_px,
            "peak_high": ex_px,
            "trail_sl": None,
            "active_sl": init_sl,
            "unrealized_pct": round(pre_pct, 2),
            "post_tax_pct": round(post_pct, 2),
            "est_net_inr": round(cap * post_pct / 100.0, 0),
            "weeks_held": wks,
            "days_held": days_held,
            "tax_tier": "LTCG (12.5%)" if days_held > 365 else "STCG (20%)",
            "ltcg_progress": f"{min(days_held, 366)}d / 366d",
            "action_status": "CLOSED",
            "status_tone": "gray",
            "cat_sl_pct": cat_sl_pct,
            "cat_trigger_px": cat_trigger_px,
            "cat_limit_px": cat_limit_px,
            "total_qty": total_qty,
            "half_qty": half_qty,
            "rem_qty": rem_qty,
            "cat_gtt_status": "CLOSED",
            "cat_gtt_guide": "Trade closed — cancel any remaining broker GTT orders.",
            "next_instruction": f"Closed at {ex_px:,.2f} ({pre_pct:+.1f}% pre-tax | {post_pct:+.1f}% post-tax).",
        }

    if weekly_df is None or weekly_df.empty:
        return {
            **trade,
            "playbook_key": pb_key,
            "step1_pct": step1_pct,
            "trail_pct": trail_pct,
            "idle_vehicle": idle_vehicle,
            "current_px": entry,
            "step1_target_px": step1_px,
            "peak_high": entry,
            "trail_sl": entry if trade.get("half_booked") else None,
            "active_sl": entry if trade.get("half_booked") else init_sl,
            "unrealized_pct": 0.0,
            "post_tax_pct": 0.0,
            "est_net_inr": 0.0,
            "weeks_held": 0,
            "tax_tier": "STCG (20%)",
            "ltcg_progress": "0W / 52W",
            "action_status": "NO DATA",
            "status_tone": "gray",
            "cat_sl_pct": cat_sl_pct,
            "cat_trigger_px": cat_trigger_px,
            "cat_limit_px": cat_limit_px,
            "total_qty": total_qty,
            "half_qty": half_qty,
            "rem_qty": rem_qty,
            "cat_gtt_status": "CANCEL_OR_HALVE" if trade.get("half_booked") else "ACTIVE_100",
            "cat_gtt_guide": "",
            "next_instruction": "Refresh market data to update latest weekly price.",
        }

    current_px = float(weekly_df["Close"].iloc[-1])
    latest_ts = pd.Timestamp(weekly_df.index[-1])
    days_held = max(0, int((latest_ts - buy_ts).days))
    weeks_held = days_held // 7

    is_stale_week = bool(weekly_df.attrs.get("is_stale_final_week", False))
    stale_last_d = weekly_df.attrs.get("last_daily_date") or latest_ts.strftime("%Y-%m-%d")
    stale_exp_d = weekly_df.attrs.get("latest_completed_session") or weekly_df.attrs.get("effective_week_close_date")
    data_before_entry = latest_ts < buy_ts.normalize()

    entry_week_fri = buy_ts + pd.offsets.Week(weekday=4)
    if buy_ts.weekday() == 4:
        entry_week_fri = buy_ts
    after_entry = weekly_df[weekly_df.index > entry_week_fri]
    peak_high = max(entry, current_px)
    if not after_entry.empty:
        peak_high = max(peak_high, float(after_entry["High"].max()))

    if "IsClosed" in weekly_df.columns and weekly_df["IsClosed"].any():
        closed_df = weekly_df[weekly_df["IsClosed"]]
        latest_closed_close = float(closed_df["Close"].iloc[-1])
        latest_closed_ts = pd.Timestamp(closed_df.index[-1])
        closed_after_entry = latest_closed_ts > entry_week_fri
    else:
        latest_closed_close = current_px
        closed_after_entry = not after_entry.empty

    pct_now = (current_px / entry - 1.0) * 100.0
    tax_tier = "LTCG (12.5%)" if days_held > 365 else "STCG (20%)"
    ltcg_progress = f"{min(days_held, 366)}d / 366d"

    if not trade.get("half_booked"):
        active_sl = init_sl
        trail_sl = None
        post_pct = _post_tax_pct(pct_now, days_held)
        if peak_high >= step1_px or current_px >= step1_px:
            action_status = f"BOOK 50% NOW (+{step1_pct:.0f}% Hit!)"
            status_tone = "green"
            next_instr = (
                f"Sell 50% near {current_px:,.2f} (Target {step1_px:,.2f} reached!), "
                f"click 'Mark 50% Booked', rotate cash into {idle_vehicle}, and raise SL on remaining 50% to Cost ({entry:,.2f})."
            )
        elif closed_after_entry and latest_closed_close < init_sl:
            action_status = "EXIT ALL (Initial SL Hit)"
            status_tone = "red"
            next_instr = f"Closed at {latest_closed_close:,.2f} below Initial SL ({init_sl:,.2f}) — exit full position."
        elif current_px < init_sl:
            action_status = "WATCH FRIDAY CLOSE (Near SL)"
            status_tone = "orange"
            next_instr = f"Price ({current_px:,.2f}) is below SL ({init_sl:,.2f}) mid-week — exit if Friday closes below {init_sl:,.2f}."
        else:
            to_tp = ((step1_px / current_px) - 1.0) * 100.0 if current_px > 0 else 0.0
            action_status = f"HOLD (Phase 1 — Waiting for +{step1_pct:.0f}%)"
            status_tone = "blue"
            next_instr = (
                f"Keep holding. Step 1 (Book 50% at +{step1_pct:.0f}%) at {step1_px:,.2f} "
                f"({to_tp:+.1f}% away) | Weekly-close SL: < {init_sl:,.2f}."
            )
    else:
        b1_px = float(trade.get("half_booked_price") or step1_px)
        b1_ts = pd.Timestamp(trade.get("half_booked_date") or trade["buy_date"])
        d1 = max(0, int((b1_ts - buy_ts).days))
        r1 = (b1_px / entry - 1.0) * 100.0
        post_pct = 0.5 * _post_tax_pct(r1, d1) + 0.5 * _post_tax_pct(pct_now, days_held)

        trail_sl = round(max(entry, peak_high * trail_mult), 2)
        active_sl = trail_sl
        if closed_after_entry and latest_closed_close < trail_sl:
            action_status = "EXIT 2ND HALF (Trailing SL Hit!)"
            status_tone = "red"
            next_instr = (
                f"Weekly close ({latest_closed_close:,.2f}) broke -{trail_pct:.0f}% Trailing SL ({trail_sl:,.2f}) "
                f"— exit remaining 50% and move proceeds back to {idle_vehicle}."
            )
        elif current_px < trail_sl:
            action_status = "WATCH FRIDAY CLOSE (Testing Trail SL)"
            status_tone = "orange"
            next_instr = f"Price ({current_px:,.2f}) dipped under Trail SL ({trail_sl:,.2f}) mid-week — exit 2nd half if Friday closes below {trail_sl:,.2f}."
        else:
            action_status = "TRAIL 2ND HALF (Risk-Free)"
            status_tone = "violet"
            next_instr = (
                f"Risk-free 2nd half! Peak: {peak_high:,.2f} | Weekly-close Trail SL (-{trail_pct:.0f}% from peak, floor {entry:,.2f}): {trail_sl:,.2f} | Tax: {tax_tier}."
            )

    if is_stale_week or data_before_entry:
        action_status = "STALE DATA — CHECK CHART"
        status_tone = "orange"
        if data_before_entry:
            next_instr = (
                f"Latest market bar ({stale_last_d}) is older than buy date ({buy_ts.strftime('%Y-%m-%d')}). "
                f"Refresh data or verify weekly close < {active_sl:,.2f} on your chart."
            )
        else:
            next_instr = (
                f"Latest price ({stale_last_d}) is behind latest completed NSE session ({stale_exp_d}). "
                f"Refresh data or verify weekly close < {active_sl:,.2f} on your chart."
            )

    cat_gtt_status = "CANCEL_OR_HALVE" if trade.get("half_booked") else "ACTIVE_100"
    if not trade.get("half_booked"):
        cat_gtt_guide = (
            f"Broker GTTs ({total_qty} sh): (1) Step-1 SELL {half_qty} sh @ ₹{step1_px:,.2f} | "
            f"(2) Catastrophe SELL {total_qty} sh: Trigger ₹{cat_trigger_px:,.2f} / Limit ₹{cat_limit_px:,.2f} (-{cat_sl_pct:.0f}% · 2% buffer). "
            f"Initial SL (< ₹{init_sl:,.2f}) is Fri-close only (NOT broker stop). Splits/bonuses cancel broker GTTs on ex-date."
        )
    else:
        cat_gtt_guide = (
            f"Cancel old {total_qty}-sh Catastrophe GTT (₹{cat_trigger_px:,.2f}) in Zerodha/Dhan now! "
            f"Remaining {rem_qty} sh trails risk-free at Weekly Close < ₹{active_sl:,.2f} (Floor ₹{entry:,.2f}). "
            f"Leaving a 100% GTT after Step-1 risks short-delivery penalty."
        )

    return {
        **trade,
        "playbook_key": pb_key,
        "step1_pct": step1_pct,
        "trail_pct": trail_pct,
        "idle_vehicle": idle_vehicle,
        "cat_sl_pct": cat_sl_pct,
        "cat_trigger_px": cat_trigger_px,
        "cat_limit_px": cat_limit_px,
        "total_qty": total_qty,
        "half_qty": half_qty,
        "rem_qty": rem_qty,
        "cat_gtt_status": cat_gtt_status,
        "cat_gtt_guide": cat_gtt_guide,
        "current_px": round(current_px, 2),
        "step1_target_px": step1_px,
        "peak_high": round(peak_high, 2),
        "trail_sl": trail_sl,
        "active_sl": round(active_sl, 2),
        "unrealized_pct": round(pct_now, 2),
        "post_tax_pct": round(post_pct, 2),
        "est_net_inr": round(cap * post_pct / 100.0, 0),
        "weeks_held": weeks_held,
        "days_held": days_held,
        "tax_tier": tax_tier,
        "ltcg_progress": ltcg_progress,
        "action_status": action_status,
        "status_tone": status_tone,
        "next_instruction": next_instr,
    }


def _compute_realized_pnl_inr(trades: list[dict[str, Any]]) -> float:
    """Compute net realized P&L (pre-tax) from closed trades and half-booked Step-1 exits."""
    pnl = 0.0
    for t in trades:
        if not isinstance(t, dict):
            continue
        entry = _safe_float(t.get("buy_price"), 0.0)
        cap = _safe_float(t.get("capital_inr"), 0.0)
        if entry <= 0 or cap <= 0:
            continue
        if t.get("half_booked"):
            s1 = _safe_float(t.get("step1_pct"), HABIT_D_STEP1_PCT)
            b1_px = _safe_float(t.get("half_booked_price"), round(entry * (1.0 + s1 / 100.0), 2))
            pnl += 0.5 * cap * ((b1_px / entry) - 1.0)
        if t.get("status") == "CLOSED":
            ex_px = _safe_float(t.get("exit_price"), entry)
            frac = 0.5 if t.get("half_booked") else 1.0
            pnl += frac * cap * ((ex_px / entry) - 1.0)
    return round(pnl, 0)


def allocate_sniper_slots(
    alerts: list[dict[str, Any]],
    open_trades: list[dict[str, Any]],
    total_pool_inr: float,
    universe_name: str = "",
    divisor: int | None = None,
    symbol_industry_map: dict[str, str] | None = None,
    sniper_only: bool = True,
    compound_realized_pnl: bool = True,
    playbook_key: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply the 4 Portfolio & Priority Rules strictly within the selected Playbook sleeve
    (LARGE_NEXT50: Pool/4 + NIFTYBEES | MIDCAP_150: Pool/5 + MID150BEES).
    """
    prof = STRATEGY_PROFILES[playbook_key] if playbook_key in STRATEGY_PROFILES else get_strategy_profile(universe_name)
    active_pb = str(prof["key"])
    eff_divisor = int(divisor if divisor is not None else prof["pool_divisor"])
    idle_veh = str(prof["idle_vehicle"])

    ind_map = symbol_industry_map if symbol_industry_map is not None else _build_symbol_industry_map()
    valid_trades = [t for t in open_trades if isinstance(t, dict) and validate_trade_record(t)[0]]
    sleeve_trades = [t for t in valid_trades if str(t.get("playbook_key") or "LARGE_NEXT50") == active_pb]
    open_only = [t for t in sleeve_trades if t.get("status") != "CLOSED"]
    realized_pnl = _compute_realized_pnl_inr(sleeve_trades) if compound_realized_pnl else 0.0
    effective_pool_inr = max(10000.0, float(total_pool_inr) + realized_pnl)

    deployed_inr = sum(
        float(t.get("capital_inr") or 0.0) * (0.5 if t.get("half_booked") else 1.0)
        for t in open_only
    )
    available_cash = max(0.0, effective_pool_inr - deployed_inr)
    target_sz = round(effective_pool_inr / max(eff_divisor, 1), -3) if effective_pool_inr >= 5000 else round(effective_pool_inr / max(eff_divisor, 1), 0)
    full_slots_free = int(available_cash // max(target_sz, 1.0))

    held_symbols = {str(t.get("symbol", "")).upper() for t in open_only}
    held_sectors: set[str] = set()
    for t in open_only:
        sym = str(t.get("symbol", "")).upper()
        sec = _canonical_sector(str(t.get("industry") or ind_map.get(sym, "")))
        if sec:
            held_sectors.add(sec)

    enriched = [dict(a) for a in alerts]
    confirm_indices = [
        i
        for i, a in enumerate(enriched)
        if a.get("verdict") == "CONFIRMED BUY" and (bool(a.get("is_sniper")) or not sniper_only)
    ]

    remaining_candidates = list(confirm_indices)
    rem_cash = available_cash
    assigned_sectors = set(held_sectors)
    priority_rank = 0

    def _dynamic_key(idx: int) -> tuple[int, int, int, int, int, int, float]:
        a = enriched[idx]
        sym = str(a.get("symbol", "")).upper()
        sec = _canonical_sector(str(a.get("industry") or ind_map.get(sym, "")))
        not_held = 0 if sym in held_symbols else 1
        sniper_flag = 1 if a.get("is_sniper") else 0
        fresh_sector = 0 if (sec and sec in assigned_sectors) else 1
        score = int(a.get("conviction_score") or 0)
        deliv_ok = 1 if (a.get("delivery_pct") is not None and float(a["delivery_pct"]) >= 50.0) else 0
        is_n50_row = 1 if str(a.get("source_universe") or universe_name).strip().upper() == "NIFTY 50" else 0
        return (not_held, sniper_flag, fresh_sector, score, deliv_ok, is_n50_row, -abs(float(a.get("dist_pct") or 0.0)))

    while remaining_candidates:
        remaining_candidates.sort(key=_dynamic_key, reverse=True)
        idx = remaining_candidates.pop(0)
        a = enriched[idx]
        sym = str(a.get("symbol", "")).upper()
        raw_ind = str(a.get("industry") or ind_map.get(sym, "")).strip()
        sec = _canonical_sector(raw_ind)
        sec_display = sec or "Unclassified"

        if sym in held_symbols:
            a["slot_recommendation"] = "ALREADY HELD (Skip Duplicate)"
            a["recommended_capital_inr"] = 0.0
            a["slot_sector_tag"] = f"{sec_display} (Held)"
            continue

        sec_conflict = bool(sec and sec in assigned_sectors)
        sec_badge = f"⚠ Same Sector ({sec_display})" if sec_conflict else f"Fresh Sector: {sec_display} ✓"

        if rem_cash >= target_sz and target_sz > 0:
            priority_rank += 1
            rem_cash -= target_sz
            if sec:
                assigned_sectors.add(sec)
            a["slot_recommendation"] = f"PRIORITY BUY #{priority_rank} — Deploy ₹{target_sz:,.0f} ({sec_badge})"
            a["recommended_capital_inr"] = float(target_sz)
            a["slot_priority_rank"] = priority_rank
        elif rem_cash >= target_sz * 0.40 and target_sz > 0:
            priority_rank += 1
            part_amt = float(round(rem_cash, -3)) if rem_cash >= 5000 else float(round(rem_cash, 0))
            rem_cash = 0.0
            if sec:
                assigned_sectors.add(sec)
            a["slot_recommendation"] = f"PARTIAL SLOT #{priority_rank} — Deploy ₹{part_amt:,.0f} ({sec_badge})"
            a["recommended_capital_inr"] = part_amt
            a["slot_priority_rank"] = priority_rank
        else:
            s1_lbl = int(round(float(prof["step1_pct"])))
            reason = "Same Sector + Slots Full" if sec_conflict else f"Pool Full (Hold {idle_veh} / Wait +{s1_lbl}%)"
            a["slot_recommendation"] = f"WAITLIST / SKIP — {reason}"
            a["recommended_capital_inr"] = 0.0

        a["slot_sector_tag"] = sec_badge

    # Non-Sniper / non-CONFIRMED BUY rows get explicit 0-slot note
    for a in enriched:
        if "slot_recommendation" not in a:
            if a.get("verdict") == "CONFIRMED BUY" and sniper_only and not a.get("is_sniper"):
                a["slot_recommendation"] = "Non-Sniper Setup (100W / Weak Close — ₹0 Sniper Slot)"
            else:
                a["slot_recommendation"] = "Not Confirmed Buy (Deploy ₹0)"
            a["recommended_capital_inr"] = 0.0

    summary = {
        "playbook_key": active_pb,
        "playbook_label": str(prof["label"]),
        "idle_vehicle": idle_veh,
        "step1_pct": float(prof["step1_pct"]),
        "trail_pct": float(prof["trail_pct"]),
        "total_pool_inr": float(total_pool_inr),
        "realized_pnl_inr": float(realized_pnl),
        "effective_pool_inr": float(effective_pool_inr),
        "pool_divisor": eff_divisor,
        "trade_size_inr": float(target_sz),
        "deployed_inr": float(deployed_inr),
        "available_cash_inr": float(available_cash),
        "full_slots_free": full_slots_free,
        "partial_slot_available": available_cash >= target_sz * 0.40 and full_slots_free == 0,
        "held_sectors": sorted(held_sectors),
        "open_count": len(open_only),
    }
    return enriched, summary
