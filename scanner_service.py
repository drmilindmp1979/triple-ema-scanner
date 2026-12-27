"""Scanner orchestration for Stock Universes, All-NSE/IPO Master, NSE Indices Radar, and Backtest Lab."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import numpy as np
import pandas as pd

from config import (
    CORE_NSE_INDICES,
    DEFAULT_MIN_PRICE_INR,
    DEFAULT_MIN_WEEKLY_TURNOVER_CR,
    DEFAULT_ZONE_PCT,
    INDUSTRY_TO_SECTOR_INDEX,
    get_strategy_profile,
)
from data_manager import (
    _nse_session,
    build_weekly_bars,
    fetch_all_nse_indices_catalog,
    fetch_index_ohlc,
    fetch_latest_weekly_delivery_map,
    fetch_stock_ohlc,
    get_index_constituents,
    prefetch_stocks_parallel,
    resolve_stock_symbol,
)
from episode_engine import find_touch_episodes
from indicators import enrich_weekly_indicators
from verdict_engine import evaluate_asset, score_historical_episodes


def compute_nifty_regime(force_refresh: bool = False) -> dict[str, Any]:
    """Evaluate NIFTY 50 weekly EMA regime for macro tailwind/headwind context."""
    daily = fetch_index_ohlc("NIFTY 50", years=10, force_refresh=force_refresh)
    if daily.empty:
        return {"regime": "NEUTRAL", "close": None, "ema_50": None, "dist_50_pct": None, "rsi_14": None}

    weekly, is_live, pace = build_weekly_bars(daily)
    enriched, meta = enrich_weekly_indicators(weekly, is_live_week=is_live, live_pace_ratio=pace, prefer_turnover_for_rvol=True)
    if enriched.empty:
        return {"regime": "NEUTRAL", "close": None, "ema_50": None, "dist_50_pct": None, "rsi_14": None}

    last = enriched.iloc[-1]
    close_px = float(last["Close"])
    e50 = float(last["EMA_50"]) if pd.notna(last.get("EMA_50")) else None
    e100 = float(last["EMA_100"]) if pd.notna(last.get("EMA_100")) else None
    slope_50 = float(last["EMA_50_Slope_Pct"]) if pd.notna(last.get("EMA_50_Slope_Pct")) else 0.0
    dist_50 = float(last["Dist_50_Pct"]) if pd.notna(last.get("Dist_50_Pct")) else None
    rsi = float(last["RSI_14"]) if pd.notna(last.get("RSI_14")) else None

    if e50 is not None and e100 is not None:
        if close_px >= e50 and e50 > e100:
            regime = "BULLISH"
        elif close_px < e50 and slope_50 < -0.3:
            regime = "BEARISH"
        else:
            regime = "CAUTIOUS"
    else:
        regime = "NEUTRAL"

    ret_13w = (
        ((close_px / float(enriched["Close"].iloc[-14])) - 1.0) * 100.0
        if len(enriched) >= 14
        else None
    )
    ret_26w = (
        ((close_px / float(enriched["Close"].iloc[-27])) - 1.0) * 100.0
        if len(enriched) >= 27
        else None
    )

    return {
        "regime": regime,
        "close": round(close_px, 2),
        "ema_50": round(e50, 2) if e50 is not None else None,
        "dist_50_pct": round(dist_50, 2) if dist_50 is not None else None,
        "rsi_14": round(rsi, 1) if rsi is not None else None,
        "ret_13w": round(ret_13w, 2) if ret_13w is not None else None,
        "ret_26w": round(ret_26w, 2) if ret_26w is not None else None,
    }


def _compute_sector_support_map(industries: set[str], zone_pct: float = DEFAULT_ZONE_PCT) -> dict[str, str]:
    """Check which NSE sector indices are currently near a 50W/100W/200W EMA support zone."""
    needed_indices = {INDUSTRY_TO_SECTOR_INDEX[ind] for ind in industries if ind in INDUSTRY_TO_SECTOR_INDEX}
    if not needed_indices:
        return {}

    support_map: dict[str, str] = {}
    sess = _nse_session()
    for idx_name in needed_indices:
        try:
            daily = fetch_index_ohlc(idx_name, years=6, force_refresh=False, nse_session=sess)
            if daily.empty:
                continue
            weekly, is_live, pace = build_weekly_bars(daily)
            enriched, meta = enrich_weekly_indicators(weekly, is_live, pace, prefer_turnover_for_rvol=True)
            if enriched.empty:
                continue
            last = enriched.iloc[-1]
            for p in meta.get("eligible_emas", []):
                d = last.get(f"Dist_{p}_Pct")
                if pd.notna(d) and abs(float(d)) <= zone_pct:
                    support_map[idx_name] = f"Sector Tailwind: {idx_name} at {p}W EMA ({float(d):+.1f}%)"
                    break
        except Exception:
            continue
    return support_map


def scan_stock_universe(
    universe_name: str,
    zone_pct: float = DEFAULT_ZONE_PCT,
    min_swing_away_pct: float = 10.0,
    scan_mode: str = "HYBRID",
    include_atr_near_miss: bool = False,
    enable_profit_radar: bool = True,
    force_refresh: bool = False,
    apply_liquidity_filter_all_nse: bool = True,
    min_weekly_turnover_cr: float = DEFAULT_MIN_WEEKLY_TURNOVER_CR,
    min_price_inr: float = DEFAULT_MIN_PRICE_INR,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Scan strictly the selected stock universe and rank alerts descending by Conviction Score."""
    constituents, source_note = get_index_constituents(universe_name, force_refresh=force_refresh)
    if constituents.empty:
        return {
            "universe": universe_name,
            "source_note": source_note,
            "alerts": [],
            "young_ipos": [],
            "total_scanned": 0,
            "nifty_regime": compute_nifty_regime(force_refresh=False),
            "all_eval_count": 0,
        }

    nifty_regime = compute_nifty_regime(force_refresh=False)
    profile = get_strategy_profile(universe_name)
    delivery_map = fetch_latest_weekly_delivery_map(force_refresh=force_refresh)
    symbols = constituents["symbol"].tolist()
    ohlc_map = prefetch_stocks_parallel(
        symbols,
        years=10,
        force_refresh=force_refresh,
        batch_size=25,
        progress_cb=progress_cb,
    )

    industries = {str(x).strip() for x in constituents.get("industry", []) if str(x).strip()}
    sector_map = _compute_sector_support_map(industries, zone_pct=zone_pct)

    is_all_nse = universe_name.upper().strip() == "ALL NSE + NEW IPOs (EQUITY_L)"
    alerts: list[dict[str, Any]] = []
    young_ipos: list[dict[str, Any]] = []
    stale_symbols: list[str] = []
    evaluated_count = 0

    for _, row_meta in constituents.iterrows():
        sym = row_meta["symbol"]
        name = str(row_meta.get("company_name", sym))
        ind = str(row_meta.get("industry", "")).strip()
        listing_dt = row_meta.get("listing_date")

        daily = ohlc_map.get(sym, pd.DataFrame())
        if daily.empty:
            continue

        weekly, is_live, pace = build_weekly_bars(daily)
        if weekly.empty:
            continue
        if bool(weekly.attrs.get("is_stale_final_week", False)):
            stale_symbols.append(name)

        # Track Young IPOs (<50 weeks) transparently without running fake 50W EMA math
        if len(weekly) < 50:
            last_px = float(weekly["Close"].iloc[-1])
            young_ipos.append(
                {
                    "symbol": sym,
                    "name": name,
                    "weeks_listed": len(weekly),
                    "weeks_to_50w": 50 - len(weekly),
                    "listing_date": listing_dt.strftime("%Y-%m-%d") if pd.notna(listing_dt) else "Recent",
                    "last_close": round(last_px, 2),
                }
            )
            continue

        enriched, meta = enrich_weekly_indicators(weekly, is_live_week=is_live, live_pace_ratio=pace, prefer_turnover_for_rvol=False)

        # Liquidity guard ONLY in All-NSE / New IPO broader mode
        if is_all_nse and apply_liquidity_filter_all_nse:
            last_close = float(enriched["Close"].iloc[-1])
            avg_turn = meta.get("avg_weekly_turnover_cr")
            if last_close < min_price_inr:
                continue
            if avg_turn is not None and not np.isnan(avg_turn) and avg_turn < min_weekly_turnover_cr:
                continue

        evaluated_count += 1
        sec_idx = INDUSTRY_TO_SECTOR_INDEX.get(ind, "")
        sec_tailwind = sector_map.get(sec_idx)

        row_uni = str(row_meta.get("source_universe") or universe_name)
        res = evaluate_asset(
            symbol=sym,
            display_name=name,
            weekly_df=enriched,
            meta=meta,
            is_live_week=is_live,
            zone_pct=zone_pct,
            min_swing_away_pct=min_swing_away_pct,
            scan_mode=scan_mode,
            include_atr_near_miss=include_atr_near_miss,
            enable_profit_radar=enable_profit_radar,
            nifty_regime=nifty_regime,
            sector_tailwind=sec_tailwind,
            delivery_info=delivery_map.get(sym),
            asset_type="STOCK",
            universe_name=row_uni,
            step1_pct=float(profile["step1_pct"]),
            trail_pct=float(profile["trail_pct"]),
        )
        if res is not None:
            res["industry"] = ind
            res["source_universe"] = row_uni
            res["playbook_key"] = str(profile["key"])
            res["idle_vehicle"] = str(profile["idle_vehicle"])
            res["pool_divisor"] = int(profile["pool_divisor"])
            alerts.append(res)

    # Sort Descending by Conviction Score, tie-break closest |dist_pct|
    alerts.sort(key=lambda x: (-x["conviction_score"], abs(x["dist_pct"])))
    young_ipos.sort(key=lambda x: x["weeks_to_50w"])

    return {
        "universe": universe_name,
        "profile": profile,
        "source_note": source_note,
        "alerts": alerts,
        "young_ipos": young_ipos,
        "total_scanned": len(symbols),
        "all_eval_count": evaluated_count,
        "stale_count": len(stale_symbols),
        "stale_symbols": stale_symbols,
        "nifty_regime": nifty_regime,
    }


def scan_nse_indices(
    index_scope: str = "CORE",  # "CORE" (~34 broad+sectoral+thematic) or "ALL" (~139 NSE indices)
    zone_pct: float = DEFAULT_ZONE_PCT,
    min_swing_away_pct: float = 10.0,
    scan_mode: str = "HYBRID",
    include_atr_near_miss: bool = False,
    enable_profit_radar: bool = True,
    force_refresh: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Scan NSE Indices themselves through the exact Triple EMA + Episode + Verdict engine."""
    catalog = fetch_all_nse_indices_catalog(force_refresh=force_refresh)
    quote_map = catalog.set_index("index_name").to_dict("index") if not catalog.empty else {}

    if index_scope == "ALL" and not catalog.empty:
        target_indices = catalog["index_name"].tolist()
    else:
        avail = set(catalog["index_name"].tolist()) if not catalog.empty else set()
        target_indices = [idx for idx in CORE_NSE_INDICES if not avail or idx in avail]

    nifty_regime = compute_nifty_regime(force_refresh=False)
    sess = _nse_session()

    daily_map: dict[str, pd.DataFrame] = {}
    total = len(target_indices)
    done = 0

    def _fetch_one(idx_name: str) -> tuple[str, pd.DataFrame]:
        df = fetch_index_ohlc(
            idx_name,
            years=10,
            force_refresh=force_refresh,
            nse_session=sess,
            live_quote_row=quote_map.get(idx_name),
        )
        return idx_name, df

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_fetch_one, name) for name in target_indices]
        for fut in as_completed(futs):
            try:
                name, df = fut.result()
                daily_map[name] = df
            except Exception:
                pass
            done += 1
            if progress_cb is not None:
                progress_cb(done, total, target_indices[min(done - 1, total - 1)])

    alerts: list[dict[str, Any]] = []
    all_snapshots: list[dict[str, Any]] = []

    for idx_name in target_indices:
        daily = daily_map.get(idx_name, pd.DataFrame())
        if daily.empty:
            continue
        weekly, is_live, pace = build_weekly_bars(daily)
        if len(weekly) < 50:
            continue

        enriched, meta = enrich_weekly_indicators(weekly, is_live_week=is_live, live_pace_ratio=pace, prefer_turnover_for_rvol=True)
        last_row = enriched.iloc[-1]
        cat = quote_map.get(idx_name, {}).get("category", "NSE INDEX")

        # Keep lightweight snapshot of every scanned index too
        all_snapshots.append(
            {
                "index_name": idx_name,
                "category": cat,
                "close": round(float(last_row["Close"]), 2),
                "dist_50_pct": round(float(last_row["Dist_50_Pct"]), 2) if pd.notna(last_row.get("Dist_50_Pct")) else None,
                "dist_100_pct": round(float(last_row["Dist_100_Pct"]), 2) if pd.notna(last_row.get("Dist_100_Pct")) else None,
                "dist_200_pct": round(float(last_row["Dist_200_Pct"]), 2) if pd.notna(last_row.get("Dist_200_Pct")) else None,
                "rsi_14": round(float(last_row["RSI_14"]), 1) if pd.notna(last_row.get("RSI_14")) else None,
                "has_volume": meta["has_volume"],
                "rvol": round(float(last_row["RVOL_Adj"]), 2) if (meta["has_volume"] and pd.notna(last_row.get("RVOL_Adj"))) else None,
            }
        )

        res = evaluate_asset(
            symbol=idx_name,
            display_name=cat,
            weekly_df=enriched,
            meta=meta,
            is_live_week=is_live,
            zone_pct=zone_pct,
            min_swing_away_pct=min_swing_away_pct,
            scan_mode=scan_mode,
            include_atr_near_miss=include_atr_near_miss,
            enable_profit_radar=enable_profit_radar,
            nifty_regime=nifty_regime,
            sector_tailwind=None,
            asset_type="INDEX",
            universe_name="NSE INDICES",
        )
        if res is not None:
            alerts.append(res)

    alerts.sort(key=lambda x: (-x["conviction_score"], abs(x["dist_pct"])))
    return {
        "alerts": alerts,
        "all_snapshots": all_snapshots,
        "total_scanned": len(target_indices),
        "nifty_regime": nifty_regime,
    }


def load_single_asset_deep_dive(
    identifier: str,
    asset_type: str = "STOCK",  # "STOCK" or "INDEX"
    zone_pct: float = DEFAULT_ZONE_PCT,
    min_swing_away_pct: float = 10.0,
    universe_name: str = "NIFTY 50",
) -> dict[str, Any]:
    """Load full enriched weekly history + episodes across all eligible EMAs for Tab 2 Deep-Dive."""
    prof = get_strategy_profile(universe_name)
    if asset_type == "INDEX":
        daily = fetch_index_ohlc(identifier, years=15, force_refresh=False)
        prefer_turn = True
        delivery_info = None
    else:
        identifier = resolve_stock_symbol(identifier)
        daily = fetch_stock_ohlc(identifier, years=15, force_refresh=False)
        prefer_turn = False
        delivery_info = fetch_latest_weekly_delivery_map(force_refresh=False).get(identifier)

    if daily.empty:
        return {"error": f"No historical OHLC data found for {identifier}."}

    weekly, is_live, pace = build_weekly_bars(daily)
    enriched, meta = enrich_weekly_indicators(weekly, is_live_week=is_live, live_pace_ratio=pace, prefer_turnover_for_rvol=prefer_turn)

    episodes_by_ema: dict[int, dict[str, Any]] = {}
    for p in meta.get("eligible_emas", []):
        episodes_by_ema[p] = find_touch_episodes(
            enriched,
            ema_period=p,
            zone_pct=zone_pct,
            min_swing_away_pct=min_swing_away_pct,
            exclude_open_bar=True,
        )

    # Also evaluate even if outside ±2% right now by passing wide zone fallback for advisory summary
    alert_eval = evaluate_asset(
        symbol=identifier,
        display_name=identifier,
        weekly_df=enriched,
        meta=meta,
        is_live_week=is_live,
        zone_pct=zone_pct,
        min_swing_away_pct=min_swing_away_pct,
        scan_mode="HYBRID",
        include_atr_near_miss=True,
        enable_profit_radar=True,
        nifty_regime=compute_nifty_regime(force_refresh=False),
        delivery_info=delivery_info,
        asset_type=asset_type,
        universe_name=universe_name,
        step1_pct=float(prof["step1_pct"]),
        trail_pct=float(prof["trail_pct"]),
    )

    return {
        "identifier": identifier,
        "asset_type": asset_type,
        "weekly_df": enriched,
        "meta": meta,
        "is_live_week": is_live,
        "episodes_by_ema": episodes_by_ema,
        "alert_eval": alert_eval,
    }


def run_historical_backtest(
    universe_name: str,
    is_index_radar: bool = False,
    zone_pct: float = DEFAULT_ZONE_PCT,
    min_swing_away_pct: float = 10.0,
    years: int = 15,
) -> pd.DataFrame:
    """Aggregate and point-in-time score all historical closed-week EMA touch episodes."""
    rows: list[dict[str, Any]] = []

    # Load NIFTY 50 weekly series once for point-in-time RS & macro regime context
    nifty_daily = fetch_index_ohlc("NIFTY 50", years=years, force_refresh=False)
    nifty_weekly = pd.DataFrame()
    if not nifty_daily.empty:
        nw, n_live, n_pace = build_weekly_bars(nifty_daily)
        nifty_weekly, _ = enrich_weekly_indicators(nw, n_live, n_pace, prefer_turnover_for_rvol=True)

    if is_index_radar:
        catalog = fetch_all_nse_indices_catalog(force_refresh=False)
        avail = set(catalog["index_name"].tolist()) if not catalog.empty else set()
        targets = [idx for idx in CORE_NSE_INDICES if not avail or idx in avail]
        sess = _nse_session()
        for idx_name in targets:
            daily = fetch_index_ohlc(idx_name, years=years, force_refresh=False, nse_session=sess)
            if daily.empty:
                continue
            weekly, is_live, pace = build_weekly_bars(daily)
            if len(weekly) < 50:
                continue
            enriched, meta = enrich_weekly_indicators(weekly, is_live, pace, prefer_turnover_for_rvol=True)
            eligible = meta.get("eligible_emas", [])
            for p in eligible:
                ep_res = find_touch_episodes(enriched, p, zone_pct=zone_pct, min_swing_away_pct=min_swing_away_pct)
                rows.extend(
                    score_historical_episodes(
                        symbol=idx_name,
                        enriched_df=enriched,
                        episodes=ep_res["completed_episodes"],
                        has_vol=meta["has_volume"],
                        eligible_emas=eligible,
                        zone_pct=zone_pct,
                        nifty_weekly=nifty_weekly,
                        universe_name="NSE INDICES",
                    )
                )
    else:
        constituents, _ = get_index_constituents(universe_name, force_refresh=False)
        if constituents.empty:
            return pd.DataFrame()
        symbols = constituents["symbol"].tolist()
        ohlc_map = prefetch_stocks_parallel(symbols, years=years, force_refresh=False, batch_size=25)
        for _, row_meta in constituents.iterrows():
            sym = row_meta["symbol"]
            row_uni = str(row_meta.get("source_universe") or universe_name)
            daily = ohlc_map.get(sym, pd.DataFrame())
            if daily.empty:
                continue
            weekly, is_live, pace = build_weekly_bars(daily)
            if len(weekly) < 50:
                continue
            enriched, meta = enrich_weekly_indicators(weekly, is_live, pace, prefer_turnover_for_rvol=False)
            eligible = meta.get("eligible_emas", [])
            for p in eligible:
                ep_res = find_touch_episodes(enriched, p, zone_pct=zone_pct, min_swing_away_pct=min_swing_away_pct)
                rows.extend(
                    score_historical_episodes(
                        symbol=sym,
                        enriched_df=enriched,
                        episodes=ep_res["completed_episodes"],
                        has_vol=meta["has_volume"],
                        eligible_emas=eligible,
                        zone_pct=zone_pct,
                        nifty_weekly=nifty_weekly,
                        universe_name=row_uni,
                    )
                )

    return pd.DataFrame(rows)
