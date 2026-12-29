"""Data fetching, NSE universe discovery, incremental Parquet caching, and weekly resampling."""

from __future__ import annotations

import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from config import (
    CONSTITUENT_CACHE_DIR,
    CORE_NSE_INDICES,
    CUSTOM_CSV_DIR,
    DATA_DIR,
    DEFAULT_HEADERS,
    EQUITY_L_URL,
    INDEX_CACHE_DIR,
    NIFTYINDICES_CSV_MAP,
    NSE_ALL_INDICES_URL,
    NSE_INDEX_HISTORY_URL,
    STOCK_CACHE_DIR,
    WATCHLIST_FILE,
    YAHOO_INDEX_TICKERS,
)

IST = ZoneInfo("Asia/Kolkata")


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_").lower()


def _is_fresh(path: Path, max_age_hours: float) -> bool:
    if not path.exists():
        return False
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds <= max_age_hours * 3600.0


def _nse_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            **DEFAULT_HEADERS,
            "Referer": "https://www.nseindia.com/",
        }
    )
    try:
        session.get("https://www.nseindia.com", timeout=10)
    except requests.RequestException:
        pass
    return session


# ---------------------------------------------------------------------------
# Equity Master (EQUITY_L.csv) & New IPO Sync
# ---------------------------------------------------------------------------

def fetch_equity_master(force_refresh: bool = False) -> pd.DataFrame:
    """Fetch all NSE listed equities (EQUITY_L.csv) including recent IPOs."""
    cache_path = CONSTITUENT_CACHE_DIR / "EQUITY_L.csv"
    raw_text: str | None = None

    if not force_refresh and _is_fresh(cache_path, max_age_hours=24.0):
        raw_text = cache_path.read_text(encoding="utf-8", errors="ignore")
    else:
        try:
            resp = requests.get(EQUITY_L_URL, headers=DEFAULT_HEADERS, timeout=20)
            resp.raise_for_status()
            if "SYMBOL" in resp.text[:250]:
                raw_text = resp.text
                cache_path.write_text(raw_text, encoding="utf-8")
        except requests.RequestException:
            if cache_path.exists():
                raw_text = cache_path.read_text(encoding="utf-8", errors="ignore")

    if not raw_text:
        return pd.DataFrame(columns=["symbol", "yf_symbol", "company_name", "series", "listing_date", "industry"])

    df = pd.read_csv(io.StringIO(raw_text))
    df.columns = [c.strip() for c in df.columns]
    if "SERIES" in df.columns:
        df["SERIES"] = df["SERIES"].astype(str).str.strip()
        df = df[df["SERIES"].isin(["EQ", "BE"])].copy()

    df["symbol"] = df["SYMBOL"].astype(str).str.strip()
    df["yf_symbol"] = df["symbol"] + ".NS"
    df["company_name"] = df.get("NAME OF COMPANY", df["symbol"]).astype(str).str.strip()
    df["series"] = df.get("SERIES", "EQ")
    df["listing_date"] = pd.to_datetime(df.get("DATE OF LISTING"), errors="coerce", format="mixed")
    df["industry"] = ""
    return df[["symbol", "yf_symbol", "company_name", "series", "listing_date", "industry"]].drop_duplicates("symbol")


def get_recent_ipos(days: int = 365, force_refresh: bool = False) -> pd.DataFrame:
    """Return NSE equities listed within the last `days` calendar days."""
    master = fetch_equity_master(force_refresh=force_refresh)
    if master.empty or master["listing_date"].isna().all():
        return master.iloc[0:0]
    cutoff = pd.Timestamp.now(tz=None) - pd.Timedelta(days=days)
    recent = master[master["listing_date"] >= cutoff].sort_values("listing_date", ascending=False)
    return recent.reset_index(drop=True)


def resolve_stock_symbol(query: str) -> str:
    """Resolve user-entered ticker or company name (e.g. 'tata steel' -> 'TATASTEEL')."""
    raw = str(query).strip().upper().replace(".NS", "")
    if not raw:
        return ""
    compact = re.sub(r"[^A-Z0-9&\-]", "", raw)
    master = fetch_equity_master(force_refresh=False)
    if master.empty:
        return compact

    syms = set(master["symbol"].astype(str).str.upper())
    if raw in syms:
        return raw
    if compact in syms:
        return compact

    # Search by company name (starts-with first, then contains)
    names_u = master["company_name"].astype(str).str.upper()
    starts = master[names_u.str.startswith(raw, na=False)]
    if not starts.empty:
        return str(starts.iloc[0]["symbol"])
    contains = master[names_u.str.contains(re.escape(raw), na=False)]
    if not contains.empty:
        return str(contains.iloc[0]["symbol"])
    return compact


# ---------------------------------------------------------------------------
# NSE Index Catalog & Constituents
# ---------------------------------------------------------------------------

def fetch_all_nse_indices_catalog(force_refresh: bool = False) -> pd.DataFrame:
    """Return catalog of all NSE indices from nseindia.com/api/allIndices with live quote."""
    cache_path = CONSTITUENT_CACHE_DIR / "all_indices.json"
    payload: dict[str, Any] | None = None

    if not force_refresh and _is_fresh(cache_path, max_age_hours=6.0):
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = None

    if payload is None:
        try:
            resp = requests.get(NSE_ALL_INDICES_URL, headers=DEFAULT_HEADERS, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("data"):
                payload = data
                cache_path.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            if cache_path.exists():
                try:
                    payload = json.loads(cache_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    payload = None

    if not payload or not payload.get("data"):
        return pd.DataFrame(
            [{"index_name": idx, "category": "CORE NSE INDICES", "last": np.nan, "percent_change": np.nan} for idx in CORE_NSE_INDICES]
        )

    rows = []
    for item in payload["data"]:
        name = str(item.get("index", "")).strip()
        if not name or name == "INDIA VIX":
            continue
        rows.append(
            {
                "index_name": name,
                "index_symbol": str(item.get("indexSymbol", name)).strip(),
                "category": str(item.get("key", "OTHER")).strip(),
                "open": pd.to_numeric(item.get("open"), errors="coerce"),
                "high": pd.to_numeric(item.get("high"), errors="coerce"),
                "low": pd.to_numeric(item.get("low"), errors="coerce"),
                "last": pd.to_numeric(item.get("last"), errors="coerce"),
                "percent_change": pd.to_numeric(item.get("percentChange"), errors="coerce"),
            }
        )
    df = pd.DataFrame(rows).drop_duplicates("index_name").reset_index(drop=True)
    return df


def _parse_constituent_csv(csv_text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.strip() for c in df.columns]
    sym_col = next((c for c in df.columns if c.upper() in {"SYMBOL", "SYMBOLS"}), None)
    if not sym_col:
        return pd.DataFrame()
    name_col = next((c for c in df.columns if "COMPANY" in c.upper() or "NAME" in c.upper()), sym_col)
    ind_col = next((c for c in df.columns if "INDUSTRY" in c.upper() or "SECTOR" in c.upper()), None)

    out = pd.DataFrame()
    out["symbol"] = df[sym_col].astype(str).str.strip()
    out = out[out["symbol"].ne("") & ~out["symbol"].str.contains("DUMMY", case=False, na=False)].copy()
    out["yf_symbol"] = out["symbol"] + ".NS"
    out["company_name"] = df.loc[out.index, name_col].astype(str).str.strip()
    out["industry"] = df.loc[out.index, ind_col].astype(str).str.strip() if ind_col else ""
    return out.drop_duplicates("symbol").reset_index(drop=True)


def save_custom_constituent_csv(index_name: str, csv_bytes: bytes) -> pd.DataFrame:
    """Persist a user-uploaded NSE constituent CSV as local fallback/override."""
    text = csv_bytes.decode("utf-8", errors="ignore")
    parsed = _parse_constituent_csv(text)
    if parsed.empty:
        raise ValueError("Uploaded CSV must contain a 'Symbol' column with NSE ticker symbols.")
    out_path = CUSTOM_CSV_DIR / f"{_safe_slug(index_name)}.csv"
    out_path.write_text(text, encoding="utf-8")
    return parsed


def load_watchlist() -> list[str]:
    if not WATCHLIST_FILE.exists():
        default = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "TATAMOTORS", "LT", "TRENT", "BEL"]
        WATCHLIST_FILE.write_text(json.dumps(default, indent=2), encoding="utf-8")
        return default
    try:
        items = json.loads(WATCHLIST_FILE.read_text(encoding="utf-8"))
        return [str(s).strip().upper().replace(".NS", "") for s in items if str(s).strip()]
    except Exception:
        return []


def save_watchlist(symbols: list[str]) -> list[str]:
    cleaned = []
    seen = set()
    for sym in symbols:
        s = str(sym).strip().upper().replace(".NS", "")
        if s and s not in seen:
            seen.add(s)
            cleaned.append(s)
    WATCHLIST_FILE.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    return cleaned


def _candidate_niftyindices_urls(index_name: str) -> list[str]:
    urls: list[str] = []
    upper = index_name.upper().strip()
    if upper in NIFTYINDICES_CSV_MAP:
        urls.append(NIFTYINDICES_CSV_MAP[upper])
    compact = re.sub(r"[^a-z0-9]", "", index_name.lower())
    underscored = re.sub(r"[^a-z0-9]+", "_", index_name.lower()).strip("_")
    urls.extend(
        [
            f"https://www.niftyindices.com/IndexConstituent/ind_{compact}list.csv",
            f"https://www.niftyindices.com/IndexConstituent/ind_{compact}_list.csv",
            f"https://www.niftyindices.com/IndexConstituent/ind_{underscored}list.csv",
            f"https://www.niftyindices.com/IndexConstituent/ind_{underscored}_list.csv",
        ]
    )
    return list(dict.fromkeys(urls))


def get_index_constituents(
    universe_name: str,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Resolve constituent stocks for an index, All-NSE/IPO master, or Watchlist.

    Returns (constituents_df, source_note).
    """
    upper = universe_name.upper().strip()

    if upper in {"NIFTY 50 + NIFTY NEXT 50 (COMBINED)", "NIFTY 50 + NIFTY NEXT 50"}:
        df50, src50 = get_index_constituents("NIFTY 50", force_refresh=force_refresh)
        dfnx, srcnx = get_index_constituents("NIFTY NEXT 50", force_refresh=force_refresh)
        frames = []
        if not df50.empty:
            d1 = df50.copy()
            d1["source_universe"] = "NIFTY 50"
            frames.append(d1)
        if not dfnx.empty:
            d2 = dfnx.copy()
            d2["source_universe"] = "NIFTY NEXT 50"
            frames.append(d2)
        if not frames:
            return pd.DataFrame(), "Could not load NIFTY 50 + NIFTY NEXT 50 constituents."
        comb = pd.concat(frames, ignore_index=True).drop_duplicates("symbol", keep="first").reset_index(drop=True)
        return comb, f"Combined: NIFTY 50 ({src50}) + NIFTY NEXT 50 ({srcnx})"

    if upper == "ALL NSE + NEW IPOs (EQUITY_L)":
        master = fetch_equity_master(force_refresh=force_refresh)
        return master, "EQUITY_L.csv (All Active NSE Equities + New IPOs)"

    if upper == "CUSTOM WATCHLIST":
        syms = load_watchlist()
        master = fetch_equity_master(force_refresh=False)
        master_map = master.set_index("symbol").to_dict("index") if not master.empty else {}
        rows = []
        for s in syms:
            meta = master_map.get(s, {})
            rows.append(
                {
                    "symbol": s,
                    "yf_symbol": f"{s}.NS",
                    "company_name": meta.get("company_name", s),
                    "industry": meta.get("industry", ""),
                    "listing_date": meta.get("listing_date", pd.NaT),
                }
            )
        return pd.DataFrame(rows), "Custom Watchlist"

    custom_path = CUSTOM_CSV_DIR / f"{_safe_slug(upper)}.csv"
    cache_path = CONSTITUENT_CACHE_DIR / f"{_safe_slug(upper)}.csv"
    df = pd.DataFrame()
    source_note = ""

    # 1. User-uploaded override CSV
    if custom_path.exists():
        df = _parse_constituent_csv(custom_path.read_text(encoding="utf-8", errors="ignore"))
        source_note = f"Custom CSV ({custom_path.name})"

    # 2. Fresh cached CSV
    if df.empty and not force_refresh and _is_fresh(cache_path, max_age_hours=24.0 * 7):
        df = _parse_constituent_csv(cache_path.read_text(encoding="utf-8", errors="ignore"))
        source_note = "Cached NSE Constituent List"

    # 3. Fetch live from niftyindices.com
    if df.empty:
        for url in _candidate_niftyindices_urls(upper):
            try:
                resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=12)
                if resp.status_code == 200 and "Symbol" in resp.text[:300]:
                    parsed = _parse_constituent_csv(resp.text)
                    if not parsed.empty:
                        cache_path.write_text(resp.text, encoding="utf-8")
                        df = parsed
                        source_note = f"NiftyIndices Live CSV ({url.rsplit('/', 1)[-1]})"
                        break
            except requests.RequestException:
                continue

    # 4. Fallback to stale cache if offline
    if df.empty and cache_path.exists():
        df = _parse_constituent_csv(cache_path.read_text(encoding="utf-8", errors="ignore"))
        source_note = "Cached NSE Constituent List (Offline Fallback)"

    if df.empty:
        return df, f"Could not auto-fetch constituents for '{universe_name}'. Upload CSV in Data & Alerts tab."

    # Enrich with official listing dates from EQUITY_L.csv
    master = fetch_equity_master(force_refresh=False)
    if not master.empty:
        ld_map = master.set_index("symbol")["listing_date"].to_dict()
        df["listing_date"] = df["symbol"].map(ld_map)
    else:
        df["listing_date"] = pd.NaT

    return df, source_note


# ---------------------------------------------------------------------------
# Incremental Daily OHLCV Cache — Stocks (.NS)
# ---------------------------------------------------------------------------

def _normalize_ohlc_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume", "Turnover"] if c in out.columns]
    out = out[cols].copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_convert(IST).tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    out["Volume"] = out["Volume"].fillna(0.0)
    return out


def _ensure_split_only_cache_version() -> None:
    """Invalidate legacy dividend-adjusted stock parquet cache when switching to split-only OHLC."""
    marker = STOCK_CACHE_DIR / ".cache_mode_v2_split_only"
    if not marker.exists():
        for p in STOCK_CACHE_DIR.glob("*.parquet"):
            try:
                p.unlink()
            except OSError:
                pass
        marker.write_text("auto_adjust=False", encoding="utf-8")


_ensure_split_only_cache_version()


def _cache_truncated_for_years(cached: pd.DataFrame, requested_years: int) -> bool:
    """Return True when a fresh 10Y cache sits near the 10Y cutoff and a caller requests >10Y (e.g., 15Y backtest)."""
    if cached.empty or requested_years <= 10:
        return False
    span_years = (pd.Timestamp(cached.index.max()) - pd.Timestamp(cached.index.min())).days / 365.25
    return 9.2 <= span_years < (float(requested_years) - 1.5)


def _preserve_newer_valid_bars(fresh_df: pd.DataFrame, prev_df: pd.DataFrame) -> pd.DataFrame:
    """Keep newer valid daily bars from an existing cache if Yahoo drops/NaNs the latest day."""
    if fresh_df.empty or prev_df is None or prev_df.empty:
        return fresh_df
    fresh_max = pd.Timestamp(fresh_df.index.max())
    newer = prev_df[prev_df.index > fresh_max]
    if newer.empty:
        return fresh_df
    common = fresh_df.index.intersection(prev_df.index)
    if len(common) > 0:
        prev_close = prev_df.loc[common, "Close"]
        new_close = fresh_df.loc[common, "Close"]
        rel_diff = ((prev_close - new_close).abs() / prev_close.replace(0, np.nan)).max()
        if pd.notna(rel_diff) and rel_diff > 0.008:
            return fresh_df
    return pd.concat([fresh_df, newer]).sort_index()


_REQUIRED_OHLC_COLS = {"Open", "High", "Low", "Close"}
_REQUIRED_PATCH_COLS = {"symbol", "Date", "Open", "High", "Low", "Close", "Volume"}


def _load_bhavcopy_ohlcv_patch() -> dict[str, pd.DataFrame]:
    """Load recent NSE Bhavcopy daily OHLCV bars to fill Yahoo late-night NaN tail gaps."""
    bhav_dir = DATA_DIR / "bhavcopy"
    if not bhav_dir.exists():
        return {}
    csv_files = sorted(bhav_dir.glob("sec_bhavdata_full_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]
    if not csv_files:
        return {}

    patch_cache = bhav_dir / "recent_ohlcv_patch.parquet"
    newest_csv_mtime = max(p.stat().st_mtime for p in csv_files)
    patch_df = pd.DataFrame()
    if patch_cache.exists() and patch_cache.stat().st_mtime >= newest_csv_mtime:
        try:
            loaded_patch = pd.read_parquet(patch_cache)
            if _REQUIRED_PATCH_COLS.issubset(loaded_patch.columns):
                patch_df = loaded_patch
        except Exception:
            patch_df = pd.DataFrame()

    if patch_df.empty:
        frames: list[pd.DataFrame] = []
        for p in csv_files:
            try:
                raw = pd.read_csv(p)
                raw.columns = [c.strip() for c in raw.columns]
                if "SERIES" in raw.columns:
                    raw["SERIES"] = raw["SERIES"].astype(str).str.strip()
                    raw = raw[raw["SERIES"].isin(["EQ", "BE", "BZ"])].copy()
                if raw.empty or not {"SYMBOL", "DATE1", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE"}.issubset(raw.columns):
                    continue
                part = pd.DataFrame(
                    {
                        "symbol": raw["SYMBOL"].astype(str).str.strip(),
                        "Date": pd.to_datetime(raw["DATE1"].astype(str).str.strip(), format="%d-%b-%Y", errors="coerce"),
                        "Open": pd.to_numeric(raw["OPEN_PRICE"], errors="coerce"),
                        "High": pd.to_numeric(raw["HIGH_PRICE"], errors="coerce"),
                        "Low": pd.to_numeric(raw["LOW_PRICE"], errors="coerce"),
                        "Close": pd.to_numeric(raw["CLOSE_PRICE"], errors="coerce"),
                        "Volume": pd.to_numeric(raw.get("TTL_TRD_QNTY", 0.0), errors="coerce").fillna(0.0),
                        "_pri": raw["SERIES"].eq("EQ").astype(int) if "SERIES" in raw.columns else 1,
                    }
                ).dropna(subset=["symbol", "Date", "Open", "High", "Low", "Close"])
                if not part.empty:
                    frames.append(part)
            except Exception:
                continue
        if not frames:
            return {}
        patch_df = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["symbol", "Date", "_pri"])
            .drop_duplicates(subset=["symbol", "Date"], keep="last")
            .drop(columns=["_pri"])
            .reset_index(drop=True)
        )
        try:
            patch_df.to_parquet(patch_cache, index=False)
        except Exception:
            pass

    out: dict[str, pd.DataFrame] = {}
    for sym, grp in patch_df.groupby("symbol", sort=False):
        gdf = grp.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
        gdf.index = pd.to_datetime(gdf.index).tz_localize(None)
        out[str(sym)] = gdf
    return out


def _apply_bhavcopy_tail_patch(
    clean_sym: str,
    df: pd.DataFrame,
    patch_map: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Append any strictly newer official NSE Bhavcopy daily bars missing from Yahoo OHLCV."""
    if df is None or df.empty:
        return df, False
    df_max = pd.Timestamp(df.index.max())
    if patch_map is None and df_max.date() >= latest_completed_nse_session():
        return df, False
    pmap = patch_map if patch_map is not None else _load_bhavcopy_ohlcv_patch()
    patch = pmap.get(clean_sym)
    if patch is None or patch.empty:
        return df, False
    newer = patch[patch.index > df_max]
    if newer.empty:
        return df, False
    common = df.index.intersection(patch.index)
    if len(common) > 0:
        rel_diff = ((df.loc[common, "Close"] - patch.loc[common, "Close"]).abs() / df.loc[common, "Close"].replace(0, np.nan)).max()
        if pd.notna(rel_diff) and rel_diff > 0.05:
            return df, False
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    merged = pd.concat([df, newer[cols]]).sort_index()
    return merged[~merged.index.duplicated(keep="last")], True


def _is_cache_current_for_session(df: pd.DataFrame, cache_path: Path, max_age_hours: float) -> bool:
    """Return True instantaneously if cache already contains the latest completed NSE session
    while the market is closed (off-hours / weekend / holiday), else fall back to mtime age.
    """
    if _is_fresh(cache_path, max_age_hours=max_age_hours):
        return True
    if df is None or df.empty:
        return False
    try:
        now_ist = datetime.now(IST)
        # Market hours (with small post-close buffer): Mon-Fri 09:15 -> 15:50 IST
        in_market = now_ist.weekday() < 5 and (9 * 60 + 15) <= (now_ist.hour * 60 + now_ist.minute) <= (15 * 60 + 50)
        if not in_market:
            last_cached_d = pd.Timestamp(df.index.max()).date()
            if last_cached_d >= latest_completed_nse_session(now_ist):
                return True
    except Exception:
        pass
    return False


def fetch_stock_ohlc(
    symbol: str,
    years: int = 10,
    force_refresh: bool = False,
    stale_hours: float = 0.05,
) -> pd.DataFrame:
    """Fetch daily split-adjusted OHLCV (non-dividend-adjusted, matching TradingView) via Parquet cache."""
    clean_sym = symbol.upper().strip().replace(".NS", "")
    yf_sym = f"{clean_sym}.NS"
    cache_path = STOCK_CACHE_DIR / f"{clean_sym}.parquet"

    def _finalize(out_df: pd.DataFrame) -> pd.DataFrame:
        patched_df, changed = _apply_bhavcopy_tail_patch(clean_sym, out_df)
        if changed and not patched_df.empty:
            try:
                patched_df.to_parquet(cache_path)
            except Exception:
                pass
        return patched_df

    existing_cached = pd.DataFrame()
    cached = pd.DataFrame()
    if cache_path.exists():
        try:
            loaded_cached = pd.read_parquet(cache_path)
            if _REQUIRED_OHLC_COLS.issubset(loaded_cached.columns):
                existing_cached = loaded_cached
        except Exception:
            existing_cached = pd.DataFrame()
    if not existing_cached.empty and not force_refresh:
        if not _cache_truncated_for_years(existing_cached, years):
            cached = existing_cached
            if _is_cache_current_for_session(cached, cache_path, max_age_hours=stale_hours):
                return _finalize(cached)

    # Try incremental update with corporate-action check on overlap
    if not cached.empty and not force_refresh:
        last_dt = pd.Timestamp(cached.index.max())
        overlap_start = (last_dt - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        try:
            inc = yf.Ticker(yf_sym).history(start=overlap_start, auto_adjust=False, actions=False)
            inc = _normalize_ohlc_df(inc)
            if not inc.empty:
                common = cached.index.intersection(inc.index)
                corp_action_shift = False
                if len(common) > 0:
                    prev_close = cached.loc[common, "Close"]
                    new_close = inc.loc[common, "Close"]
                    rel_diff = ((prev_close - new_close).abs() / prev_close.replace(0, np.nan)).max()
                    if pd.notna(rel_diff) and rel_diff > 0.008:
                        corp_action_shift = True

                if not corp_action_shift:
                    merged = pd.concat([cached[~cached.index.isin(inc.index)], inc]).sort_index()
                    merged.to_parquet(cache_path)
                    return _finalize(merged)
        except Exception:
            if not cached.empty:
                return _finalize(cached)

    # Full fetch (new ticker, force refresh, or post-split adjustment)
    try:
        full = yf.Ticker(yf_sym).history(period=f"{years}y", auto_adjust=False, actions=False)
        full = _normalize_ohlc_df(full)
        if not full.empty:
            full = _preserve_newer_valid_bars(full, existing_cached)
            full.to_parquet(cache_path)
            return _finalize(full)
    except Exception:
        pass

    return _finalize(cached if not cached.empty else existing_cached)


def prefetch_stocks_parallel(
    symbols: list[str],
    years: int = 10,
    force_refresh: bool = False,
    stale_hours: float = 0.05,
    batch_size: int = 25,
    progress_cb: Any = None,
) -> dict[str, pd.DataFrame]:
    """Load stock OHLCV from Parquet cache and batch-fetch stale/missing tickers via yf.download."""
    results: dict[str, pd.DataFrame] = {}
    cleaned = [str(s).upper().strip().replace(".NS", "") for s in symbols if str(s).strip()]
    total = len(cleaned)
    if total == 0:
        return results

    need_full: list[str] = []
    need_inc: list[str] = []
    cached_map: dict[str, pd.DataFrame] = {}
    done = 0

    for sym in cleaned:
        cache_path = STOCK_CACHE_DIR / f"{sym}.parquet"
        cached = pd.DataFrame()
        if cache_path.exists() and not force_refresh:
            try:
                loaded_cached = pd.read_parquet(cache_path)
                if _REQUIRED_OHLC_COLS.issubset(loaded_cached.columns) and not _cache_truncated_for_years(loaded_cached, years):
                    cached = loaded_cached
            except Exception:
                cached = pd.DataFrame()
        if not cached.empty and not force_refresh and _is_cache_current_for_session(cached, cache_path, max_age_hours=stale_hours):
            results[sym] = cached
            done += 1
            if progress_cb is not None:
                progress_cb(done, total, sym)
        elif not cached.empty and not force_refresh:
            cached_map[sym] = cached
            need_inc.append(sym)
        else:
            need_full.append(sym)

    # Batch incremental updates
    if need_inc:
        earliest_overlap = min(
            (pd.Timestamp(cached_map[s].index.max()) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            for s in need_inc
        )
        for i in range(0, len(need_inc), batch_size):
            chunk = need_inc[i : i + batch_size]
            yf_syms = [f"{s}.NS" for s in chunk]
            try:
                raw = yf.download(
                    yf_syms,
                    start=earliest_overlap,
                    group_by="ticker",
                    auto_adjust=False,
                    actions=False,
                    progress=False,
                    threads=True,
                )
            except Exception:
                raw = pd.DataFrame()

            for sym in chunk:
                yf_sym = f"{sym}.NS"
                cached = cached_map[sym]
                sub = pd.DataFrame()
                if not raw.empty:
                    if len(chunk) == 1 and not isinstance(raw.columns, pd.MultiIndex):
                        sub = raw
                    elif isinstance(raw.columns, pd.MultiIndex) and yf_sym in raw.columns.get_level_values(0):
                        sub = raw[yf_sym]
                inc = _normalize_ohlc_df(sub)
                if not inc.empty:
                    common = cached.index.intersection(inc.index)
                    corp_shift = False
                    if len(common) > 0:
                        rel_diff = (
                            (cached.loc[common, "Close"] - inc.loc[common, "Close"]).abs()
                            / cached.loc[common, "Close"].replace(0, np.nan)
                        ).max()
                        if pd.notna(rel_diff) and rel_diff > 0.008:
                            corp_shift = True
                    if corp_shift:
                        need_full.append(sym)
                        continue
                    merged = pd.concat([cached[~cached.index.isin(inc.index)], inc]).sort_index()
                    merged.to_parquet(STOCK_CACHE_DIR / f"{sym}.parquet")
                    results[sym] = merged
                else:
                    results[sym] = cached
                done += 1
                if progress_cb is not None:
                    progress_cb(done, total, sym)

    # Batch full 10y downloads (prevents Yahoo rate-limiting vs many raw threads)
    for i in range(0, len(need_full), batch_size):
        chunk = need_full[i : i + batch_size]
        yf_syms = [f"{s}.NS" for s in chunk]
        try:
            raw = yf.download(
                yf_syms,
                period=f"{years}y",
                group_by="ticker",
                auto_adjust=False,
                actions=False,
                progress=False,
                threads=True,
            )
        except Exception:
            raw = pd.DataFrame()

        for sym in chunk:
            yf_sym = f"{sym}.NS"
            sub = pd.DataFrame()
            if not raw.empty:
                if len(chunk) == 1 and not isinstance(raw.columns, pd.MultiIndex):
                    sub = raw
                elif isinstance(raw.columns, pd.MultiIndex) and yf_sym in raw.columns.get_level_values(0):
                    sub = raw[yf_sym]
            full = _normalize_ohlc_df(sub)
            if full.empty:
                # Single-ticker fallback for any straggler
                full = fetch_stock_ohlc(sym, years=years, force_refresh=True)
            else:
                prev_path = STOCK_CACHE_DIR / f"{sym}.parquet"
                if prev_path.exists():
                    try:
                        full = _preserve_newer_valid_bars(full, pd.read_parquet(prev_path))
                    except Exception:
                        pass
                full.to_parquet(prev_path)
            results[sym] = full
            done += 1
            if progress_cb is not None:
                progress_cb(done, total, sym)

    patch_map = _load_bhavcopy_ohlcv_patch()
    if patch_map:
        for sym, df_val in list(results.items()):
            patched_df, changed = _apply_bhavcopy_tail_patch(sym, df_val, patch_map=patch_map)
            if changed and not patched_df.empty:
                results[sym] = patched_df
                try:
                    patched_df.to_parquet(STOCK_CACHE_DIR / f"{sym}.parquet")
                except Exception:
                    pass

    return results


# ---------------------------------------------------------------------------
# Incremental Daily OHLCV Cache — NSE Indices
# ---------------------------------------------------------------------------

def _fetch_nse_single_window(
    sess: requests.Session,
    index_name: str,
    win_start: date,
    win_end: date,
) -> list[dict[str, Any]]:
    params = {
        "indexType": index_name,
        "from": win_start.strftime("%d-%m-%Y"),
        "to": win_end.strftime("%d-%m-%Y"),
    }
    try:
        resp = sess.get(NSE_INDEX_HISTORY_URL, params=params, timeout=12)
        if resp.status_code != 200:
            return []
        rows = resp.json().get("data") or []
        # NSE caps indicesHistory at ~70 rows per request; split automatically if near cap
        if len(rows) >= 68 and (win_end - win_start).days > 14:
            mid = win_start + timedelta(days=(win_end - win_start).days // 2)
            return _fetch_nse_single_window(sess, index_name, win_start, mid) + _fetch_nse_single_window(
                sess, index_name, mid + timedelta(days=1), win_end
            )
        return rows
    except Exception:
        return []


def _fetch_nse_index_history_chunked(
    index_name: str,
    start_date: date,
    end_date: date,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    sess = session or _nse_session()
    windows: list[tuple[date, date]] = []
    cur_start = start_date
    while cur_start <= end_date:
        # 85 calendar days <= ~60 trading days, safely below NSE's 70-row cap
        cur_end = min(cur_start + timedelta(days=84), end_date)
        windows.append((cur_start, cur_end))
        cur_start = cur_end + timedelta(days=1)

    all_rows: list[dict[str, Any]] = []
    if len(windows) <= 3:
        for w_s, w_e in windows:
            all_rows.extend(_fetch_nse_single_window(sess, index_name, w_s, w_e))
    else:
        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = [pool.submit(_fetch_nse_single_window, sess, index_name, w_s, w_e) for w_s, w_e in windows]
            for fut in as_completed(futs):
                try:
                    all_rows.extend(fut.result())
                except Exception:
                    pass

    if not all_rows:
        return pd.DataFrame()

    chunk = pd.DataFrame(all_rows)
    parsed = pd.DataFrame(
        {
            "Date": pd.to_datetime(chunk["EOD_TIMESTAMP"], format="%d-%b-%Y", errors="coerce"),
            "Open": pd.to_numeric(chunk["EOD_OPEN_INDEX_VAL"], errors="coerce"),
            "High": pd.to_numeric(chunk["EOD_HIGH_INDEX_VAL"], errors="coerce"),
            "Low": pd.to_numeric(chunk["EOD_LOW_INDEX_VAL"], errors="coerce"),
            "Close": pd.to_numeric(chunk["EOD_CLOSE_INDEX_VAL"], errors="coerce"),
            "Volume": pd.to_numeric(chunk.get("HIT_TRADED_QTY", 0.0), errors="coerce").fillna(0.0),
            "Turnover": pd.to_numeric(chunk.get("HIT_TURN_OVER", 0.0), errors="coerce").fillna(0.0),
        }
    ).dropna(subset=["Date", "Open", "High", "Low", "Close"])
    if parsed.empty:
        return pd.DataFrame()
    combined = parsed.set_index("Date").sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def fetch_index_ohlc(
    index_name: str,
    years: int = 10,
    force_refresh: bool = False,
    stale_hours: float = 0.05,
    nse_session: requests.Session | None = None,
    live_quote_row: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Fetch daily OHLC (+ NSE constituent qty/turnover when available) for any NSE index."""
    upper = index_name.upper().strip()
    cache_path = INDEX_CACHE_DIR / f"{_safe_slug(upper)}.parquet"

    cached = pd.DataFrame()
    if cache_path.exists() and not force_refresh:
        try:
            loaded_cached = pd.read_parquet(cache_path)
            if _REQUIRED_OHLC_COLS.issubset(loaded_cached.columns):
                cached = loaded_cached
            # Detect old sparse cache (<150 rows/year) and treat as stale
            span_years = max(1.0, (cached.index.max() - cached.index.min()).days / 365.25) if not cached.empty else 0.0
            is_sparse = not cached.empty and span_years >= 2.0 and (len(cached) / span_years) < 160
            if is_sparse or _cache_truncated_for_years(cached, years):
                cached = pd.DataFrame()
            elif _is_cache_current_for_session(cached, cache_path, max_age_hours=stale_hours) and not cached.empty:
                return cached
        except Exception:
            cached = pd.DataFrame()

    today_ist = datetime.now(IST).date()
    start_dt = today_ist - timedelta(days=years * 365 + 30)
    if not cached.empty and not force_refresh:
        start_dt = max(start_dt, cached.index.max().date() - timedelta(days=7))

    inc = pd.DataFrame()
    # Fast path on initial 10y build when Yahoo ticker exists + enrich recent 2y with NSE turnover
    if cached.empty and upper in YAHOO_INDEX_TICKERS:
        try:
            yf_df = yf.Ticker(YAHOO_INDEX_TICKERS[upper]).history(period=f"{years}y", auto_adjust=False)
            inc = _normalize_ohlc_df(yf_df)
        except Exception:
            inc = pd.DataFrame()
        nse_recent = _fetch_nse_index_history_chunked(
            upper,
            max(start_dt, today_ist - timedelta(days=400)),
            today_ist,
            session=nse_session,
        )
        if not nse_recent.empty:
            inc = pd.concat([inc[~inc.index.isin(nse_recent.index)], nse_recent]).sort_index() if not inc.empty else nse_recent
    else:
        inc = _fetch_nse_index_history_chunked(upper, start_dt, today_ist, session=nse_session)

    # Append live quote from allIndices if NSE historical EOD doesn't include today yet
    if live_quote_row and pd.notna(live_quote_row.get("last")):
        q_dt = pd.Timestamp(today_ist)
        if (inc.empty or q_dt not in inc.index) and today_ist.weekday() < 5:
            q_open = live_quote_row.get("open")
            q_high = live_quote_row.get("high")
            q_low = live_quote_row.get("low")
            q_last = live_quote_row.get("last")
            if pd.notna(q_open) and pd.notna(q_high) and pd.notna(q_low):
                live_row = pd.DataFrame(
                    {
                        "Open": [float(q_open)],
                        "High": [float(q_high)],
                        "Low": [float(q_low)],
                        "Close": [float(q_last)],
                        "Volume": [0.0],
                        "Turnover": [0.0],
                    },
                    index=pd.DatetimeIndex([q_dt], name="Date"),
                )
                inc = pd.concat([inc, live_row]) if not inc.empty else live_row

    # Fallback to Yahoo Finance index ticker if NSE returned nothing
    if inc.empty and cached.empty and upper in YAHOO_INDEX_TICKERS:
        try:
            yf_df = yf.Ticker(YAHOO_INDEX_TICKERS[upper]).history(period=f"{years}y", auto_adjust=False)
            inc = _normalize_ohlc_df(yf_df)
        except Exception:
            pass

    if not inc.empty:
        merged = pd.concat([cached[~cached.index.isin(inc.index)], inc]).sort_index() if not cached.empty else inc
        merged = _normalize_ohlc_df(merged)
        if not merged.empty:
            merged.to_parquet(cache_path)
            return merged

    return cached


# ---------------------------------------------------------------------------
# Weekly Resampling (Completed W-FRI vs. Live Partial Week)
# ---------------------------------------------------------------------------

def build_weekly_bars(
    daily_df: pd.DataFrame,
    now_ist: datetime | None = None,
) -> tuple[pd.DataFrame, bool, float]:
    """Resample daily OHLCV into weekly (W-FRI) bars.

    Returns:
        weekly_df: Weekly OHLCV with `TradingDays` and `IsClosed` columns.
        has_live_bar: True if the final weekly bar is still open (intra-week).
        live_pace_ratio: Elapsed fraction of trading week (TradingDays / 5.0) for Pace RVOL.
    """
    if daily_df is None or daily_df.empty:
        return pd.DataFrame(), False, 1.0

    df = daily_df.copy()
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()].sort_index()
    if df.empty:
        return pd.DataFrame(), False, 1.0

    agg: dict[str, str] = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    if "Turnover" in df.columns:
        agg["Turnover"] = "sum"

    weekly = df.resample("W-FRI").agg(agg)
    day_counts = df["Close"].resample("W-FRI").count()
    weekly["TradingDays"] = day_counts
    weekly = weekly.dropna(subset=["Open", "High", "Low", "Close"])
    weekly = weekly[weekly["TradingDays"] > 0].copy()

    if weekly.empty:
        return weekly, False, 1.0

    now = now_ist or datetime.now(IST)
    today_d = now.date()
    market_closed_today = (now.hour, now.minute) >= (15, 30)

    last_daily_d = df.index[-1].date()
    last_week_fri = weekly.index[-1].date()
    holidays = fetch_nse_trading_holidays(force_refresh=False)
    eff_close_d, _ = effective_week_close_date(last_week_fri, holidays)
    latest_done_d = latest_completed_nse_session(now_ist=now, holidays=holidays)
    wall_past_close = (today_d > eff_close_d) or (today_d == eff_close_d and market_closed_today)
    has_final_day_data = last_daily_d >= eff_close_d
    is_stale_final_week = bool((wall_past_close and not has_final_day_data) or (last_daily_d < latest_done_d))
    is_live_week = (not wall_past_close) or is_stale_final_week

    weekly["IsClosed"] = True
    if is_live_week:
        weekly.iloc[-1, weekly.columns.get_loc("IsClosed")] = False
        days_elapsed = max(int(weekly["TradingDays"].iloc[-1]), 1)
        week_mon = last_week_fri - timedelta(days=last_week_fri.weekday())
        expected_tdays = sum(1 for k in range(5) if (week_mon + timedelta(days=k)) not in holidays)
        pace_ratio = min(days_elapsed / float(max(expected_tdays, 1)), 1.0)
    else:
        pace_ratio = 1.0

    weekly.attrs["last_daily_date"] = last_daily_d.isoformat()
    weekly.attrs["effective_week_close_date"] = eff_close_d.isoformat()
    weekly.attrs["latest_completed_session"] = latest_done_d.isoformat()
    weekly.attrs["is_stale_final_week"] = is_stale_final_week
    return weekly, is_live_week, pace_ratio


def _easter_sunday(year: int) -> date:
    """Compute Gregorian Easter Sunday for any year (Meeus/Jones/Butcher algorithm)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _dynamic_fallback_holidays_for_year(year: int) -> dict[date, str]:
    """Generate guaranteed fixed Indian national holidays + Good Friday for any future year."""
    good_friday = _easter_sunday(year) - timedelta(days=2)
    return {
        date(year, 1, 26): "Republic Day",
        good_friday: "Good Friday",
        date(year, 5, 1): "Maharashtra Day",
        date(year, 8, 15): "Independence Day",
        date(year, 10, 2): "Mahatma Gandhi Jayanti",
        date(year, 12, 25): "Christmas",
    }


_FALLBACK_NSE_HOLIDAYS: dict[date, str] = {
    date(2026, 4, 3): "Good Friday",
    date(2026, 5, 1): "Maharashtra Day",
    date(2026, 6, 26): "Muharram",
    date(2026, 10, 2): "Mahatma Gandhi Jayanti",
    date(2026, 12, 25): "Christmas",
    date(2027, 1, 26): "Republic Day",
    date(2027, 3, 26): "Good Friday",
    date(2027, 5, 1): "Maharashtra Day",
    date(2027, 10, 2): "Mahatma Gandhi Jayanti",
    date(2027, 12, 25): "Christmas",
}
_HOLIDAY_CACHE: tuple[float, dict[date, str], bool] | None = None


def get_holiday_source_status() -> tuple[bool, str]:
    """Return (using_fallback, status_note) for the active NSE trading holiday calendar."""
    if _HOLIDAY_CACHE is not None and _HOLIDAY_CACHE[2]:
        return (
            True,
            "Using offline fallback NSE holiday calendar (movable holidays like Holi/Diwali/Eid may be missing if NSE API is unreachable).",
        )
    return False, "Live/cached NSE Capital Market holiday calendar active."


def fetch_nse_trading_holidays(force_refresh: bool = False, max_age_hours: float = 168.0) -> dict[date, str]:
    """Fetch and cache NSE Capital Market (CM) equity trading holidays dynamically across years."""
    global _HOLIDAY_CACHE
    now_ts = time.time()
    cur_year = datetime.now(IST).year
    if not force_refresh and _HOLIDAY_CACHE is not None and (now_ts - _HOLIDAY_CACHE[0]) <= 21600.0:
        cached_map = _HOLIDAY_CACHE[1]
        if any(d.year >= cur_year for d in cached_map):
            return dict(cached_map)

    cache_path = CONSTITUENT_CACHE_DIR / "nse_holidays_cm.json"
    out: dict[date, str] = dict(_FALLBACK_NSE_HOLIDAYS)
    for yr in range(2026, cur_year + 2):
        out.update(_dynamic_fallback_holidays_for_year(yr))
    loaded_fresh = False

    if not force_refresh and _is_fresh(cache_path, max_age_hours=max_age_hours):
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cached_dates = [date.fromisoformat(str(k)) for k in raw.keys()]
                for k, v in raw.items():
                    out[date.fromisoformat(str(k))] = str(v)
                # Auto-refresh as soon as a new calendar year starts if cache lacks that year
                if any(d.year >= cur_year for d in cached_dates):
                    loaded_fresh = True
        except Exception:
            loaded_fresh = False

    used_fallback = not loaded_fresh
    if not loaded_fresh:
        try:
            sess = _nse_session()
            resp = sess.get("https://www.nseindia.com/api/holiday-master?type=trading", timeout=10)
            if resp.status_code == 200:
                cm_rows = resp.json().get("CM") or []
                fetched: dict[str, str] = {}
                for row in cm_rows:
                    dt_str = str(row.get("tradingDate") or "").strip()
                    desc = str(row.get("description") or "NSE Holiday").strip()
                    try:
                        parsed_d = datetime.strptime(dt_str, "%d-%b-%Y").date()
                        out[parsed_d] = desc
                        fetched[parsed_d.isoformat()] = desc
                    except Exception:
                        continue
                if fetched:
                    used_fallback = False
                    try:
                        cache_path.write_text(json.dumps(fetched, indent=2), encoding="utf-8")
                    except Exception:
                        pass
        except Exception:
            pass

    _HOLIDAY_CACHE = (now_ts, dict(out), used_fallback)
    return out


def latest_completed_nse_session(
    now_ist: datetime | None = None,
    holidays: dict[date, str] | None = None,
) -> date:
    """Return the most recent NSE trading session whose close (15:30 IST) has passed."""
    now = now_ist or datetime.now(IST)
    hols = holidays if holidays is not None else fetch_nse_trading_holidays(force_refresh=False)
    cur = now.date()
    market_closed_today = (now.hour, now.minute) >= (15, 30)
    if cur.weekday() >= 5 or cur in hols or not market_closed_today:
        cur = cur - timedelta(days=1)
    while cur.weekday() >= 5 or cur in hols:
        cur = cur - timedelta(days=1)
    return cur


def effective_week_close_date(
    week_fri: date,
    holidays: dict[date, str] | None = None,
) -> tuple[date, str | None]:
    """Return the actual final NSE trading day for the week ending `week_fri` (e.g. Thursday if Friday is a holiday)."""
    hols = holidays if holidays is not None else fetch_nse_trading_holidays(force_refresh=False)
    skipped_desc: str | None = hols.get(week_fri)
    cur = week_fri
    week_mon = week_fri - timedelta(days=week_fri.weekday())
    while cur > week_mon and cur in hols:
        if skipped_desc is None:
            skipped_desc = hols.get(cur)
        cur = cur - timedelta(days=1)
    return cur, skipped_desc


def get_current_week_holiday_notice(now_ist: datetime | None = None) -> str | None:
    """Return a user-facing notice when this week's Friday is an NSE trading holiday."""
    now = now_ist or datetime.now(IST)
    today_d = now.date()
    if today_d.weekday() > 4:
        return None
    week_fri = today_d + timedelta(days=(4 - today_d.weekday()))
    hols = fetch_nse_trading_holidays(force_refresh=False)
    eff_d, hol_desc = effective_week_close_date(week_fri, hols)
    if eff_d < week_fri and hol_desc:
        when_lbl = "TODAY" if today_d == eff_d else eff_d.strftime("%A, %d %b")
        return (
            f"NSE Holiday Notice: Friday ({week_fri.strftime('%d %b')}, {hol_desc}) is closed — "
            f"{when_lbl} ({eff_d.strftime('%d %b')}) 3:15–3:30 PM IST is this week's final weekly candle close."
        )
    return None


def get_cache_stats() -> dict[str, Any]:
    """Summarize local Parquet and CSV cache state for Tab 4."""
    stock_files = list(STOCK_CACHE_DIR.glob("*.parquet"))
    index_files = list(INDEX_CACHE_DIR.glob("*.parquet"))
    total_bytes = sum(p.stat().st_size for p in stock_files + index_files)
    latest_mtime = max((p.stat().st_mtime for p in stock_files + index_files), default=0.0)
    return {
        "cached_stocks": len(stock_files),
        "cached_indices": len(index_files),
        "cache_size_mb": round(total_bytes / (1024 * 1024), 2),
        "last_updated": datetime.fromtimestamp(latest_mtime, IST).strftime("%d %b %Y %H:%M IST")
        if latest_mtime
        else "Never",
    }


def fetch_latest_weekly_delivery_map(force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    """Fetch recent NSE Bhavcopy files (up to last 5 trading days) and compute Delivery % per stock."""
    bhav_dir = DATA_DIR / "bhavcopy"
    bhav_dir.mkdir(parents=True, exist_ok=True)
    summary_cache = bhav_dir / "weekly_delivery_summary.parquet"

    if not force_refresh and _is_fresh(summary_cache, max_age_hours=12.0):
        try:
            sdf = pd.read_parquet(summary_cache)
            return sdf.set_index("symbol").to_dict("index")
        except Exception:
            pass

    today_ist = datetime.now(IST).date()
    frames: list[pd.DataFrame] = []
    seen_trade_dates: set[str] = set()

    for offset in range(0, 10):
        if len(seen_trade_dates) >= 5:
            break
        cand_date = today_ist - timedelta(days=offset)
        if cand_date.weekday() >= 5 and offset > 2:
            continue
        ddmmyyyy = cand_date.strftime("%d%m%Y")
        local_csv = bhav_dir / f"sec_bhavdata_full_{ddmmyyyy}.csv"
        raw_text: str | None = None

        if local_csv.exists() and not force_refresh:
            raw_text = local_csv.read_text(encoding="utf-8", errors="ignore")
        else:
            url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
            try:
                resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=10)
                if resp.status_code == 200 and "DELIV_PER" in resp.text[:300]:
                    raw_text = resp.text
                    local_csv.write_text(raw_text, encoding="utf-8")
            except requests.RequestException:
                pass

        if not raw_text:
            continue

        try:
            df = pd.read_csv(io.StringIO(raw_text))
            df.columns = [c.strip() for c in df.columns]
            if "SERIES" in df.columns:
                df["SERIES"] = df["SERIES"].astype(str).str.strip()
                df = df[df["SERIES"].isin(["EQ", "BE"])].copy()
            if df.empty or "DELIV_QTY" not in df.columns:
                continue
            df["DATE1"] = df["DATE1"].astype(str).str.strip()
            tdate = str(df["DATE1"].iloc[0])
            if tdate in seen_trade_dates:
                continue
            seen_trade_dates.add(tdate)

            sub = pd.DataFrame(
                {
                    "symbol": df["SYMBOL"].astype(str).str.strip(),
                    "trade_date": pd.to_datetime(df["DATE1"], format="%d-%b-%Y", errors="coerce"),
                    "qty": pd.to_numeric(df["TTL_TRD_QNTY"], errors="coerce").fillna(0.0),
                    "deliv_qty": pd.to_numeric(df["DELIV_QTY"], errors="coerce").fillna(0.0),
                    "deliv_per": pd.to_numeric(df["DELIV_PER"], errors="coerce"),
                }
            ).dropna(subset=["symbol", "trade_date"])
            frames.append(sub)
        except Exception:
            continue

    if not frames:
        return {}

    all_df = pd.concat(frames, ignore_index=True)
    # Keep only the most recent trading week (Mon-Fri of latest trade_date)
    latest_dt = all_df["trade_date"].max()
    week_monday = latest_dt - pd.Timedelta(days=latest_dt.weekday())
    week_df = all_df[all_df["trade_date"] >= week_monday].copy()
    if week_df.empty:
        week_df = all_df

    latest_rows = week_df[week_df["trade_date"] == latest_dt].set_index("symbol")["deliv_per"].to_dict()
    agg = week_df.groupby("symbol", as_index=False).agg(total_qty=("qty", "sum"), total_deliv=("deliv_qty", "sum"))
    agg["deliv_pct"] = np.where(agg["total_qty"] > 0, (agg["total_deliv"] / agg["total_qty"]) * 100.0, np.nan).round(1)
    agg["deliv_latest_pct"] = agg["symbol"].map(latest_rows).round(1)
    agg["deliv_date"] = latest_dt.strftime("%Y-%m-%d")

    out_df = agg[["symbol", "deliv_pct", "deliv_latest_pct", "deliv_date"]].dropna(subset=["deliv_pct"])
    if not out_df.empty:
        try:
            out_df.to_parquet(summary_cache, index=False)
        except Exception:
            pass
    return out_df.set_index("symbol").to_dict("index")


_EARNINGS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def fetch_upcoming_earnings_info(symbol: str, max_age_hours: float = 6.0) -> dict[str, Any]:
    """Return cached upcoming NSE earnings date info via yfinance calendar (safe on failure)."""
    clean_sym = str(symbol or "").upper().strip().replace(".NS", "")
    default: dict[str, Any] = {"earnings_date": None, "days_away": None, "earnings_within_7d": False}
    if not clean_sym:
        return default
    now_ts = time.time()
    cached_entry = _EARNINGS_CACHE.get(clean_sym)
    if cached_entry and (now_ts - cached_entry[0]) <= max_age_hours * 3600.0:
        return dict(cached_entry[1])

    res = dict(default)
    try:
        cal = getattr(yf.Ticker(f"{clean_sym}.NS"), "calendar", None)
        raw_dates: list[Any] = []
        if isinstance(cal, dict):
            raw_dates = list(cal.get("Earnings Date") or [])
        today_d = datetime.now(IST).date()
        future_dates: list[date] = []
        for item in raw_dates:
            try:
                dt_val = item.date() if isinstance(item, datetime) else (item if isinstance(item, date) else pd.Timestamp(item).date())
                if dt_val >= today_d:
                    future_dates.append(dt_val)
            except Exception:
                continue
        if future_dates:
            nxt = min(future_dates)
            days_away = int((nxt - today_d).days)
            res = {
                "earnings_date": nxt.isoformat(),
                "days_away": days_away,
                "earnings_within_7d": 0 <= days_away <= 7,
            }
    except Exception:
        pass

    _EARNINGS_CACHE[clean_sym] = (now_ts, dict(res))
    return res
