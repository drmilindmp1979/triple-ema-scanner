"""Central configuration, index universe catalog, and strategy defaults."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STOCK_CACHE_DIR = DATA_DIR / "ohlc_stocks"
INDEX_CACHE_DIR = DATA_DIR / "ohlc_indices"
CONSTITUENT_CACHE_DIR = DATA_DIR / "constituents"
CUSTOM_CSV_DIR = DATA_DIR / "custom_csv"
SETTINGS_FILE = DATA_DIR / "alert_settings.json"
WATCHLIST_FILE = DATA_DIR / "watchlists.json"
TRADES_FILE = DATA_DIR / "my_trades.json"
PORTFOLIO_CONFIG_FILE = DATA_DIR / "portfolio_config.json"

for _d in (
    DATA_DIR,
    STOCK_CACHE_DIR,
    INDEX_CACHE_DIR,
    CONSTITUENT_CACHE_DIR,
    CUSTOM_CSV_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# Strategy constants (strictly 50W, 100W, 200W EMAs)
EMA_PERIODS: tuple[int, ...] = (50, 100, 200)
DEFAULT_ZONE_PCT: float = 2.0  # ±2% around EMA
HYSTERESIS_EXIT_PCT: float = 5.0  # Must close outside ±5% for 2 consecutive weeks
HYSTERESIS_EXIT_WEEKS: int = 2
MIN_SWING_AWAY_PCT: float = 10.0  # AND achieve >= 10% excursion from EMA to close episode
PRIOR_TREND_WEEKS: int = 13  # ~3 months lookback before touch
RSI_PERIOD: int = 14
RVOL_WINDOW: int = 20
ATR_PERIOD: int = 14
CONFLUENCE_PCT: float = 2.5  # Two EMAs within 2.5% = confluence zone
ABNORMAL_GAP_PCT: float = 12.0  # Single-week jump/drop flag
INVALIDATION_BUFFER_PCT: float = 3.5  # Weekly close invalidation below EMA
HABIT_D_STEP1_PCT: float = 12.0  # Sweet Spot B: Book 50% at +12%
HABIT_D_TRAIL_PCT: float = 15.0  # Sweet Spot B: Trail remaining 50% at -15% from Peak (floor Entry)
POOL_DIVISOR: int = 4  # Pool / 4 = 25% allocation per Sniper trade (NIFTYBEES idle rotation)
DEFAULT_SNIPER_POOL_INR: float = 1000000.0  # Rs 10 Lakh Year-1 default pool
IDLE_PARK_VEHICLE: str = "NIFTYBEES"

# Locked Dual Strategy Playbooks (auto-selected & locked by Universe Dropdown)
STRATEGY_PROFILES: dict[str, dict[str, object]] = {
    "LARGE_NEXT50": {
        "key": "LARGE_NEXT50",
        "label": "NIFTY 50 / Next 50 Playbook",
        "zone_pct": 2.0,
        "min_swing_pct": 10.0,
        "step1_pct": 12.0,
        "trail_pct": 15.0,
        "pool_divisor": 4,
        "idle_vehicle": "NIFTYBEES",
        "catastrophe_sl_pct": 25.0,
    },
    "MIDCAP_150": {
        "key": "MIDCAP_150",
        "label": "NIFTY MIDCAP 150 Playbook",
        "zone_pct": 3.0,
        "min_swing_pct": 18.0,
        "step1_pct": 13.0,
        "trail_pct": 20.0,
        "pool_divisor": 5,
        "idle_vehicle": "MID150BEES",
        "catastrophe_sl_pct": 28.0,
    },
}


def get_strategy_profile(universe_name: str | None = None) -> dict[str, object]:
    """Return the locked playbook parameters for the selected universe."""
    u = (universe_name or "").upper().strip()
    if "MIDCAP" in u:
        return dict(STRATEGY_PROFILES["MIDCAP_150"])
    return dict(STRATEGY_PROFILES["LARGE_NEXT50"])

# Liquidity floor applied ONLY in All-NSE / New IPO broader scan (not official indices)
DEFAULT_MIN_WEEKLY_TURNOVER_CR: float = 25.0
DEFAULT_MIN_PRICE_INR: float = 50.0

# NSE / NiftyIndices URLs
EQUITY_L_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_ALL_INDICES_URL = "https://www.nseindia.com/api/allIndices"
NSE_INDEX_HISTORY_URL = "https://www.nseindia.com/api/historicalOR/indicesHistory"
NSE_STOCK_INDICES_URL = "https://www.nseindia.com/api/equity-stockIndices"

# Verified NiftyIndices constituent CSV slugs
NIFTYINDICES_CSV_MAP: dict[str, str] = {
    "NIFTY 50": "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "NIFTY NEXT 50": "https://www.niftyindices.com/IndexConstituent/ind_niftynext50list.csv",
    "NIFTY 100": "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv",
    "NIFTY 200": "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
    "NIFTY 500": "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "NIFTY MIDCAP 50": "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap50list.csv",
    "NIFTY MIDCAP 100": "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap100list.csv",
    "NIFTY MIDCAP 150": "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv",
    "NIFTY SMALLCAP 100": "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap100list.csv",
    "NIFTY SMALLCAP 250": "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv",
    "NIFTY LARGEMIDCAP 250": "https://www.niftyindices.com/IndexConstituent/ind_niftylargemidcap250list.csv",
    "NIFTY BANK": "https://www.niftyindices.com/IndexConstituent/ind_niftybanklist.csv",
    "NIFTY IT": "https://www.niftyindices.com/IndexConstituent/ind_niftyitlist.csv",
    "NIFTY METAL": "https://www.niftyindices.com/IndexConstituent/ind_niftymetallist.csv",
    "NIFTY PSU BANK": "https://www.niftyindices.com/IndexConstituent/ind_niftypsubanklist.csv",
    "NIFTY FMCG": "https://www.niftyindices.com/IndexConstituent/ind_niftyfmcglist.csv",
    "NIFTY AUTO": "https://www.niftyindices.com/IndexConstituent/ind_niftyautolist.csv",
    "NIFTY PHARMA": "https://www.niftyindices.com/IndexConstituent/ind_niftypharmalist.csv",
    "NIFTY REALTY": "https://www.niftyindices.com/IndexConstituent/ind_niftyrealtylist.csv",
    "NIFTY ENERGY": "https://www.niftyindices.com/IndexConstituent/ind_niftyenergylist.csv",
    "NIFTY MEDIA": "https://www.niftyindices.com/IndexConstituent/ind_niftymedialist.csv",
    "NIFTY INFRASTRUCTURE": "https://www.niftyindices.com/IndexConstituent/ind_niftyinfralist.csv",
    "NIFTY COMMODITIES": "https://www.niftyindices.com/IndexConstituent/ind_niftycommoditieslist.csv",
    "NIFTY INDIA CONSUMPTION": "https://www.niftyindices.com/IndexConstituent/ind_niftyconsumptionlist.csv",
    "NIFTY FINANCIAL SERVICES": "https://www.niftyindices.com/IndexConstituent/ind_niftyfinancelist.csv",
    "NIFTY PRIVATE BANK": "https://www.niftyindices.com/IndexConstituent/ind_niftypvtbanklist.csv",
    "NIFTY HEALTHCARE INDEX": "https://www.niftyindices.com/IndexConstituent/ind_niftyhealthcarelist.csv",
    "NIFTY CONSUMER DURABLES": "https://www.niftyindices.com/IndexConstituent/ind_niftyconsumerdurableslist.csv",
    "NIFTY OIL & GAS": "https://www.niftyindices.com/IndexConstituent/ind_niftyoilgaslist.csv",
    "NIFTY INDIA DIGITAL": "https://www.niftyindices.com/IndexConstituent/ind_niftyindiadigital_list.csv",
    "NIFTY INDIA DEFENCE": "https://www.niftyindices.com/IndexConstituent/ind_niftyindiadefence_list.csv",
    "NIFTY CAPITAL MARKETS": "https://www.niftyindices.com/IndexConstituent/ind_niftycapitalmarkets_list.csv",
}

# Yahoo Finance backup symbols for major NSE indices (NSE historical API is primary)
YAHOO_INDEX_TICKERS: dict[str, str] = {
    "NIFTY 50": "^NSEI",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY IT": "^CNXIT",
    "NIFTY METAL": "^CNXMETAL",
    "NIFTY PSU BANK": "^CNXPSUBANK",
    "NIFTY FMCG": "^CNXFMCG",
    "NIFTY PHARMA": "^CNXPHARMA",
    "NIFTY AUTO": "^CNXAUTO",
    "NIFTY ENERGY": "^CNXENERGY",
    "NIFTY REALTY": "^CNXREALTY",
    "NIFTY INFRASTRUCTURE": "^CNXINFRA",
    "NIFTY 100": "^CNX100",
    "NIFTY 200": "^CNX200",
    "NIFTY 500": "^CRSLDX",
    "NIFTY MIDCAP 100": "^NSMIDCP",
}

# Primary stock universes shown prominently at top of dropdown
PRIORITY_UNIVERSES: list[str] = [
    "NIFTY 50 + NIFTY NEXT 50 (Combined)",
    "NIFTY 50",
    "NIFTY NEXT 50",
    "NIFTY MIDCAP 150",
    "NIFTY SMALLCAP 250",
    "NIFTY 100",
    "NIFTY 200",
    "NIFTY 500",
    "NIFTY LARGEMIDCAP 250",
    "NIFTY BANK",
    "NIFTY PSU BANK",
    "NIFTY IT",
    "NIFTY METAL",
    "NIFTY FMCG",
    "NIFTY AUTO",
    "NIFTY PHARMA",
    "NIFTY ENERGY",
    "NIFTY REALTY",
    "NIFTY INFRASTRUCTURE",
    "NIFTY MEDIA",
    "NIFTY COMMODITIES",
    "NIFTY INDIA CONSUMPTION",
    "NIFTY INDIA DIGITAL",
    "NIFTY INDIA DEFENCE",
    "NIFTY CAPITAL MARKETS",
    "ALL NSE + NEW IPOs (EQUITY_L)",
    "CUSTOM WATCHLIST",
]

# Core NSE Indices preset for quick "All NSE Indices Radar" scan
CORE_NSE_INDICES: list[str] = [
    "NIFTY 50",
    "NIFTY NEXT 50",
    "NIFTY 100",
    "NIFTY 200",
    "NIFTY 500",
    "NIFTY MIDCAP 50",
    "NIFTY MIDCAP 100",
    "NIFTY MIDCAP 150",
    "NIFTY SMALLCAP 50",
    "NIFTY SMALLCAP 100",
    "NIFTY SMALLCAP 250",
    "NIFTY LARGEMIDCAP 250",
    "NIFTY MICROCAP 250",
    "NIFTY BANK",
    "NIFTY PSU BANK",
    "NIFTY PRIVATE BANK",
    "NIFTY FINANCIAL SERVICES",
    "NIFTY IT",
    "NIFTY METAL",
    "NIFTY FMCG",
    "NIFTY AUTO",
    "NIFTY PHARMA",
    "NIFTY HEALTHCARE INDEX",
    "NIFTY ENERGY",
    "NIFTY OIL & GAS",
    "NIFTY REALTY",
    "NIFTY INFRASTRUCTURE",
    "NIFTY MEDIA",
    "NIFTY COMMODITIES",
    "NIFTY INDIA CONSUMPTION",
    "NIFTY CONSUMER DURABLES",
    "NIFTY INDIA DIGITAL",
    "NIFTY INDIA DEFENCE",
    "NIFTY CAPITAL MARKETS",
]

# Maps NSE Industry strings (from niftyindices CSVs) -> Sector Index for Tailwind badge
INDUSTRY_TO_SECTOR_INDEX: dict[str, str] = {
    "Information Technology": "NIFTY IT",
    "Metals & Mining": "NIFTY METAL",
    "Fast Moving Consumer Goods": "NIFTY FMCG",
    "Automobile and Auto Components": "NIFTY AUTO",
    "Healthcare": "NIFTY PHARMA",
    "Oil Gas & Consumable Fuels": "NIFTY ENERGY",
    "Power": "NIFTY ENERGY",
    "Realty": "NIFTY REALTY",
    "Financial Services": "NIFTY FINANCIAL SERVICES",
    "Media Entertainment & Publication": "NIFTY MEDIA",
    "Consumer Durables": "NIFTY CONSUMER DURABLES",
    "Telecommunication": "NIFTY INDIA DIGITAL",
}

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/csv, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}
