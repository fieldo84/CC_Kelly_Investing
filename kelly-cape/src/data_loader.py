"""Ingest CAPE data from CSV or XLSX files."""

import json
import logging
from pathlib import Path

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

ETF_MAP_PATH = Path(__file__).parent.parent / "data" / "country_etf_map.json"


def load_etf_map() -> dict:
    """Load the country-to-ETF ticker mapping."""
    if ETF_MAP_PATH.exists():
        with open(ETF_MAP_PATH, "r") as f:
            return json.load(f)
    return {}


def save_etf_map(mapping: dict) -> None:
    """Save the country-to-ETF ticker mapping."""
    ETF_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ETF_MAP_PATH, "w") as f:
        json.dump(mapping, f, indent=4)


def load_cape_data(file_path_or_buffer, file_name: str = None) -> pd.DataFrame:
    """
    Load CAPE ratio data from CSV or XLSX.

    Handles:
    - Wide format: date column + one column per country
    - Long format: date, country, CAPE columns

    Returns a DataFrame with DatetimeIndex and one column per country.
    """
    # Detect format
    if file_name:
        ext = Path(file_name).suffix.lower()
    elif isinstance(file_path_or_buffer, (str, Path)):
        ext = Path(file_path_or_buffer).suffix.lower()
    else:
        ext = ".csv"  # default assumption

    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(file_path_or_buffer)
    else:
        df = pd.read_csv(file_path_or_buffer)

    # Detect if long format (has a 'country' column)
    cols_lower = {c.lower(): c for c in df.columns}
    if "country" in cols_lower:
        return _parse_long_format(df, cols_lower)
    else:
        return _parse_wide_format(df)


def _parse_wide_format(df: pd.DataFrame) -> pd.DataFrame:
    """Parse wide-format CAPE data (date + country columns)."""
    # First column is the date
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, format="mixed")
    df = df.set_index(date_col)
    df.index.name = "Date"

    # Convert all country columns to numeric, coercing errors (like #VALUE!)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Replace 0 with NaN (0 means no data in this dataset)
    df = df.replace(0, np.nan)

    # Sort by date
    df = df.sort_index()

    # Interpolate small gaps (< 3 months)
    df = _interpolate_small_gaps(df, max_gap=3)

    # Log data summary
    logger.info(f"Loaded CAPE data: {len(df)} periods, {len(df.columns)} countries")
    for col in df.columns:
        valid = df[col].notna().sum()
        logger.info(f"  {col}: {valid} valid observations")

    return df


def _parse_long_format(df: pd.DataFrame, cols_lower: dict) -> pd.DataFrame:
    """Parse long-format CAPE data (date, country, cape columns)."""
    date_col = cols_lower.get("date", df.columns[0])
    country_col = cols_lower.get("country")
    cape_col = cols_lower.get("cape", None)
    if cape_col is None:
        # Try to find a numeric column that isn't date or country
        for c in df.columns:
            if c != date_col and c != country_col:
                cape_col = c
                break

    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, format="mixed")
    df[cape_col] = pd.to_numeric(df[cape_col], errors="coerce")
    df = df.replace(0, np.nan)

    pivoted = df.pivot_table(index=date_col, columns=country_col, values=cape_col)
    pivoted.index.name = "Date"
    pivoted = pivoted.sort_index()
    pivoted = _interpolate_small_gaps(pivoted, max_gap=3)

    return pivoted


def _interpolate_small_gaps(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """Interpolate gaps of up to max_gap consecutive NaNs."""
    return df.interpolate(method="time", limit=max_gap)


def get_unmapped_countries(cape_df: pd.DataFrame, etf_map: dict) -> list:
    """Return countries in the CAPE data that have no ETF mapping."""
    unmapped = []
    for c in cape_df.columns:
        entry = etf_map.get(c)
        if entry is None:
            unmapped.append(c)
        elif isinstance(entry, dict) and not entry.get("ticker"):
            unmapped.append(c)
    return unmapped


def get_ticker_for_country(etf_map: dict, country: str) -> str | None:
    """Extract the yfinance ticker from the ETF map entry for a country."""
    entry = etf_map.get(country)
    if entry is None:
        return None
    if isinstance(entry, dict):
        return entry.get("ticker")
    # Legacy format: plain string
    return entry


def get_exchange_for_country(etf_map: dict, country: str) -> str:
    """Return 'ASX' or 'NYSE' (default) for a country's ETF."""
    entry = etf_map.get(country)
    if isinstance(entry, dict):
        return entry.get("exchange", "NYSE")
    return "NYSE"


def get_currency_for_country(etf_map: dict, country: str) -> str:
    """Return 'AUD' or 'USD' for a country's ETF."""
    entry = etf_map.get(country)
    if isinstance(entry, dict):
        return entry.get("currency", "USD")
    return "USD"


def get_all_tickers(etf_map: dict) -> dict:
    """Return {country: ticker} dict for all mapped countries."""
    result = {}
    for country, entry in etf_map.items():
        ticker = get_ticker_for_country(etf_map, country)
        if ticker:
            result[country] = ticker
    return result


def get_country_data_summary(cape_df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary of data availability per country."""
    summary = []
    for col in cape_df.columns:
        series = cape_df[col].dropna()
        if len(series) == 0:
            continue
        summary.append({
            "Country": col,
            "Start": series.index[0].strftime("%Y-%m"),
            "End": series.index[-1].strftime("%Y-%m"),
            "Observations": len(series),
            "Latest CAPE": round(series.iloc[-1], 2),
        })
    return pd.DataFrame(summary)
