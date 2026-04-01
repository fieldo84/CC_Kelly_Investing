"""Fetch historical ETF prices via yfinance and compute covariance matrices.

Handles dual exchanges (ASX with .AX suffix, US bare tickers) and converts
all USD-denominated ETF prices to AUD using the AUD/USD exchange rate.
"""

import logging
import pickle
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.covariance import LedoitWolf

from src.data_loader import get_ticker_for_country, get_currency_for_country

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
FX_TICKER = "AUDUSD=X"

# Sanity bounds for AUD/USD rate (historical range ~0.47 to ~1.10)
FX_RATE_MIN = 0.30
FX_RATE_MAX = 1.50


def fetch_fx_rate(start_date: str, end_date: str) -> pd.Series:
    """
    Fetch AUD/USD exchange rate history.

    Returns Series of USD per 1 AUD (i.e., AUDUSD rate).
    To convert USD to AUD: usd_amount / audusd_rate
    """
    try:
        fx = yf.download(FX_TICKER, start=start_date, end=end_date, auto_adjust=True, progress=False)
        if isinstance(fx.columns, pd.MultiIndex):
            rate = fx["Close"][FX_TICKER] if FX_TICKER in fx["Close"].columns else fx["Close"].iloc[:, 0]
        elif "Close" in fx.columns:
            rate = fx["Close"]
        else:
            rate = fx.iloc[:, 0]
        rate = rate.squeeze()

        # Sanity check: validate the rate is within historical bounds
        if len(rate) > 0:
            latest = float(rate.dropna().iloc[-1])
            if not (FX_RATE_MIN < latest < FX_RATE_MAX):
                logger.error(
                    f"AUD/USD rate {latest:.4f} is outside expected range "
                    f"({FX_RATE_MIN}-{FX_RATE_MAX}). Possible data error."
                )
                return pd.Series(dtype=float)
            # Also check for any obviously wrong values in the series
            outliers = (rate < FX_RATE_MIN) | (rate > FX_RATE_MAX)
            n_outliers = outliers.sum()
            if n_outliers > 0:
                logger.warning(f"Removed {n_outliers} outlier FX rate values outside bounds")
                rate[outliers] = np.nan
                rate = rate.ffill()

        return rate
    except Exception as e:
        logger.error(f"Failed to fetch AUD/USD rate: {e}")
        return pd.Series(dtype=float)


def fetch_etf_prices(
    etf_map: dict,
    start_date: str = None,
    end_date: str = None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Fetch adjusted close prices for all mapped ETFs, converting USD prices to AUD.

    Args:
        etf_map: New-format mapping {country: {ticker, exchange, currency}} or legacy {country: ticker}.
        start_date: Start date string (YYYY-MM-DD). Defaults to 20 years ago.
        end_date: End date string. Defaults to today.
        use_cache: Whether to use cached data.

    Returns:
        Tuple of:
        - DataFrame of AUD-denominated prices (DatetimeIndex, country columns)
        - Series of AUD/USD rate history (for display and calculations)
        - Dict of {country: currency} showing which ETFs are USD-exposed
    """
    if start_date is None:
        start_date = (datetime.now() - timedelta(days=365 * 20)).strftime("%Y-%m-%d")
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"etf_prices_v3_{start_date}_{end_date}.pkl"

    if use_cache and cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                cached = pickle.load(f)
            logger.info("Loaded ETF prices from cache")
            return cached
        except Exception as e:
            logger.warning(f"Cache load failed: {e}")

    # Build ticker-to-country reverse map and currency map
    ticker_to_country = {}
    tickers = []
    currency_map = {}  # country -> "AUD" or "USD"

    for country in etf_map:
        ticker = get_ticker_for_country(etf_map, country)
        if ticker:
            ticker_to_country[ticker] = country
            tickers.append(ticker)
            currency_map[country] = get_currency_for_country(etf_map, country)

    if not tickers:
        return pd.DataFrame(), pd.Series(dtype=float), {}

    # Identify if we need FX data
    usd_countries = [c for c, cur in currency_map.items() if cur == "USD"]
    need_fx = len(usd_countries) > 0

    logger.info(f"Fetching prices for {len(tickers)} ETFs from {start_date} to {end_date}")
    logger.info(f"  ASX (AUD): {len(currency_map) - len(usd_countries)} | US (USD, needs FX): {len(usd_countries)}")

    # Download all ETF prices
    try:
        data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)
    except Exception as e:
        logger.error(f"yfinance download failed: {e}")
        return pd.DataFrame(), pd.Series(dtype=float), {}

    # Extract Close prices
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            prices = data["Close"].copy()
        else:
            prices = data.iloc[:, :len(tickers)].copy()
    else:
        prices = data[["Close"]].copy() if "Close" in data.columns else data.copy()
        if len(tickers) == 1:
            prices.columns = [tickers[0]]

    # Rename columns from tickers to country names
    rename_map = {ticker: country for ticker, country in ticker_to_country.items()}
    prices = prices.rename(columns=rename_map)

    # Keep only country columns we mapped
    valid_cols = [c for c in prices.columns if c in currency_map]
    prices = prices[valid_cols]

    # Forward fill small gaps
    prices = prices.ffill(limit=5)

    # Fetch FX and convert USD prices to AUD
    fx_rate = pd.Series(dtype=float)
    if need_fx:
        fx_rate = fetch_fx_rate(start_date, end_date)
        if len(fx_rate) > 0:
            # Reindex FX to match price dates, forward fill
            fx_aligned = fx_rate.reindex(prices.index).ffill().bfill()

            for country in usd_countries:
                if country in prices.columns:
                    # Convert: AUD price = USD price / AUDUSD rate
                    prices[country] = prices[country] / fx_aligned
                    logger.info(f"  Converted {country} from USD to AUD")
        else:
            logger.warning("Could not fetch FX rate — USD prices remain unconverted!")

    result = (prices, fx_rate, currency_map)

    # Cache
    try:
        with open(cache_file, "wb") as f:
            pickle.dump(result, f)
    except Exception as e:
        logger.warning(f"Cache save failed: {e}")

    return result


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute log returns from price data."""
    return np.log(prices / prices.shift(1)).dropna(how="all")


def compute_covariance_matrix(
    returns: pd.DataFrame, annualize: bool = True, frequency: int = 252
) -> pd.DataFrame:
    """
    Compute covariance matrix using Ledoit-Wolf shrinkage.

    Uses pairwise complete observations to avoid silently truncating
    to the shortest ETF's history.

    Args:
        returns: Log returns DataFrame (all in AUD terms).
        annualize: If True, annualize the covariance.
        frequency: Trading periods per year (252 for daily, 12 for monthly).

    Returns:
        Covariance matrix as DataFrame.
    """
    # Drop columns with too little data
    min_obs = max(60, frequency)  # At least 60 obs or 1 year
    valid_cols = returns.columns[returns.notna().sum() > min_obs]

    if len(valid_cols) < 2:
        logger.warning("Fewer than 2 valid columns for covariance estimation")
        cov = returns[valid_cols].cov() if len(valid_cols) > 0 else pd.DataFrame()
        if annualize:
            cov = cov * frequency
        return cov

    clean = returns[valid_cols]

    # Try Ledoit-Wolf on complete cases first
    complete_rows = clean.dropna()

    if len(complete_rows) >= min_obs and len(complete_rows.columns) >= 2:
        try:
            lw = LedoitWolf().fit(complete_rows.values)
            cov = pd.DataFrame(lw.covariance_, index=complete_rows.columns, columns=complete_rows.columns)
            n_dropped = len(clean) - len(complete_rows)
            if n_dropped > len(clean) * 0.3:
                logger.warning(
                    f"Covariance: dropped {n_dropped}/{len(clean)} rows ({n_dropped/len(clean)*100:.0f}%) "
                    f"due to NaN alignment. Consider using ETFs with longer overlapping histories."
                )
        except Exception as e:
            logger.warning(f"Ledoit-Wolf failed ({e}), falling back to pairwise sample covariance")
            cov = clean.cov(min_periods=min_obs)
    else:
        # Fall back to pairwise sample covariance
        logger.warning(
            f"Only {len(complete_rows)} complete rows (need {min_obs}). "
            f"Using pairwise sample covariance instead of Ledoit-Wolf."
        )
        cov = clean.cov(min_periods=min(30, len(clean) // 2))

    if annualize:
        cov = cov * frequency

    # Replace any remaining NaN in covariance with 0 (diagonal stays valid)
    cov = cov.fillna(0)

    return cov


def get_etf_momentum(prices: pd.DataFrame, months: int = 12) -> pd.Series:
    """
    Compute trailing momentum (total return) for each ETF over the given period.

    Returns Series of returns indexed by country name.
    """
    trading_days = months * 21
    if len(prices) < trading_days:
        return pd.Series(dtype=float)

    current = prices.iloc[-1]
    past = prices.iloc[-trading_days]

    momentum = (current / past - 1)
    return momentum.dropna()


def get_latest_fx_rate(fx_rate: pd.Series) -> float:
    """Get the most recent AUD/USD exchange rate."""
    if len(fx_rate) > 0:
        return float(fx_rate.dropna().iloc[-1])
    return 0.0
