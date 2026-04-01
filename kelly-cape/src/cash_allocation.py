"""CAPE-based dynamic cash/equity allocation.

Uses the US CAPE percentile rank to determine what fraction of the total
portfolio should be in equities vs cash. Optionally applies a trend filter
(10-month SMA a la Faber) to further reduce equity exposure when the market
trend is negative.

Flow:
    Total Portfolio
      -> CAPE percentile determines target equity %
      -> Trend filter can reduce that target further
      -> Kelly sizes the equity portion across countries
"""

import logging

import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)


def compute_cape_percentile(
    cape_df: pd.DataFrame,
    country: str = None,
    window_years: int = None,
) -> dict:
    """
    Compute the percentile rank of the latest CAPE for a given country
    relative to its own history.

    Returns dict with current_cape, percentile, historical stats.
    """
    if country is None:
        country = config.DEFAULT_CAPE_COUNTRY

    if country not in cape_df.columns:
        logger.warning(f"Country '{country}' not found in CAPE data")
        return {}

    series = cape_df[country].dropna()
    if len(series) < 12:
        logger.warning(f"Insufficient CAPE history for {country}")
        return {}

    if window_years is not None:
        cutoff = series.index[-1] - pd.DateOffset(years=window_years)
        series = series[series.index >= cutoff]

    current = float(series.iloc[-1])
    percentile = float((series < current).sum() / len(series) * 100)

    return {
        "country": country,
        "current_cape": current,
        "percentile": round(percentile, 1),
        "historical_mean": round(float(series.mean()), 2),
        "historical_median": round(float(series.median()), 2),
        "history_start": series.index[0].strftime("%Y-%m"),
        "history_end": series.index[-1].strftime("%Y-%m"),
        "n_observations": len(series),
    }


def cape_percentile_to_equity(
    percentile: float,
    curve: list = None,
    min_equity: float = None,
    max_equity: float = None,
) -> float:
    """
    Map a CAPE percentile rank to a target equity allocation using
    a stepped curve with linear interpolation between steps.

    Args:
        percentile: CAPE percentile rank (0-100).
        curve: List of (percentile_threshold, equity_pct) tuples, sorted
               ascending by threshold. Evaluated top-down.
        min_equity: Floor for equity allocation.
        max_equity: Ceiling for equity allocation.

    Returns:
        Target equity fraction (0.0 to 1.0).
    """
    if curve is None:
        curve = config.DEFAULT_CAPE_EQUITY_CURVE
    if min_equity is None:
        min_equity = config.DEFAULT_MIN_EQUITY_PCT
    if max_equity is None:
        max_equity = config.DEFAULT_MAX_EQUITY_PCT

    # Interpolate between curve points
    # Curve is [(pctl_threshold, equity_pct), ...] sorted ascending
    if percentile <= curve[0][0]:
        equity = curve[0][1]
    elif percentile >= curve[-1][0]:
        equity = curve[-1][1]
    else:
        # Find the two surrounding points and interpolate
        for i in range(len(curve) - 1):
            lower_pctl, lower_eq = curve[i]
            upper_pctl, upper_eq = curve[i + 1]
            if lower_pctl <= percentile <= upper_pctl:
                # Linear interpolation
                t = (percentile - lower_pctl) / (upper_pctl - lower_pctl)
                equity = lower_eq + t * (upper_eq - lower_eq)
                break

    return max(min_equity, min(max_equity, equity))


def compute_trend_signal(
    prices: pd.DataFrame,
    country: str = None,
    lookback_months: int = None,
) -> dict:
    """
    Compute the 10-month SMA trend signal for a market index.

    Uses the ETF price for the given country. Signal is checked at the
    latest available price (Faber's method: monthly check, but we compute
    it on demand).

    Returns dict with signal details.
    """
    if country is None:
        country = config.DEFAULT_CAPE_COUNTRY
    if lookback_months is None:
        lookback_months = config.DEFAULT_TREND_LOOKBACK_MONTHS

    if country not in prices.columns:
        logger.warning(f"No price data for {country} — trend signal unavailable")
        return {"available": False, "country": country}

    series = prices[country].dropna()
    trading_days = lookback_months * 21  # ~21 trading days per month

    if len(series) < trading_days:
        logger.warning(f"Insufficient price history for {country} trend ({len(series)} days, need {trading_days})")
        return {"available": False, "country": country}

    current_price = float(series.iloc[-1])

    # Compute SMA using monthly resampled data (closer to Faber's method)
    monthly = series.resample("ME").last().dropna()
    if len(monthly) < lookback_months:
        return {"available": False, "country": country}

    sma = float(monthly.iloc[-lookback_months:].mean())
    trend_up = current_price > sma

    return {
        "available": True,
        "country": country,
        "current_price": round(current_price, 2),
        "sma_value": round(sma, 2),
        "sma_months": lookback_months,
        "trend_up": trend_up,
        "price_vs_sma_pct": round((current_price / sma - 1) * 100, 2),
    }


def compute_cash_equity_split(
    cape_df: pd.DataFrame,
    prices: pd.DataFrame = None,
    country: str = None,
    curve: list = None,
    min_equity: float = None,
    max_equity: float = None,
    lookback_months: int = None,
    trend_down_factor: float = None,
    use_trend: bool = True,
    window_years: int = None,
) -> dict:
    """
    Compute the full cash/equity split decision.

    Steps:
        1. Compute US CAPE percentile → base equity allocation
        2. If trend filter enabled and prices available, check SMA
        3. If trend is down, multiply equity allocation by trend_down_factor

    Returns dict with all decision components and the final equity_pct.
    """
    if country is None:
        country = config.DEFAULT_CAPE_COUNTRY
    if trend_down_factor is None:
        trend_down_factor = config.DEFAULT_TREND_DOWN_FACTOR
    if min_equity is None:
        min_equity = config.DEFAULT_MIN_EQUITY_PCT

    # Step 1: CAPE percentile
    cape_info = compute_cape_percentile(cape_df, country, window_years)
    if not cape_info:
        return {"error": f"Could not compute CAPE percentile for {country}"}

    # Step 2: Map to equity allocation
    base_equity = cape_percentile_to_equity(
        cape_info["percentile"], curve, min_equity, max_equity
    )

    # Step 3: Trend filter
    trend_info = None
    final_equity = base_equity

    if use_trend and prices is not None:
        trend_info = compute_trend_signal(prices, country, lookback_months)
        if trend_info.get("available") and not trend_info["trend_up"]:
            final_equity = max(min_equity, base_equity * trend_down_factor)

    cash_pct = 1.0 - final_equity

    return {
        "cape_info": cape_info,
        "trend_info": trend_info,
        "base_equity_pct": round(base_equity, 4),
        "trend_adjusted": trend_info is not None and trend_info.get("available", False) and not trend_info.get("trend_up", True),
        "final_equity_pct": round(final_equity, 4),
        "final_cash_pct": round(cash_pct, 4),
    }


def compute_historical_allocations(
    cape_df: pd.DataFrame,
    prices: pd.DataFrame = None,
    country: str = None,
    curve: list = None,
    min_equity: float = None,
    max_equity: float = None,
    lookback_months: int = None,
    trend_down_factor: float = None,
    use_trend: bool = True,
    window_years: int = None,
) -> pd.DataFrame:
    """
    Compute what the CAPE-based equity allocation would have been at each
    month in history. Useful for charting and backtesting.

    Returns DataFrame with columns: date, cape, percentile, base_equity_pct,
    trend_up, final_equity_pct.
    """
    if country is None:
        country = config.DEFAULT_CAPE_COUNTRY
    if curve is None:
        curve = config.DEFAULT_CAPE_EQUITY_CURVE
    if min_equity is None:
        min_equity = config.DEFAULT_MIN_EQUITY_PCT
    if max_equity is None:
        max_equity = config.DEFAULT_MAX_EQUITY_PCT
    if lookback_months is None:
        lookback_months = config.DEFAULT_TREND_LOOKBACK_MONTHS
    if trend_down_factor is None:
        trend_down_factor = config.DEFAULT_TREND_DOWN_FACTOR

    if country not in cape_df.columns:
        return pd.DataFrame()

    cape_series = cape_df[country].dropna()

    # Prepare monthly price data for trend if available
    monthly_prices = None
    if use_trend and prices is not None and country in prices.columns:
        monthly_prices = prices[country].resample("ME").last().dropna()

    rows = []
    for i, (date, cape_val) in enumerate(cape_series.items()):
        # Compute percentile using only data available up to this date
        history = cape_series.iloc[:i + 1]
        if window_years is not None:
            cutoff = date - pd.DateOffset(years=window_years)
            history = history[history.index >= cutoff]

        if len(history) < 12:
            continue

        pctl = float((history < cape_val).sum() / len(history) * 100)
        base_eq = cape_percentile_to_equity(pctl, curve, min_equity, max_equity)

        # Trend filter
        trend_up = True
        if monthly_prices is not None:
            mp_avail = monthly_prices[monthly_prices.index <= date]
            if len(mp_avail) >= lookback_months:
                sma = float(mp_avail.iloc[-lookback_months:].mean())
                current = float(mp_avail.iloc[-1])
                trend_up = current > sma

        final_eq = base_eq
        if not trend_up:
            final_eq = max(min_equity, base_eq * trend_down_factor)

        rows.append({
            "Date": date,
            "CAPE": round(cape_val, 2),
            "Percentile": round(pctl, 1),
            "Base Equity %": round(base_eq * 100, 1),
            "Trend Up": trend_up,
            "Final Equity %": round(final_eq * 100, 1),
            "Cash %": round((1 - final_eq) * 100, 1),
        })

    return pd.DataFrame(rows)
