"""Statistical analysis: z-scores, percentile ranks, regime detection."""

import logging

import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)


def compute_zscore(cape_df: pd.DataFrame, window_years: int = None) -> pd.DataFrame:
    """
    Compute the z-score of the latest CAPE for each country
    relative to its own historical distribution.

    Args:
        cape_df: DataFrame with DatetimeIndex and country columns.
        window_years: If set, restrict to a rolling window of this many years.
                      If None, use full history.

    Returns:
        DataFrame with one row per country: mean, std, current, zscore.
    """
    results = []
    for col in cape_df.columns:
        series = cape_df[col].dropna()
        if len(series) < 12:  # Need at least 1 year of data
            continue

        if window_years is not None:
            cutoff = series.index[-1] - pd.DateOffset(years=window_years)
            series = series[series.index >= cutoff]

        current = series.iloc[-1]
        mean = series.mean()
        std = series.std()

        if std == 0:
            zscore = 0.0
        else:
            zscore = (current - mean) / std

        percentile = (series < current).sum() / len(series) * 100

        results.append({
            "Country": col,
            "Current CAPE": round(current, 2),
            "Historical Mean": round(mean, 2),
            "Historical Median": round(series.median(), 2),
            "Std Dev": round(std, 2),
            "Z-Score": round(zscore, 2),
            "Percentile": round(percentile, 1),
        })

    return pd.DataFrame(results)


def compute_expected_excess_return(
    current_cape: float, risk_free_rate: float
) -> float:
    """Expected excess return = 1/CAPE - risk_free_rate."""
    if current_cape <= 0:
        return 0.0
    return (1.0 / current_cape) - risk_free_rate


def add_expected_returns(stats_df: pd.DataFrame, risk_free_rate: float) -> pd.DataFrame:
    """Add expected excess return column to the stats DataFrame."""
    df = stats_df.copy()
    df["Earnings Yield"] = round(1.0 / df["Current CAPE"] * 100, 2)
    df["Expected Excess Return (%)"] = round(
        (1.0 / df["Current CAPE"] - risk_free_rate) * 100, 2
    )
    return df


def classify_regime(
    cape_df: pd.DataFrame,
    etf_returns: pd.DataFrame = None,
    stats_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Classify each country into a regime based on:
    1. Z-score level
    2. CAPE momentum (3-month change direction)
    3. ETF price momentum (12-month return if available)
    4. Historical mean reversion speed

    Returns DataFrame with Country, Regime, and Reasoning columns.
    """
    if stats_df is None:
        stats_df = compute_zscore(cape_df)

    regimes = []
    for _, row in stats_df.iterrows():
        country = row["Country"]
        zscore = row["Z-Score"]
        percentile = row["Percentile"]
        current_cape = row["Current CAPE"]

        reasons = []

        # --- CAPE momentum (3-month trend) ---
        series = cape_df[country].dropna()
        cape_momentum = "flat"
        if len(series) >= 4:
            recent_3m = series.iloc[-3:]
            cape_change = recent_3m.iloc[-1] - recent_3m.iloc[0]
            if cape_change > 0.5:
                cape_momentum = "rising"
            elif cape_change < -0.5:
                cape_momentum = "falling"

        # --- ETF price momentum (12-month) ---
        etf_momentum = None
        if etf_returns is not None and country in etf_returns.columns:
            ret_series = etf_returns[country].dropna()
            if len(ret_series) >= 252:
                etf_momentum = ret_series.iloc[-252:].sum()  # Approx 12-month log return

        # --- Mean reversion speed (historical) ---
        reversion_speed = _estimate_reversion_speed(series)

        # --- Classification logic ---
        regime = _classify_single(
            zscore, percentile, cape_momentum, etf_momentum, reversion_speed, reasons
        )

        regimes.append({
            "Country": country,
            "Regime": regime,
            "CAPE Momentum": cape_momentum,
            "ETF 12m Momentum": (
                f"{etf_momentum * 100:.1f}%" if etf_momentum is not None else "N/A"
            ),
            "Reversion Speed": reversion_speed,
            "Reasoning": "; ".join(reasons),
        })

    return pd.DataFrame(regimes)


def _classify_single(
    zscore: float,
    percentile: float,
    cape_momentum: str,
    etf_momentum: float,
    reversion_speed: str,
    reasons: list,
) -> str:
    """Classify a single country into a regime."""

    # Strongly expensive
    if zscore >= config.STRONGLY_EXPENSIVE_ZSCORE:
        reasons.append(f"Z-score {zscore:.2f} ≥ {config.STRONGLY_EXPENSIVE_ZSCORE} (strongly expensive)")
        return "Strongly Expensive"

    # Expensive
    if zscore >= config.EXPENSIVE_ZSCORE:
        reasons.append(f"Z-score {zscore:.2f} ≥ {config.EXPENSIVE_ZSCORE} (expensive)")
        return "Expensive"

    # Cheap territory — check for value trap
    if zscore <= config.ATTRACTIVE_ZSCORE:
        is_value_trap = False

        if cape_momentum == "falling":
            reasons.append("CAPE still falling — potential value trap")
            is_value_trap = True

        if etf_momentum is not None and etf_momentum < -0.10:
            reasons.append(f"Negative ETF momentum ({etf_momentum*100:.1f}%) — value trap signal")
            is_value_trap = True

        if reversion_speed == "slow":
            reasons.append("Historically slow mean reversion")

        if is_value_trap:
            return "Value Trap Warning"

        if zscore <= config.STRONGLY_ATTRACTIVE_ZSCORE:
            reasons.append(f"Z-score {zscore:.2f} ≤ {config.STRONGLY_ATTRACTIVE_ZSCORE} (strongly attractive)")
            if cape_momentum == "rising":
                reasons.append("CAPE turning upward — positive signal")
            return "Strong Buy"

        reasons.append(f"Z-score {zscore:.2f} ≤ {config.ATTRACTIVE_ZSCORE} (attractive)")
        return "Buy"

    # Middle ground
    reasons.append(f"Z-score {zscore:.2f} in neutral range")
    return "Hold"


def _estimate_reversion_speed(series: pd.Series) -> str:
    """
    Estimate how quickly this country's CAPE historically reverts to mean.
    Uses autocorrelation of the CAPE series at 12-month lag.
    High autocorrelation = slow reversion; low = fast reversion.
    """
    if len(series) < 24:
        return "unknown"

    try:
        autocorr = series.autocorr(lag=12)
        if autocorr > 0.85:
            return "slow"
        elif autocorr > 0.7:
            return "moderate"
        else:
            return "fast"
    except Exception:
        return "unknown"
