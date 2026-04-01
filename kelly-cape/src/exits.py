"""Exit strategy logic: CAPE reversion, trailing stop, free ride / principal harvesting."""

import logging
from typing import Optional

import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)


def cape_reversion_target(
    cape_df: pd.DataFrame,
    target_percentile: int = None,
) -> pd.DataFrame:
    """
    For each country, compute the CAPE level at which the mean-reversion
    thesis is 'played out'.

    WARNING: This assumes constant earnings. In a crisis, earnings can collapse
    causing CAPE to spike even as prices fall. Use in conjunction with other signals.

    Returns DataFrame with country, current CAPE, target CAPE,
    expected return if CAPE reverts to target.
    """
    if target_percentile is None:
        target_percentile = config.DEFAULT_CAPE_REVERSION_PERCENTILE

    results = []
    for col in cape_df.columns:
        series = cape_df[col].dropna()
        if len(series) < 12:
            continue

        current = series.iloc[-1]
        target = np.percentile(series, target_percentile)
        median = series.median()

        # Expected price return if CAPE reverts to target (assuming constant earnings)
        # Price change ≈ (target / current) - 1
        if current > 0:
            expected_return = (target / current) - 1
        else:
            expected_return = 0

        # Progress toward target (0% = at entry extreme, 100% = at target)
        hist_min = series.min()
        if current < target:
            # Cheap — progress from current toward target
            if target - hist_min > 0:
                progress = (current - hist_min) / (target - hist_min) * 100
            else:
                progress = 100
        else:
            # Expensive relative to target
            progress = 0 if current > target else 100

        results.append({
            "Country": col,
            "Current CAPE": round(current, 2),
            "Target CAPE (P{})".format(target_percentile): round(target, 2),
            "Median CAPE": round(median, 2),
            "Expected Return to Target (%)": round(expected_return * 100, 1),
            "Reversion Progress (%)": round(progress, 1),
        })

    return pd.DataFrame(results)


def trailing_stop_check(
    prices: pd.DataFrame,
    stop_pct: float = None,
    entry_dates: dict = None,
) -> pd.DataFrame:
    """
    For each ETF, check if current price has dropped more than stop_pct
    from its peak since entry.

    Args:
        prices: DataFrame of prices.
        stop_pct: Stop loss percentage (e.g., 0.20 for 20%).
        entry_dates: Optional dict of {country: entry_date_str}. If provided,
                     peak is measured from entry date forward (not all-time high).

    Returns DataFrame with country, peak price, current price, drawdown, signal.
    """
    if stop_pct is None:
        stop_pct = config.DEFAULT_TRAILING_STOP_PCT
    if entry_dates is None:
        entry_dates = {}

    results = []
    for col in prices.columns:
        series = prices[col].dropna()
        if len(series) < 2:
            continue

        # Use entry date if provided, otherwise use full history
        entry_date = entry_dates.get(col)
        if entry_date is not None:
            try:
                entry_ts = pd.Timestamp(entry_date)
                series_since_entry = series[series.index >= entry_ts]
                if len(series_since_entry) >= 2:
                    series = series_since_entry
            except Exception:
                pass  # Fall back to full history

        peak = series.max()
        current = series.iloc[-1]
        drawdown = (current / peak) - 1

        triggered = drawdown <= -stop_pct

        peak_source = "since entry" if col in entry_dates else "all-time"

        results.append({
            "Country": col,
            "Peak Price": round(peak, 2),
            "Peak Basis": peak_source,
            "Current Price": round(current, 2),
            "Drawdown from Peak (%)": round(drawdown * 100, 1),
            "Stop Triggered": triggered,
        })

    return pd.DataFrame(results)


def free_ride_calculator(
    positions: list[dict],
    current_prices: dict,
    currency_map: dict = None,
    fx_rate: float = None,
) -> pd.DataFrame:
    """
    Calculate the free-ride harvesting schedule for held positions.

    Each position dict should have:
        - country: str
        - shares: float
        - entry_price: float (per share cost basis in the TRADE currency)
        - entry_currency: str ("AUD" or "USD", default "AUD")
        - principal_recovered: float (AUD already harvested, default 0)

    Args:
        current_prices: {country: current_price_in_AUD} dict (already FX-converted).
        currency_map: {country: "AUD"/"USD"} dict to identify currency exposure.
        fx_rate: Latest AUD/USD rate for converting USD entry prices to AUD.

    Returns DataFrame with harvesting details per position.
    """
    if currency_map is None:
        currency_map = {}

    results = []
    for pos in positions:
        country = pos["country"]
        shares = pos["shares"]
        entry_price_raw = pos["entry_price"]
        entry_currency = pos.get("entry_currency", "AUD")
        recovered = pos.get("principal_recovered", 0.0)

        current_price = current_prices.get(country, 0)
        if current_price <= 0 or shares <= 0:
            continue

        # Convert entry price to AUD if it was entered in USD
        etf_currency = currency_map.get(country, "AUD")
        if entry_currency == "USD" and fx_rate and fx_rate > 0:
            entry_price_aud = entry_price_raw / fx_rate
            currency_note = f"USD ${entry_price_raw:.2f} → AUD ${entry_price_aud:.2f}"
        else:
            entry_price_aud = entry_price_raw
            currency_note = ""

        total_cost_basis = shares * entry_price_aud
        current_value = shares * current_price
        gain_pct = (current_price / entry_price_aud - 1) * 100 if entry_price_aud > 0 else 0

        remaining_principal = max(0, total_cost_basis - recovered)
        recovery_pct = (recovered / total_cost_basis * 100) if total_cost_basis > 0 else 100

        # Shares to sell to recover various tranches
        harvesting = {}
        for tranche_pct in [25, 50, 75, 100]:
            target_recovery = total_cost_basis * (tranche_pct / 100)
            still_needed = target_recovery - recovered
            if still_needed <= 0:
                harvesting[f"Sell for {tranche_pct}% Recovery"] = 0
            elif current_price > 0:
                shares_to_sell = still_needed / current_price
                harvesting[f"Sell for {tranche_pct}% Recovery"] = round(shares_to_sell, 2)
            else:
                harvesting[f"Sell for {tranche_pct}% Recovery"] = None

        # Breakeven: price at which selling all but 1 share recovers full principal
        if shares > 1 and remaining_principal > 0:
            breakeven_price = remaining_principal / (shares - 1)
        else:
            breakeven_price = None

        # Shares remaining after full harvest
        if current_price > 0 and remaining_principal > 0:
            shares_to_sell_all = remaining_principal / current_price
            free_ride_shares = max(0, shares - shares_to_sell_all)
        else:
            free_ride_shares = shares

        is_free_ride = remaining_principal <= 0

        result = {
            "Country": country,
            "ETF Currency": etf_currency,
            "Shares": shares,
            "Entry Price (AUD)": round(entry_price_aud, 2),
            "Current Price (AUD)": round(current_price, 2),
            "Cost Basis (AUD)": round(total_cost_basis, 2),
            "Current Value (AUD)": round(current_value, 2),
            "Gain (%)": round(gain_pct, 1),
            "Recovered (AUD)": round(recovered, 2),
            "Recovery (%)": round(recovery_pct, 1),
            "Remaining (AUD)": round(remaining_principal, 2),
            "Free Ride Shares": round(free_ride_shares, 2),
            "Breakeven Price": (
                round(breakeven_price, 2) if breakeven_price else "N/A"
            ),
            "Is Free Ride": is_free_ride,
            **harvesting,
        }
        if currency_note:
            result["FX Note"] = currency_note
        results.append(result)

    return pd.DataFrame(results)


def generate_action_signals(
    cape_reversion_df: pd.DataFrame,
    trailing_stop_df: pd.DataFrame,
    free_ride_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Combine all exit signals into a unified action panel.

    Returns DataFrame with Country, Signal Type, Action, Priority.
    """
    actions = []

    # Track countries with multiple signals for combined recommendations
    stop_triggered_countries = set()
    cape_near_target_countries = set()

    # Trailing stop signals
    if trailing_stop_df is not None and len(trailing_stop_df) > 0:
        for _, row in trailing_stop_df.iterrows():
            if row.get("Stop Triggered", False):
                stop_triggered_countries.add(row["Country"])

    # CAPE reversion signals
    if cape_reversion_df is not None and len(cape_reversion_df) > 0:
        for _, row in cape_reversion_df.iterrows():
            progress = row.get("Reversion Progress (%)", 0)
            if progress >= 90:
                cape_near_target_countries.add(row["Country"])

    # Combined signals: CAPE reverted AND stop hit = full exit
    full_exit = stop_triggered_countries & cape_near_target_countries
    for country in full_exit:
        actions.append({
            "Country": country,
            "Signal": "CAPE Reversion + Stop",
            "Action": "CAPE near target AND trailing stop hit — recommend FULL EXIT",
            "Priority": "High",
        })

    # Standalone CAPE reversion (not also stopped out)
    for country in cape_near_target_countries - full_exit:
        actions.append({
            "Country": country,
            "Signal": "CAPE Reversion",
            "Action": "CAPE near target — consider taking profits (sell 50%)",
            "Priority": "High",
        })

    # Standalone trailing stop (not also at CAPE target)
    for country in stop_triggered_countries - full_exit:
        dd = ""
        if trailing_stop_df is not None:
            row = trailing_stop_df[trailing_stop_df["Country"] == country]
            if len(row) > 0:
                dd = f" (drawdown: {row.iloc[0]['Drawdown from Peak (%)']}%)"
        actions.append({
            "Country": country,
            "Signal": "Trailing Stop",
            "Action": f"Stop triggered — review position{dd}",
            "Priority": "High",
        })

    # Free ride signals
    if free_ride_df is not None and len(free_ride_df) > 0:
        for _, row in free_ride_df.iterrows():
            if row.get("Is Free Ride", False):
                actions.append({
                    "Country": row["Country"],
                    "Signal": "Free Ride",
                    "Action": "Position is a free ride — hold indefinitely unless exit signal fires",
                    "Priority": "Info",
                })
            elif row.get("Gain (%)", 0) > 50:
                actions.append({
                    "Country": row["Country"],
                    "Signal": "Harvest Opportunity",
                    "Action": f"Consider harvesting principal (gain: {row['Gain (%)']}%)",
                    "Priority": "Medium",
                })

    if not actions:
        actions.append({
            "Country": "—",
            "Signal": "None",
            "Action": "No action signals currently active",
            "Priority": "Info",
        })

    return pd.DataFrame(actions)
