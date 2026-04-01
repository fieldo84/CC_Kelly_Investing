"""Rebalancing advisor: compare current holdings to targets, suggest trades."""

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)

REBALANCE_HISTORY_PATH = Path(__file__).parent.parent / config.REBALANCE_HISTORY_FILE


def compute_rebalance_trades(
    target_weights: pd.Series,
    current_holdings: dict,
    portfolio_value: float,
    free_ride_countries: list = None,
    rebalance_threshold: float = None,
) -> pd.DataFrame:
    """
    Compute trades needed to rebalance from current holdings to target.

    Args:
        target_weights: Series of target weights by country.
        current_holdings: {country: current_value_AUD} dict.
        portfolio_value: Total portfolio value in AUD.
        free_ride_countries: Countries to exclude from rebalancing.
        rebalance_threshold: Minimum deviation to trigger a trade (fraction).

    Returns:
        DataFrame of recommended trades.
    """
    if rebalance_threshold is None:
        rebalance_threshold = config.DEFAULT_REBALANCE_THRESHOLD
    if free_ride_countries is None:
        free_ride_countries = []

    trades = []
    all_countries = set(target_weights.index) | set(current_holdings.keys())

    for country in sorted(all_countries):
        if country == "Cash":
            continue

        target_weight = target_weights.get(country, 0)
        current_value = current_holdings.get(country, 0)
        current_weight = current_value / portfolio_value if portfolio_value > 0 else 0
        target_value = target_weight * portfolio_value

        deviation = target_weight - current_weight
        trade_amount = target_value - current_value

        # Skip free ride positions
        if country in free_ride_countries:
            trades.append({
                "Country": country,
                "Current Weight (%)": round(current_weight * 100, 2),
                "Target Weight (%)": round(target_weight * 100, 2),
                "Deviation (pp)": round(deviation * 100, 2),
                "Trade (AUD)": 0,
                "Action": "FREE RIDE — excluded",
            })
            continue

        # Apply threshold
        if abs(deviation) < rebalance_threshold:
            action = "Hold"
            trade_amount = 0
        elif trade_amount > 0:
            action = "BUY"
        else:
            action = "SELL"

        trades.append({
            "Country": country,
            "Current Weight (%)": round(current_weight * 100, 2),
            "Target Weight (%)": round(target_weight * 100, 2),
            "Deviation (pp)": round(deviation * 100, 2),
            "Trade (AUD)": round(trade_amount, 2),
            "Action": action,
        })

    return pd.DataFrame(trades)


def save_rebalance_event(trades_df: pd.DataFrame, portfolio_value: float) -> None:
    """Save a rebalancing event to the history file."""
    REBALANCE_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    history = load_rebalance_history()
    event = {
        "date": datetime.now().isoformat(),
        "portfolio_value": portfolio_value,
        "trades": trades_df.to_dict("records"),
    }
    history.append(event)

    with open(REBALANCE_HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)


def load_rebalance_history() -> list:
    """Load rebalancing history from file."""
    if REBALANCE_HISTORY_PATH.exists():
        with open(REBALANCE_HISTORY_PATH, "r") as f:
            return json.load(f)
    return []


def next_rebalance_date(freq_months: int = None) -> str:
    """Compute when the next rebalance is due based on history."""
    if freq_months is None:
        freq_months = config.DEFAULT_REBALANCE_FREQ_MONTHS

    history = load_rebalance_history()
    if not history:
        return "No previous rebalance — rebalance now"

    last_date = datetime.fromisoformat(history[-1]["date"])
    next_date = last_date + pd.DateOffset(months=freq_months)

    if datetime.now() >= next_date:
        return f"OVERDUE — last rebalance was {last_date.strftime('%Y-%m-%d')}"

    return next_date.strftime("%Y-%m-%d")
