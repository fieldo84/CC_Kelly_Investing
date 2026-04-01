"""Historical backtest engine for the Kelly CAPE strategy."""

import logging

import pandas as pd
import numpy as np

import config
from src.statistical import compute_zscore
from src.kelly import compute_expected_returns, compute_kelly_weights
from src.etf_prices import compute_covariance_matrix, compute_log_returns
from src.cash_allocation import cape_percentile_to_equity

logger = logging.getLogger(__name__)

DEFAULT_TRANSACTION_COST = 0.0015  # 0.15% per trade (covers spread + brokerage)


def run_backtest(
    cape_df: pd.DataFrame,
    prices: pd.DataFrame,
    risk_free_rate: float = None,
    kelly_fraction: float = None,
    max_single_country: float = None,
    rebalance_freq_months: int = None,
    start_date: str = None,
    end_date: str = None,
    shrinkage_factor: float = None,
    transaction_cost_pct: float = None,
    use_cape_cash: bool = False,
    cape_cash_country: str = None,
    cape_equity_curve: list = None,
    min_equity_pct: float = None,
    max_equity_pct: float = None,
    use_trend: bool = True,
    trend_lookback_months: int = None,
    trend_down_factor: float = None,
    cape_window_years: int = None,
) -> dict:
    """
    Simulate the Kelly CAPE strategy historically.

    Returns dict with:
        - portfolio_values: Series of portfolio value over time
        - benchmark_eq: Series of equal-weight benchmark
        - trades: list of trade records
        - metrics: dict of performance metrics
        - cape_allocations: (if use_cape_cash) Series of equity % at each rebalance
    """
    if risk_free_rate is None:
        risk_free_rate = config.DEFAULT_RISK_FREE_RATE
    if kelly_fraction is None:
        kelly_fraction = config.DEFAULT_KELLY_FRACTION
    if max_single_country is None:
        max_single_country = config.DEFAULT_MAX_SINGLE_COUNTRY
    if rebalance_freq_months is None:
        rebalance_freq_months = config.DEFAULT_REBALANCE_FREQ_MONTHS
    if shrinkage_factor is None:
        shrinkage_factor = config.DEFAULT_SHRINKAGE_FACTOR
    if transaction_cost_pct is None:
        transaction_cost_pct = DEFAULT_TRANSACTION_COST
    if cape_cash_country is None:
        cape_cash_country = config.DEFAULT_CAPE_COUNTRY
    if cape_equity_curve is None:
        cape_equity_curve = config.DEFAULT_CAPE_EQUITY_CURVE
    if min_equity_pct is None:
        min_equity_pct = config.DEFAULT_MIN_EQUITY_PCT
    if max_equity_pct is None:
        max_equity_pct = config.DEFAULT_MAX_EQUITY_PCT
    if trend_lookback_months is None:
        trend_lookback_months = config.DEFAULT_TREND_LOOKBACK_MONTHS
    if trend_down_factor is None:
        trend_down_factor = config.DEFAULT_TREND_DOWN_FACTOR

    # Align data
    common_countries = [c for c in cape_df.columns if c in prices.columns]
    if not common_countries:
        return {"error": "No common countries between CAPE and price data"}

    cape = cape_df[common_countries]
    px = prices[common_countries]

    # Determine date range
    price_start = px.index[0]
    price_end = px.index[-1]

    if start_date:
        price_start = max(price_start, pd.Timestamp(start_date))
    if end_date:
        price_end = min(price_end, pd.Timestamp(end_date))

    px = px[price_start:price_end]
    if len(px) < 252:
        return {"error": "Insufficient price data for backtest (need at least 1 year)"}

    # Monthly rebalance dates from CAPE data within the price range
    cape_in_range = cape[(cape.index >= price_start) & (cape.index <= price_end)]
    rebal_dates = list(cape_in_range.index[::rebalance_freq_months])

    if len(rebal_dates) < 2:
        return {"error": "Not enough rebalance dates in range"}

    # Initialize
    initial_value = 100.0
    portfolio_value = initial_value
    holdings = {}  # {country: number_of_units}
    cash = initial_value
    trades_log = []
    total_costs = 0.0
    cape_alloc_log = []  # Track CAPE cash overlay decisions

    # Track daily portfolio values
    daily_values = pd.Series(dtype=float, index=px.index)
    daily_values.iloc[0] = initial_value

    # Equal-weight benchmark: only use countries with valid data at each point
    eq_returns = px.pct_change()
    eq_daily = (eq_returns.mean(axis=1).fillna(0) + 1).cumprod() * initial_value

    # Build a mapping: for each trading day, find the nearest upcoming rebalance date
    # This ensures each rebalance fires exactly once on the first valid trading day
    executed_rebals = set()

    # Run simulation
    for i, date in enumerate(px.index):
        # Update portfolio value from holdings
        if holdings:
            port_val = cash
            for country, units in holdings.items():
                if country in px.columns:
                    price_val = px.loc[date, country]
                    if not np.isnan(price_val):
                        port_val += units * price_val
            portfolio_value = port_val
        else:
            portfolio_value = cash

        daily_values[date] = portfolio_value

        # Check if rebalance is due — find the first unexecuted rebal date
        # that this trading day is on or just after (within 5 days)
        rebal_to_execute = None
        for rd in rebal_dates:
            if rd in executed_rebals:
                continue
            days_since = (date - rd).days
            if days_since < 0:
                break  # rebal_dates are sorted, no point checking further
            if 0 <= days_since <= 5:
                rebal_to_execute = rd
                break

        if rebal_to_execute is None:
            continue

        executed_rebals.add(rebal_to_execute)

        # Get CAPE data as of this date — only use data available at this point
        cape_available = cape[cape.index <= date]
        if len(cape_available) < 12:
            continue

        # Compute stats and weights
        try:
            stats = compute_zscore(cape_available)
            if len(stats) == 0:
                continue

            # Only shrink toward the mean of countries with data at this point
            expected_ret = compute_expected_returns(stats, risk_free_rate, shrinkage_factor)

            # Covariance from trailing 2 years of monthly returns (Fix #2: horizon match)
            lookback_start = date - pd.DateOffset(years=2)
            trailing_px = px[lookback_start:date]
            # Resample to monthly for better horizon match with CAPE-implied returns
            monthly_px = trailing_px.resample("ME").last()
            monthly_returns = compute_log_returns(monthly_px)

            if len(monthly_returns) < 12:
                continue

            cov = compute_covariance_matrix(monthly_returns, annualize=True, frequency=12)
            weights = compute_kelly_weights(
                expected_ret, cov, kelly_fraction, max_single_country
            )

            if len(weights) == 0:
                continue

            # Apply CAPE cash overlay — scale Kelly weights by equity fraction
            cape_equity_frac = 1.0
            if use_cape_cash and cape_cash_country in cape.columns:
                cape_series = cape[cape_cash_country].dropna()
                cape_avail = cape_series[cape_series.index <= date]
                if cape_window_years is not None:
                    cutoff = date - pd.DateOffset(years=cape_window_years)
                    cape_avail = cape_avail[cape_avail.index >= cutoff]

                if len(cape_avail) >= 12:
                    current_cape = float(cape_avail.iloc[-1])
                    pctl = float((cape_avail < current_cape).sum() / len(cape_avail) * 100)
                    cape_equity_frac = cape_percentile_to_equity(
                        pctl, cape_equity_curve, min_equity_pct, max_equity_pct
                    )

                    # Trend filter
                    if use_trend and cape_cash_country in px.columns:
                        monthly_px_country = px[cape_cash_country].resample("ME").last().dropna()
                        mp_avail = monthly_px_country[monthly_px_country.index <= date]
                        if len(mp_avail) >= trend_lookback_months:
                            sma = float(mp_avail.iloc[-trend_lookback_months:].mean())
                            current_price = float(mp_avail.iloc[-1])
                            if current_price < sma:
                                cape_equity_frac = max(min_equity_pct, cape_equity_frac * trend_down_factor)

                    cape_alloc_log.append({
                        "Date": date.strftime("%Y-%m-%d"),
                        "CAPE": round(current_cape, 2),
                        "Percentile": round(pctl, 1),
                        "Equity %": round(cape_equity_frac * 100, 1),
                    })

                    # Scale weights so total equity is cape_equity_frac
                    weights = weights * cape_equity_frac

            # Execute rebalance with transaction costs
            old_holdings = dict(holdings)
            holdings = {}

            # Calculate turnover cost
            rebal_cost = 0.0

            for country, weight in weights.items():
                if country in px.columns:
                    price_val = px.loc[date, country]
                    if np.isnan(price_val):
                        continue
                    alloc = weight * portfolio_value
                    units = alloc / price_val
                    holdings[country] = units

                    old_units = old_holdings.get(country, 0)
                    trade_value = abs(units - old_units) * price_val
                    cost = trade_value * transaction_cost_pct
                    rebal_cost += cost

                    if abs(units - old_units) > 0.01:
                        trades_log.append({
                            "Date": date.strftime("%Y-%m-%d"),
                            "Country": country,
                            "Action": "BUY" if units > old_units else "SELL",
                            "Units": round(abs(units - old_units), 4),
                            "Price": round(price_val, 2),
                            "Weight": round(weight * 100, 2),
                            "Cost": round(cost, 4),
                        })

            # Also charge cost for fully sold positions
            for country, old_units in old_holdings.items():
                if country not in holdings and country in px.columns:
                    price_val = px.loc[date, country]
                    if not np.isnan(price_val):
                        cost = old_units * price_val * transaction_cost_pct
                        rebal_cost += cost

            total_costs += rebal_cost

            # Remaining goes to cash (minus transaction costs)
            invested = sum(
                holdings[c] * px.loc[date, c]
                for c in holdings
                if c in px.columns and not np.isnan(px.loc[date, c])
            )
            cash = portfolio_value - invested - rebal_cost

        except Exception as e:
            logger.warning(f"Backtest rebalance error at {date}: {e}")
            continue

    # Forward fill daily values
    daily_values = daily_values.ffill()

    # Compute metrics
    metrics = compute_performance_metrics(daily_values, eq_daily, risk_free_rate)
    metrics["Total Transaction Costs"] = round(total_costs, 4)
    metrics["Transaction Cost (% of final)"] = round(
        total_costs / daily_values.dropna().iloc[-1] * 100, 2
    ) if daily_values.dropna().iloc[-1] > 0 else 0

    result = {
        "portfolio_values": daily_values.dropna(),
        "benchmark_eq": eq_daily,
        "trades": pd.DataFrame(trades_log),
        "metrics": metrics,
    }

    if use_cape_cash and cape_alloc_log:
        result["cape_allocations"] = pd.DataFrame(cape_alloc_log)

    return result


def compute_performance_metrics(
    portfolio: pd.Series,
    benchmark: pd.Series = None,
    risk_free_rate: float = 0.0,
) -> dict:
    """Compute key performance metrics."""
    returns = portfolio.pct_change().dropna()

    if len(returns) < 2:
        return {}

    total_days = (portfolio.index[-1] - portfolio.index[0]).days
    years = total_days / 365.25

    total_return = portfolio.iloc[-1] / portfolio.iloc[0] - 1
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    # Drawdown
    cummax = portfolio.cummax()
    drawdown = (portfolio - cummax) / cummax
    max_drawdown = drawdown.min()

    # Sharpe (annualized, using provided risk-free rate)
    daily_rf = (1 + risk_free_rate) ** (1 / 252) - 1
    excess_returns = returns - daily_rf
    sharpe = (
        excess_returns.mean() / excess_returns.std() * np.sqrt(252)
        if excess_returns.std() > 0 else 0
    )

    # Sortino (downside deviation of excess returns)
    downside = excess_returns[excess_returns < 0]
    downside_std = downside.std() if len(downside) > 0 else 1e-10
    sortino = excess_returns.mean() / downside_std * np.sqrt(252) if downside_std > 0 else 0

    metrics = {
        "Total Return (%)": round(total_return * 100, 2),
        "CAGR (%)": round(cagr * 100, 2),
        "Max Drawdown (%)": round(max_drawdown * 100, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Sortino Ratio": round(sortino, 2),
        "Volatility (ann. %)": round(returns.std() * np.sqrt(252) * 100, 2),
        "Period": f"{portfolio.index[0].strftime('%Y-%m-%d')} to {portfolio.index[-1].strftime('%Y-%m-%d')}",
    }

    if benchmark is not None and len(benchmark) > 2:
        bench_aligned = benchmark.reindex(portfolio.index).ffill().dropna()
        if len(bench_aligned) > 2:
            bench_total = bench_aligned.iloc[-1] / bench_aligned.iloc[0] - 1
            bench_years = (bench_aligned.index[-1] - bench_aligned.index[0]).days / 365.25
            bench_cagr = (1 + bench_total) ** (1 / bench_years) - 1 if bench_years > 0 else 0
            metrics["Benchmark CAGR (%)"] = round(bench_cagr * 100, 2)
            metrics["Excess CAGR (%)"] = round((cagr - bench_cagr) * 100, 2)

    return metrics
