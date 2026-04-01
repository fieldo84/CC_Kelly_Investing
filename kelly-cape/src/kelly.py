"""Kelly Criterion sizing engine for multi-asset CAPE-based allocation."""

import logging

import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)


def compute_expected_returns(
    stats_df: pd.DataFrame,
    risk_free_rate: float,
    shrinkage_factor: float = None,
) -> pd.Series:
    """
    Compute expected excess returns for each country.

    Primary model: expected real return = 1/CAPE (earnings yield).
    Subtract risk-free rate for excess return.
    Apply Bayesian shrinkage toward the cross-sectional mean.

    Returns:
        Series of expected excess returns indexed by country.
    """
    if shrinkage_factor is None:
        shrinkage_factor = config.DEFAULT_SHRINKAGE_FACTOR

    # Raw earnings yield minus risk-free
    raw_excess = (1.0 / stats_df.set_index("Country")["Current CAPE"]) - risk_free_rate

    # Cross-sectional mean
    global_mean = raw_excess.mean()

    # Bayesian shrinkage: blend individual estimate with global mean
    shrunk = (1 - shrinkage_factor) * raw_excess + shrinkage_factor * global_mean

    return shrunk


def compute_kelly_weights(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    kelly_fraction: float = None,
    max_single_country: float = None,
    max_equity_exposure: float = None,
    allow_shorts: bool = None,
) -> pd.Series:
    """
    Compute Kelly-optimal portfolio weights.

    f = kelly_fraction * Σ⁻¹ · μ

    Then apply constraints: position caps, no shorting (optional), max total exposure.

    Returns:
        Series of portfolio weights indexed by country.
    """
    if kelly_fraction is None:
        kelly_fraction = config.DEFAULT_KELLY_FRACTION
    if max_single_country is None:
        max_single_country = config.DEFAULT_MAX_SINGLE_COUNTRY
    if max_equity_exposure is None:
        max_equity_exposure = config.DEFAULT_MAX_EQUITY_EXPOSURE
    if allow_shorts is None:
        allow_shorts = config.DEFAULT_ALLOW_SHORTS

    # Align countries present in both expected returns and covariance
    common = expected_returns.index.intersection(cov_matrix.index)
    if len(common) == 0:
        logger.warning("No common countries between expected returns and covariance matrix")
        return pd.Series(dtype=float)

    mu = expected_returns[common].values
    sigma = cov_matrix.loc[common, common].values

    # Validate inputs — NaN/inf in mu or sigma will produce garbage
    if np.any(~np.isfinite(mu)):
        logger.warning("Expected returns contain NaN/inf — replacing with 0")
        mu = np.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
    if np.any(~np.isfinite(sigma)):
        logger.warning("Covariance matrix contains NaN/inf — replacing with 0")
        sigma = np.nan_to_num(sigma, nan=0.0, posinf=0.0, neginf=0.0)

    # Compute inverse covariance
    try:
        # Check condition number — warn if poorly conditioned
        cond = np.linalg.cond(sigma)
        if cond > 1e10:
            logger.warning(f"Covariance matrix poorly conditioned (cond={cond:.0e}), using pseudo-inverse")
            sigma_inv = np.linalg.pinv(sigma)
        else:
            sigma_inv = np.linalg.inv(sigma)
    except np.linalg.LinAlgError:
        logger.warning("Singular covariance matrix, using pseudo-inverse")
        sigma_inv = np.linalg.pinv(sigma)

    # Full Kelly weights
    raw_weights = sigma_inv @ mu

    # Apply fractional Kelly
    raw_weights = kelly_fraction * raw_weights

    weights = pd.Series(raw_weights, index=common)

    # Apply constraints
    if not allow_shorts:
        weights = weights.clip(lower=0)

    # Cap individual positions
    weights = weights.clip(upper=max_single_country)

    # Cap total exposure
    total = weights.sum()
    if total > max_equity_exposure:
        weights = weights * (max_equity_exposure / total)

    # Re-clip after scaling (edge case)
    weights = weights.clip(upper=max_single_country)
    if not allow_shorts:
        weights = weights.clip(lower=0)

    return weights.round(4)


def compute_portfolio_allocation(
    weights: pd.Series,
    portfolio_value: float,
) -> pd.DataFrame:
    """
    Convert weights to dollar amounts.

    Returns DataFrame with Country, Weight, and Dollar Amount.
    """
    total_investable = portfolio_value

    df = pd.DataFrame({
        "Country": weights.index,
        "Weight (%)": (weights * 100).round(2),
        "Target Amount (AUD)": (weights * total_investable).round(2),
    })

    cash_weight = 1.0 - weights.sum()
    cash_row = pd.DataFrame([{
        "Country": "Cash",
        "Weight (%)": round(cash_weight * 100, 2),
        "Target Amount (AUD)": round(cash_weight * total_investable, 2),
    }])

    df = pd.concat([df, cash_row], ignore_index=True)

    return df


def compute_marginal_allocation(
    weights: pd.Series,
    new_cash: float,
) -> pd.DataFrame:
    """
    Given new cash to deploy, compute how to allocate it
    proportionally to the Kelly weights.
    """
    if weights.sum() == 0:
        return pd.DataFrame(columns=["Country", "Amount (AUD)"])

    # Normalize weights for the equity portion
    equity_weights = weights[weights > 0]
    normalized = equity_weights / equity_weights.sum()

    df = pd.DataFrame({
        "Country": normalized.index,
        "Weight (%)": (normalized * 100).round(2),
        "Amount (AUD)": (normalized * new_cash).round(2),
    })

    return df
