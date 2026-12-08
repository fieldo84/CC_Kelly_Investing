> **SUPERSEDED 2026-12-08: retired, do not use for live decisions. See `SUPERSEDED.md`.**

# Kelly CAPE Country ETF Analyzer

## Project Overview

Quantitative investing platform for an Australian investor. Uses CAPE (Cyclically Adjusted P/E) ratios combined with the Kelly Criterion to determine optimal international equity allocations, all denominated in AUD.

## Architecture

```
CC_Kelly_Investing/
  Historic-cape-ratios-20260324.csv   # Monthly CAPE for 26 countries (1982-2026)
  kelly-cape/                         # Main application directory
    app.py                            # Streamlit dashboard (6 tabs)
    config.py                         # All configurable defaults
    src/
      cash_allocation.py              # CAPE-based dynamic cash/equity split + Faber trend filter
      kelly.py                        # Kelly Criterion optimization engine
      statistical.py                  # Z-scores, percentiles, regime classification
      etf_prices.py                   # Yahoo Finance price fetching, FX conversion, covariance
      data_loader.py                  # CAPE CSV/XLSX ingestion, ETF map I/O
      backtest.py                     # Historical simulation engine
      exits.py                        # CAPE reversion targets, trailing stops, free-ride calculator
      rebalance.py                    # Rebalancing advisor
    data/
      country_etf_map.json            # Country -> ETF ticker mapping (ASX + NYSE)
      cache/                          # Cached ETF price pickles
```

## Key Design Decisions

- **All values in AUD.** USD-denominated ETFs are converted using AUD/USD spot rate.
- **CAPE Cash Allocation flow:** Total portfolio -> US CAPE percentile + trend filter determines cash/equity split -> Kelly sizes the equity portion across countries. This is a two-stage gate, not a single optimization.
- **CAPE equity curve** is based on Shiller/Asness/Faber research consensus. Configurable in sidebar and `config.py`.
- **Faber trend filter:** 10-month SMA on the US market (S&P 500). When price < SMA, equity allocation is multiplied by `trend_down_factor` (default 0.5). This is primarily a drawdown-reduction mechanism.
- **Kelly fraction** defaults to 0.5 (half-Kelly) to mitigate overbetting from estimation error.
- **Covariance** estimated from trailing 2-year monthly returns using Ledoit-Wolf shrinkage. This is a compromise for the horizon mismatch with CAPE-implied 10-year returns.
- **Bayesian shrinkage** of expected returns toward global cross-sectional mean (default 0.3).

## Running the App

```bash
cd kelly-cape
./venv/Scripts/python -m streamlit run app.py
```

Virtual environment is at `kelly-cape/venv/`. Key dependency: `streamlit`, `yfinance`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `plotly`.

## Dashboard Tabs

1. **Cash Allocation** — CAPE percentile, trend signal, equity/cash split decision, historical allocation chart
2. **Country Signals** — Z-scores, percentile ranks, regime classification per country
3. **Kelly Portfolio** — Kelly-optimal weights applied to the equity budget (after cash overlay), target amounts in AUD
4. **Exit Strategies** — CAPE reversion targets, trailing stops, free-ride/principal harvesting
5. **Rebalancing** — Current vs target comparison, trade recommendations
6. **Backtest** — Historical simulation with optional CAPE cash overlay, performance metrics

## Git / GitHub

- This project is tracked in GitHub. Keep the repo up to date as work progresses.
- After completing any meaningful unit of work, stage and commit with a descriptive message.
- Push to `origin main` after each commit unless told otherwise.
- If no remote repo exists yet, create one via the GitHub CLI and push the initial commit.

## Development Notes

- `config.py` is the single source of truth for all tunable parameters
- Streamlit caching is used for expensive computations (z-scores, regime classification)
- ETF prices are cached to disk as pickle files in `data/cache/`
- The backtest uses only lookahead-free data at each rebalance date
- CAPE data uses wide format (date column + one column per country), zero values = missing
