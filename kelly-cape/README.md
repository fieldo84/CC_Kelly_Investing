> **SUPERSEDED 2026-12-08: retired, do not use for live decisions. See `SUPERSEDED.md`.**

# Kelly CAPE Country ETF Analyzer

A Python-based investment analysis tool with a Streamlit dashboard for country ETF allocation using CAPE (Shiller PE) mean reversion and Kelly Criterion position sizing.

**Currency: AUD** — all values denominated in Australian Dollars.

## Prerequisites

- Python 3.10+
- pip

## Installation

```bash
# Navigate to the project directory
cd kelly-cape

# Create a virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Running the Dashboard

```bash
# Activate the virtual environment (if not already active)
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Launch Streamlit
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

## How to Use

1. **First launch:** The app auto-loads `Historic-cape-ratios-20260324.csv` from the parent directory. You can also upload any CAPE CSV/XLSX via the sidebar.
2. **Tab 1 — Country Signals:** View CAPE z-scores, percentile ranks, and regime classifications for all countries. Sort and filter to find attractive entry points.
3. **Tab 2 — Kelly Portfolio:** Click "Fetch / Refresh ETF Prices" to download price data via Yahoo Finance. The tool computes Kelly-optimal weights and shows target allocations in AUD.
4. **Tab 3 — Exit Strategies:** Monitor CAPE reversion targets, trailing stops, and use the free-ride calculator to plan principal harvesting.
5. **Tab 4 — Rebalancing:** Enter current holdings to see recommended trades. Log rebalancing events for history tracking.
6. **Tab 5 — Backtest:** Run historical simulations of the strategy with configurable parameters.

## CAPE Data Format

The tool expects a CSV or XLSX with:
- **Wide format** (default): First column is the date, remaining columns are country names with CAPE values
- **Long format**: Columns for `Date`, `Country`, and `CAPE`

Example (wide format):
```
Date,Australia,USA,UK,Japan
29/01/1982,11.14,9.2,9.28,23.25
26/02/1982,10.01,8.72,8.77,22.32
```

Dates can be in any common format (DD/MM/YYYY, YYYY-MM-DD, etc.). Zero values are treated as missing data.

## Country-to-ETF Mapping

The file `data/country_etf_map.json` maps country names to ETF tickers (used by yfinance). The default mapping covers all 26 countries in the Barclays dataset. You can edit mappings directly in the dashboard sidebar.

## Troubleshooting

- **yfinance rate limits:** If price fetching fails, wait a few minutes and retry. Cached data is stored in `data/cache/`.
- **Missing ETF tickers:** Some countries (e.g., Russia) may not have investable ETFs. Set their mapping to `null` in the JSON.
- **Singular covariance matrix:** This can happen with very few overlapping price histories. The tool falls back to pseudo-inverse.
- **`#VALUE!` in CAPE data:** These are automatically treated as missing values.

## Disclaimer

This tool is for personal research and decision support only. It is NOT financial advice.
