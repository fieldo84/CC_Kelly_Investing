"""Default parameters and constants for the Kelly CAPE analyzer."""

# Portfolio defaults
DEFAULT_PORTFOLIO_VALUE_AUD = 100_000.0
DEFAULT_CASH_AUD = 20_000.0
CURRENCY = "AUD"

# Kelly defaults
DEFAULT_KELLY_FRACTION = 0.5
DEFAULT_MAX_SINGLE_COUNTRY = 0.20  # 20%
DEFAULT_MAX_EQUITY_EXPOSURE = 1.0  # 100%
DEFAULT_ALLOW_SHORTS = False
DEFAULT_SHRINKAGE_FACTOR = 0.3  # Bayesian shrinkage toward global mean

# Risk-free rate (AU 10yr bond yield approximate)
DEFAULT_RISK_FREE_RATE = 0.04  # 4%

# Statistical defaults
DEFAULT_ZSCORE_WINDOW = None  # None = full history; or integer years (e.g., 20)
ATTRACTIVE_ZSCORE = -1.0
STRONGLY_ATTRACTIVE_ZSCORE = -1.5
EXPENSIVE_ZSCORE = 1.0
STRONGLY_EXPENSIVE_ZSCORE = 1.5

# Exit strategy defaults
DEFAULT_CAPE_REVERSION_PERCENTILE = 50  # Median
DEFAULT_TRAILING_STOP_PCT = 0.20  # 20%
DEFAULT_HARVEST_SELL_AT_REVERSION = 0.50  # Sell 50% at target

# CAPE Cash Allocation — dynamic equity/cash split based on US CAPE percentile + trend
# Mapping curve: list of (percentile_threshold, equity_pct) tuples, evaluated top-down.
# The first threshold the current percentile falls below determines the equity allocation.
# Based on Shiller/Asness/Faber research consensus.
DEFAULT_CAPE_EQUITY_CURVE = [
    (20, 1.00),   # CAPE below 20th percentile → 100% equity
    (40, 0.80),   # 20th–40th → 80%
    (60, 0.65),   # 40th–60th → 65%
    (75, 0.50),   # 60th–75th → 50%
    (85, 0.40),   # 75th–85th → 40%
    (93, 0.30),   # 85th–93rd → 30%
    (97, 0.25),   # 93rd–97th → 25%
    (100, 0.20),  # 97th–100th → 20%
]
DEFAULT_MIN_EQUITY_PCT = 0.20       # Floor — never go below 20% equity
DEFAULT_MAX_EQUITY_PCT = 1.00       # Ceiling — can go fully invested
DEFAULT_TREND_LOOKBACK_MONTHS = 10  # Faber's 10-month SMA
DEFAULT_TREND_DOWN_FACTOR = 0.50    # Halve equity allocation when trend is down
DEFAULT_CAPE_COUNTRY = "USA"        # Which country's CAPE drives the cash decision
DEFAULT_USE_CAPE_CASH_ALLOCATION = True  # Enable/disable the dynamic cash overlay

# Rebalancing
DEFAULT_REBALANCE_THRESHOLD = 0.03  # 3 percentage points
DEFAULT_REBALANCE_FREQ_MONTHS = 3  # Quarterly

# Data
MIN_HISTORY_YEARS = 5
CACHE_DIR = "data/cache"
PORTFOLIO_STATE_FILE = "data/portfolio_state.json"
REBALANCE_HISTORY_FILE = "data/rebalance_history.json"

# Logging
LOG_FILE = "kelly_cape.log"
