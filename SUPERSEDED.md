# SUPERSEDED (2026-12-08)

This project is retired. Do not use it for live entry, exit or sizing decisions.

Its work has been folded into a newer local project, `CC_Mean_Reversion_Investing`, which uses
different rules. Running both would give conflicting exit targets and sizes.

Known issues found in this codebase during the review (left unfixed here on purpose; paths are under `kelly-cape/`):
- `kelly-cape/src/exits.py` (`cape_reversion_target`): the exit target is a percentile of the country's whole
  CAPE history (expanding, no rolling window), so old bubbles (e.g. Japan c.1990) anchor the target.
- `kelly-cape/src/statistical.py` and `kelly-cape/src/exits.py` take the last non-missing CAPE (`dropna().iloc[-1]`)
  as "current", so a country whose data stopped (Russia, last value Feb 2022) keeps looking cheap indefinitely.
  In the Kelly tab this stale value also feeds the cross-sectional shrinkage mean in `kelly-cape/src/kelly.py`,
  raising every country's expected return.
- `kelly-cape/src/data_loader.py`: missing CAPE values are time-interpolated (`limit=3`), which uses later values
  to fill interior gaps and carries a series' last value forward up to 3 months. (The shipped CSV has no interior gaps.)
- `kelly-cape/src/backtest.py`: CAPE is used as of month-end with no publication lag (it is published ~3-4 weeks later).
- `kelly-cape/src/etf_prices.py`: FX is forward- and back-filled, so early prices are converted at a later FX rate;
  if the FX download fails, USD prices are left unconverted (warning only) and cached; partial price downloads
  (NaN columns for failed tickers) are cached.
- `kelly-cape/src/exits.py` (`free_ride_calculator`): a holding with no price at all is skipped silently (missing from the table
  and the action signals).
- `kelly-cape/data/country_etf_map.json`: IIND.AX tracks India *Quality* (not the broad Indian market); FXI is the
  FTSE China 50 large caps only.
- Kelly expected return = 1/CAPE (a real earnings yield) minus a nominal rate (default 4%, labelled the AU 10-year
  bond yield in `kelly-cape/config.py`).

The local folder was renamed with an `SS_` prefix ("superseded") on 2026-12-08. The `kelly-cape/venv` was already
incomplete before the rename (pandas fails to import) and its scripts now point at the old path; recreate it if needed.
