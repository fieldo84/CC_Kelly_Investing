# SUPERSEDED (2026-12-08)

This project is retired. Do not use it for live entry, exit or sizing decisions.

Its work has been folded into a newer local project, `CC_Mean_Reversion_Investing`, which uses
different (and corrected) rules. Running both would give conflicting exit targets and sizes.

Known issues found in this codebase during the review (left unfixed here on purpose):
- `src/exits.py`: CAPE percentiles use the full history, including future months (look-ahead).
- `src/data_loader.py`: missing CAPE values are time-interpolated, using later data, which also
  keeps Russia looking "cheap" after it became uninvestable.
- `src/backtest.py`: CAPE is used as of month-end with no publication lag (it is published ~3-4 weeks later).
- `src/etf_prices.py`: FX is forward- and back-filled, so early US-dollar prices can be labelled as AUD;
  partial price downloads can be cached.
- `src/exits.py` (`free_ride`): a holding with a missing price can drop silently from totals.
- `data/country_etf_map.json`: IIND.AX tracks India *Quality* (not the broad Indian market); FXI is the
  China 50 large caps only.
- Kelly expected return subtracts a nominal 4% cash rate from a real earnings yield (1/CAPE).

The local folder was renamed with an `SS_` prefix ("superseded") on 2026-12-08.
