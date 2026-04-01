"""Kelly CAPE Country ETF Analyzer — Streamlit Dashboard."""

import sys
import json
import logging
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Add project root to path so config and src imports work
sys.path.insert(0, str(Path(__file__).parent))

import config
from src.data_loader import (
    load_cape_data, load_etf_map, save_etf_map, get_unmapped_countries,
    get_country_data_summary, get_ticker_for_country, get_exchange_for_country,
    get_currency_for_country,
)
from src.statistical import compute_zscore, add_expected_returns, classify_regime
from src.etf_prices import fetch_etf_prices, compute_log_returns, compute_covariance_matrix, get_etf_momentum, get_latest_fx_rate
from src.kelly import compute_expected_returns, compute_kelly_weights, compute_portfolio_allocation, compute_marginal_allocation
from src.exits import cape_reversion_target, trailing_stop_check, free_ride_calculator, generate_action_signals
from src.rebalance import compute_rebalance_trades, save_rebalance_event, load_rebalance_history, next_rebalance_date
from src.backtest import run_backtest
from src.cash_allocation import compute_cash_equity_split, compute_historical_allocations

# --- Logging ---
logging.basicConfig(
    filename=Path(__file__).parent / config.LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# --- Page config ---
st.set_page_config(
    page_title="Kelly CAPE Analyzer",
    page_icon="📊",
    layout="wide",
)

# --- Disclaimer ---
st.warning(
    "⚠️ **Disclaimer:** This tool is for personal research and decision support only. "
    "It is NOT financial advice. Kelly Criterion outputs are based on estimated parameters "
    "with significant uncertainty — overbetting is a real risk. Always apply fractional Kelly "
    "and use your own judgement."
)

st.title("Kelly CAPE Country ETF Analyzer")

# =============================================================================
# CACHED COMPUTATION FUNCTIONS (Fix #9)
# =============================================================================
@st.cache_data(show_spinner=False)
def cached_compute_zscore(_cape_df_hash, cape_df, window_years):
    return compute_zscore(cape_df, window_years=window_years)

@st.cache_data(show_spinner=False)
def cached_classify_regime(_cape_df_hash, cape_df, stats_df, etf_returns=None):
    return classify_regime(cape_df, etf_returns=etf_returns, stats_df=stats_df)

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.header("Settings")

    uploaded_file = st.file_uploader("Upload CAPE Data (CSV/XLSX)", type=["csv", "xlsx", "xls"])

    st.subheader("Portfolio")
    portfolio_value = st.number_input(
        "Portfolio Value (AUD)", value=config.DEFAULT_PORTFOLIO_VALUE_AUD, step=1000.0, format="%.0f"
    )
    cash_holdings = st.number_input(
        "Cash Holdings (AUD)", value=config.DEFAULT_CASH_AUD, step=1000.0, format="%.0f"
    )

    st.subheader("Kelly Parameters")
    kelly_fraction = st.slider(
        "Kelly Fraction", min_value=0.1, max_value=1.0, value=config.DEFAULT_KELLY_FRACTION, step=0.05
    )
    risk_free_rate = st.number_input(
        "Risk-Free Rate (%)", value=config.DEFAULT_RISK_FREE_RATE * 100, step=0.1, format="%.2f"
    ) / 100.0
    shrinkage_factor = st.slider(
        "Bayesian Shrinkage", min_value=0.0, max_value=1.0, value=config.DEFAULT_SHRINKAGE_FACTOR, step=0.05,
        help="Shrinkage toward global mean expected return. Higher = more conservative."
    )
    max_single = st.slider(
        "Max Single Country (%)", min_value=5, max_value=40, value=int(config.DEFAULT_MAX_SINGLE_COUNTRY * 100)
    ) / 100.0
    allow_shorts = st.toggle("Allow Shorting", value=config.DEFAULT_ALLOW_SHORTS)

    st.subheader("Exit Parameters")
    trailing_stop_pct = st.slider(
        "Trailing Stop (%)", min_value=10, max_value=40, value=int(config.DEFAULT_TRAILING_STOP_PCT * 100)
    ) / 100.0
    rebalance_threshold = st.slider(
        "Rebalance Threshold (pp)", min_value=1, max_value=10, value=int(config.DEFAULT_REBALANCE_THRESHOLD * 100)
    ) / 100.0

    st.subheader("CAPE Cash Allocation")
    use_cape_cash = st.toggle("Enable Dynamic Cash Overlay", value=config.DEFAULT_USE_CAPE_CASH_ALLOCATION,
                              help="Use US CAPE percentile to dynamically set cash vs equity split")
    cape_cash_country = config.DEFAULT_CAPE_COUNTRY
    trend_enabled = False
    trend_down_factor = config.DEFAULT_TREND_DOWN_FACTOR
    min_equity_pct = config.DEFAULT_MIN_EQUITY_PCT
    max_equity_pct = config.DEFAULT_MAX_EQUITY_PCT
    trend_lookback = config.DEFAULT_TREND_LOOKBACK_MONTHS

    if use_cape_cash:
        min_equity_pct = st.slider(
            "Min Equity %", min_value=0, max_value=50, value=int(config.DEFAULT_MIN_EQUITY_PCT * 100),
            help="Floor — never allocate less than this to equities"
        ) / 100.0
        max_equity_pct = st.slider(
            "Max Equity %", min_value=50, max_value=100, value=int(config.DEFAULT_MAX_EQUITY_PCT * 100),
            help="Ceiling — maximum equity allocation when CAPE is very cheap"
        ) / 100.0
        trend_enabled = st.toggle("Enable Trend Filter (Faber 10-mo SMA)", value=True,
                                  help="Reduce equity further when market is below its 10-month moving average")
        if trend_enabled:
            trend_lookback = st.slider(
                "Trend Lookback (months)", min_value=6, max_value=14, value=config.DEFAULT_TREND_LOOKBACK_MONTHS,
                help="Number of months for the simple moving average"
            )
            trend_down_factor = st.slider(
                "Trend-Down Factor", min_value=0.0, max_value=1.0, value=config.DEFAULT_TREND_DOWN_FACTOR, step=0.1,
                help="Multiply equity target by this when trend is negative (0.0 = exit fully, 0.5 = halve exposure)"
            )

    st.subheader("Z-Score Window")
    use_full_history = st.checkbox("Use Full History", value=True)
    window_years = None
    if not use_full_history:
        window_years = st.slider("Rolling Window (years)", min_value=5, max_value=40, value=20)

# =============================================================================
# LOAD DATA
# =============================================================================
cape_df = None
etf_map = load_etf_map()

# Try uploaded file first, then look for the default CSV
if uploaded_file is not None:
    cape_df = load_cape_data(uploaded_file, file_name=uploaded_file.name)
    st.session_state["cape_loaded"] = True
else:
    # Auto-load from parent directory or data directory
    default_paths = [
        Path(__file__).parent.parent / "Historic-cape-ratios-20260324.csv",
        Path(__file__).parent / "data" / "sample_cape.csv",
    ]
    for p in default_paths:
        if p.exists():
            cape_df = load_cape_data(str(p))
            st.session_state["cape_loaded"] = True
            st.sidebar.success(f"Auto-loaded: {p.name}")
            break

if cape_df is None:
    st.info("Upload a CAPE data file (CSV or XLSX) in the sidebar to get started.")
    st.stop()

# --- ETF Mapping Management ---
unmapped = get_unmapped_countries(cape_df, etf_map)
if unmapped:
    with st.sidebar.expander(f"⚠️ {len(unmapped)} Unmapped Countries", expanded=True):
        for country in unmapped:
            col_t, col_e = st.columns([2, 1])
            ticker = col_t.text_input(f"Ticker for {country}", key=f"etf_{country}")
            exchange = col_e.selectbox(f"Exchange", ["ASX", "NYSE"], key=f"exch_{country}")
            if ticker:
                currency = "AUD" if exchange == "ASX" else "USD"
                etf_map[country] = {"ticker": ticker.upper(), "exchange": exchange, "currency": currency}
        if st.button("Save ETF Mappings"):
            save_etf_map(etf_map)
            st.success("Saved!")
            st.rerun()

# --- ETF Map Editor ---
with st.sidebar.expander("Edit ETF Mappings"):
    edited = False
    for country in sorted(etf_map.keys()):
        entry = etf_map.get(country)
        current_ticker = get_ticker_for_country(etf_map, country) or ""
        current_exchange = get_exchange_for_country(etf_map, country)

        col_t, col_e = st.columns([2, 1])
        new_ticker = col_t.text_input(
            country, value=current_ticker, key=f"map_{country}",
        )
        exch_options = ["ASX", "NYSE"]
        new_exchange = col_e.selectbox(
            "Exch", exch_options,
            index=exch_options.index(current_exchange) if current_exchange in exch_options else 1,
            key=f"mapexch_{country}",
        )
        new_ticker = new_ticker.strip().upper() if new_ticker.strip() else None
        new_currency = "AUD" if new_exchange == "ASX" else "USD"

        if new_ticker:
            new_entry = {"ticker": new_ticker, "exchange": new_exchange, "currency": new_currency}
        else:
            new_entry = None

        if new_entry != entry:
            etf_map[country] = new_entry
            edited = True

    if edited:
        if st.button("Save Mapping Changes"):
            save_etf_map(etf_map)
            st.success("Saved!")

# =============================================================================
# COMPUTE STATS (cached — Fix #9)
# =============================================================================
cape_hash = hash(cape_df.to_json())
stats_df = cached_compute_zscore(cape_hash, cape_df, window_years)
stats_df = add_expected_returns(stats_df, risk_free_rate)

# =============================================================================
# TABS
# =============================================================================
tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💰 Cash Allocation",
    "📡 Country Signals",
    "📊 Kelly Portfolio",
    "🚪 Exit Strategies",
    "⚖️ Rebalancing",
    "📈 Backtest",
])

# =============================================================================
# TAB 0: CAPE CASH ALLOCATION
# =============================================================================
with tab0:
    st.header("CAPE-Based Cash / Equity Allocation")

    if not use_cape_cash:
        st.info("Dynamic cash overlay is disabled. Enable it in the sidebar to use CAPE-driven cash allocation.")
        st.session_state["cape_equity_pct"] = 1.0
    else:
        # Compute the split
        prices_for_trend = st.session_state.get("etf_prices", None)
        split = compute_cash_equity_split(
            cape_df,
            prices=prices_for_trend,
            country=cape_cash_country,
            min_equity=min_equity_pct,
            max_equity=max_equity_pct,
            lookback_months=trend_lookback,
            trend_down_factor=trend_down_factor,
            use_trend=trend_enabled,
            window_years=window_years,
        )

        if "error" in split:
            st.error(split["error"])
            st.session_state["cape_equity_pct"] = 1.0
        else:
            cape_info = split["cape_info"]
            st.session_state["cape_equity_pct"] = split["final_equity_pct"]

            # --- Decision summary ---
            col_cape, col_trend, col_result = st.columns(3)

            with col_cape:
                st.metric(
                    f"{cape_info['country']} CAPE",
                    f"{cape_info['current_cape']:.1f}",
                    help=f"History: {cape_info['history_start']} to {cape_info['history_end']} ({cape_info['n_observations']} obs)"
                )
                st.metric("CAPE Percentile", f"{cape_info['percentile']:.0f}%")
                st.metric("Historical Mean", f"{cape_info['historical_mean']:.1f}")

            with col_trend:
                st.metric("Base Equity Allocation", f"{split['base_equity_pct'] * 100:.0f}%",
                          help="From CAPE percentile curve before trend filter")
                trend_info = split.get("trend_info")
                if trend_info and trend_info.get("available"):
                    trend_label = "Above" if trend_info["trend_up"] else "Below"
                    trend_delta = f"{trend_info['price_vs_sma_pct']:+.1f}%"
                    st.metric(
                        f"{trend_info['sma_months']}-Month SMA",
                        f"{trend_info['sma_value']:.0f}",
                        delta=f"Price {trend_delta} ({trend_label})",
                        delta_color="normal" if trend_info["trend_up"] else "inverse",
                    )
                    if split["trend_adjusted"]:
                        st.warning(f"Trend is DOWN — equity reduced by {trend_down_factor:.0%} factor")
                elif trend_enabled:
                    st.info("Fetch ETF prices in the Kelly Portfolio tab to enable the trend filter.")

            with col_result:
                eq_pct = split["final_equity_pct"]
                cash_pct = split["final_cash_pct"]
                st.metric("Target Equity", f"{eq_pct * 100:.0f}%")
                st.metric("Target Cash", f"{cash_pct * 100:.0f}%")
                equity_aud = portfolio_value * eq_pct
                cash_aud = portfolio_value * cash_pct
                st.metric("Equity Budget (AUD)", f"${equity_aud:,.0f}")
                st.metric("Cash Reserve (AUD)", f"${cash_aud:,.0f}")

            # --- CAPE → Equity curve visualization ---
            st.subheader("Allocation Curve")
            st.caption("How your CAPE percentile maps to equity allocation (with your current settings)")

            curve = config.DEFAULT_CAPE_EQUITY_CURVE
            curve_pctls = [0] + [p for p, _ in curve]
            curve_eqs = [curve[0][1]] + [e for _, e in curve]
            curve_chart = pd.DataFrame({
                "CAPE Percentile": curve_pctls,
                "Equity Allocation (%)": [e * 100 for e in curve_eqs],
            })

            fig_curve = go.Figure()
            fig_curve.add_trace(go.Scatter(
                x=curve_chart["CAPE Percentile"],
                y=curve_chart["Equity Allocation (%)"],
                mode="lines+markers",
                name="Base Allocation",
                line=dict(width=2),
            ))
            if trend_enabled:
                fig_curve.add_trace(go.Scatter(
                    x=curve_chart["CAPE Percentile"],
                    y=[e * trend_down_factor * 100 for e in curve_eqs],
                    mode="lines",
                    name=f"Trend-Down ({trend_down_factor:.0%})",
                    line=dict(width=2, dash="dash", color="red"),
                ))
            # Mark current position
            fig_curve.add_trace(go.Scatter(
                x=[cape_info["percentile"]],
                y=[split["final_equity_pct"] * 100],
                mode="markers",
                name="Current",
                marker=dict(size=14, symbol="star", color="gold", line=dict(width=2, color="black")),
            ))
            fig_curve.update_layout(
                xaxis_title="CAPE Percentile",
                yaxis_title="Equity Allocation (%)",
                height=400,
                yaxis=dict(range=[0, 105]),
            )
            st.plotly_chart(fig_curve, use_container_width=True)

            # --- Historical allocation chart ---
            st.subheader("Historical Allocation (What Would Have Been)")
            hist_alloc = compute_historical_allocations(
                cape_df,
                prices=prices_for_trend,
                country=cape_cash_country,
                min_equity=min_equity_pct,
                max_equity=max_equity_pct,
                lookback_months=trend_lookback,
                trend_down_factor=trend_down_factor,
                use_trend=trend_enabled,
                window_years=window_years,
            )
            if len(hist_alloc) > 0:
                fig_hist = go.Figure()
                fig_hist.add_trace(go.Scatter(
                    x=hist_alloc["Date"],
                    y=hist_alloc["Final Equity %"],
                    fill="tozeroy",
                    name="Equity %",
                    line=dict(width=1, color="steelblue"),
                    fillcolor="rgba(70,130,180,0.3)",
                ))
                fig_hist.add_trace(go.Scatter(
                    x=hist_alloc["Date"],
                    y=hist_alloc["CAPE"],
                    name="US CAPE",
                    yaxis="y2",
                    line=dict(width=1, color="orange"),
                ))
                fig_hist.update_layout(
                    yaxis=dict(title="Equity Allocation (%)", range=[0, 105]),
                    yaxis2=dict(title="CAPE Ratio", overlaying="y", side="right"),
                    height=500,
                    hovermode="x unified",
                    legend=dict(x=0.01, y=0.99),
                )
                st.plotly_chart(fig_hist, use_container_width=True)

                # Show periods where trend filter fired
                if trend_enabled and "Trend Up" in hist_alloc.columns:
                    trend_down_periods = hist_alloc[~hist_alloc["Trend Up"]]
                    if len(trend_down_periods) > 0:
                        st.caption(
                            f"Trend filter would have reduced equity in {len(trend_down_periods)} of "
                            f"{len(hist_alloc)} months ({len(trend_down_periods)/len(hist_alloc)*100:.0f}%)"
                        )

            # Methodology note
            with st.expander("Methodology & Research Basis"):
                st.markdown("""
**CAPE percentile mapping** is based on the research consensus from Shiller, Asness (AQR),
Faber (Cambria), GMO, and Research Affiliates:

- CAPE explains ~30-40% of subsequent 10-year real return variance (Shiller, Asness 2012)
- The cheapest CAPE quintile historically delivered ~10% real annualized vs ~1% for the most expensive (Asness, AQR)
- At CAPE > 30 (~90th+ percentile), median subsequent 10-year real return is ~0.5-2.5%

**Trend filter (Faber, QTAA 2007/2013):**

The 10-month SMA filter's primary benefit is drawdown reduction, not return enhancement.
Faber found max drawdown dropped from ~55% to ~20-25% with similar CAGR. The combined
CAPE + trend approach yielded the best risk-adjusted returns historically (Sharpe ~0.65+).

**Caveats:**
- CAPE's "fair value" may have shifted upward due to accounting changes and buybacks (Arnott)
- The trend signal can whipsaw in choppy markets (2-4 false signals per decade)
- V-shaped recoveries (e.g., COVID 2020) are handled poorly by trend-following
- Past relationships may not persist — this is a model, not a guarantee
                """)

# =============================================================================
# TAB 1: COUNTRY SIGNALS
# =============================================================================
with tab1:
    st.header("Country CAPE Signals")

    # Regime classification — pass ETF returns if available (Fix #3)
    etf_returns_for_regime = None
    if "etf_prices" in st.session_state:
        try:
            etf_returns_for_regime = compute_log_returns(st.session_state["etf_prices"])
        except Exception:
            pass

    regime_df = cached_classify_regime(
        cape_hash, cape_df, stats_df=compute_zscore(cape_df, window_years=window_years),
        etf_returns=etf_returns_for_regime,
    )
    display_df = stats_df.merge(regime_df[["Country", "Regime", "CAPE Momentum", "ETF 12m Momentum", "Reasoning"]], on="Country", how="left")

    # Color coding function
    def color_regime(val):
        colors = {
            "Strong Buy": "background-color: #006400; color: white",
            "Buy": "background-color: #228B22; color: white",
            "Hold": "background-color: #DAA520; color: black",
            "Value Trap Warning": "background-color: #FF8C00; color: black",
            "Expensive": "background-color: #CD5C5C; color: white",
            "Strongly Expensive": "background-color: #8B0000; color: white",
        }
        return colors.get(val, "")

    # Sort options
    sort_col = st.selectbox(
        "Sort by",
        ["Z-Score", "Percentile", "Expected Excess Return (%)", "Current CAPE", "Country"],
        index=0,
    )
    ascending = sort_col in ["Z-Score", "Percentile", "Current CAPE", "Country"]
    display_sorted = display_df.sort_values(sort_col, ascending=ascending)

    # Display table
    styled = display_sorted.style.applymap(color_regime, subset=["Regime"])
    st.dataframe(styled, use_container_width=True, hide_index=True, height=700)

    # Limitations callout
    with st.expander("⚠️ CAPE Signal Limitations — Read Before Acting"):
        st.markdown("""
**Cross-country comparability:** CAPE ratios are not directly comparable across countries.
Different accounting standards (IFRS vs local GAAP), sector compositions (US is tech-heavy),
and earnings volatility regimes mean that a CAPE of 20 in the US is not equivalent to a CAPE of 20 in Turkey.

**Structural breaks:** Some countries (notably the US since the 1990s) have experienced structural
upward shifts in CAPE due to tech dominance, share buybacks, and accounting changes. A z-score using
the full history may flag these as "expensive" when they are within a new normal.

**Earnings yield as return proxy:** 1/CAPE is a reasonable predictor of 10-year real returns for the
US (R² ≈ 40-50%, Campbell & Shiller 1998), but the relationship is weaker and less tested for
international markets, especially emerging markets with inflation-prone currencies.

**Value traps:** A low CAPE does not guarantee mean reversion. Japan post-1990, Russia 2014-2022,
and Greece 2010-2015 all had persistently low CAPEs for structural reasons. The regime detector
uses heuristics to flag these, but cannot guarantee accuracy.
        """)

    # Expandable reasoning
    st.subheader("Regime Classification Detail")
    for _, row in display_sorted.iterrows():
        with st.expander(f"{row['Country']} — {row['Regime']}"):
            st.write(f"**Z-Score:** {row['Z-Score']} | **Percentile:** {row['Percentile']}%")
            st.write(f"**CAPE Momentum:** {row['CAPE Momentum']}")
            etf_mom = row.get('ETF 12m Momentum', 'N/A')
            st.write(f"**ETF 12m Momentum:** {etf_mom}")
            st.write(f"**Reasoning:** {row['Reasoning']}")

    # CAPE history chart
    st.subheader("CAPE History")
    countries_to_plot = st.multiselect(
        "Select countries to chart",
        options=cape_df.columns.tolist(),
        default=["USA", "Australia", "UK", "Japan", "Germany"],
    )
    if countries_to_plot:
        chart_data = cape_df[countries_to_plot].dropna(how="all")
        fig = px.line(chart_data, title="Historical CAPE Ratios", labels={"value": "CAPE Ratio", "Date": ""})
        fig.update_layout(hovermode="x unified", height=500)
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# TAB 2: KELLY PORTFOLIO
# =============================================================================
with tab2:
    st.header("Kelly-Optimal Portfolio")

    # Show CAPE cash overlay status
    cape_equity_pct = st.session_state.get("cape_equity_pct", 1.0)
    if use_cape_cash and cape_equity_pct < 1.0:
        equity_budget = portfolio_value * cape_equity_pct
        cape_cash_reserve = portfolio_value * (1 - cape_equity_pct)
        st.info(
            f"**CAPE Cash Overlay active:** {cape_equity_pct:.0%} equity / {1 - cape_equity_pct:.0%} cash — "
            f"Kelly will size **${equity_budget:,.0f} AUD** across countries. "
            f"**${cape_cash_reserve:,.0f} AUD** held as cash reserve."
        )
    else:
        equity_budget = portfolio_value

    # Fetch ETF prices
    fetch_prices = st.button("Fetch / Refresh ETF Prices", key="fetch_prices")

    if fetch_prices or "etf_prices" in st.session_state:
        if fetch_prices:
            with st.spinner("Fetching ETF prices and AUD/USD exchange rate from Yahoo Finance..."):
                prices, fx_rate, currency_map = fetch_etf_prices(etf_map)
                if len(prices) > 0:
                    st.session_state["etf_prices"] = prices
                    st.session_state["fx_rate"] = fx_rate
                    st.session_state["currency_map"] = currency_map
                    n_asx = sum(1 for c in currency_map.values() if c == "AUD")
                    n_usd = sum(1 for c in currency_map.values() if c == "USD")
                    latest_fx = get_latest_fx_rate(fx_rate) if len(fx_rate) > 0 else None
                    fx_msg = f" | AUD/USD: {latest_fx:.4f}" if latest_fx else ""
                    st.success(
                        f"Fetched {len(prices.columns)} ETFs ({len(prices)} days) — "
                        f"{n_asx} ASX (AUD), {n_usd} US (converted to AUD){fx_msg}"
                    )
                else:
                    st.error("Failed to fetch prices. Check ETF mappings and network connection.")

        if "etf_prices" in st.session_state:
            prices = st.session_state["etf_prices"]
            currency_map = st.session_state.get("currency_map", {})
            fx_rate = st.session_state.get("fx_rate", pd.Series(dtype=float))
            latest_fx = get_latest_fx_rate(fx_rate) if len(fx_rate) > 0 else None

            returns = compute_log_returns(prices)
            # Use monthly returns for covariance (Fix #2: horizon match)
            monthly_prices = prices.resample("ME").last()
            monthly_returns = compute_log_returns(monthly_prices)
            cov_matrix = compute_covariance_matrix(monthly_returns, annualize=True, frequency=12)

            # Expected returns
            expected_ret = compute_expected_returns(stats_df, risk_free_rate, shrinkage_factor)

            # Kelly weights — within the equity budget, max exposure is 100% of equity budget
            weights = compute_kelly_weights(
                expected_ret, cov_matrix,
                kelly_fraction=kelly_fraction,
                max_single_country=max_single,
                allow_shorts=allow_shorts,
            )

            if len(weights) > 0:
                st.session_state["kelly_weights"] = weights

                # Target allocation table — use equity_budget, not full portfolio_value
                alloc_df = compute_portfolio_allocation(weights, equity_budget)

                # If CAPE overlay is active, the "Cash" row from Kelly is Kelly residual
                # within the equity bucket. We need to add the CAPE cash reserve separately.
                if use_cape_cash and cape_equity_pct < 1.0:
                    # Rename Kelly's residual cash
                    alloc_df.loc[alloc_df["Country"] == "Cash", "Country"] = "Kelly Residual Cash"

                    # Rescale weights to be % of total portfolio
                    alloc_df["Weight (%)"] = (alloc_df["Weight (%)"] * cape_equity_pct).round(2)
                    # Amounts are already correct (based on equity_budget)

                    # Add CAPE cash reserve row
                    cape_cash_row = pd.DataFrame([{
                        "Country": "CAPE Cash Reserve",
                        "Weight (%)": round((1 - cape_equity_pct) * 100, 2),
                        "Target Amount (AUD)": round(cape_cash_reserve, 2),
                    }])
                    alloc_df = pd.concat([alloc_df, cape_cash_row], ignore_index=True)

                # Add ticker, exchange, currency, and indicative USD columns
                tickers_col = []
                exchanges = []
                currencies = []
                usd_amounts = []
                for _, row in alloc_df.iterrows():
                    country = row["Country"]
                    if country in ("Cash", "Kelly Residual Cash", "CAPE Cash Reserve"):
                        tickers_col.append("—")
                        exchanges.append("—")
                        currencies.append("AUD")
                        usd_amounts.append("—")
                    else:
                        t = get_ticker_for_country(etf_map, country) or "—"
                        e = get_exchange_for_country(etf_map, country)
                        c = get_currency_for_country(etf_map, country)
                        tickers_col.append(t)
                        exchanges.append(e)
                        currencies.append(c)
                        if c == "USD" and latest_fx and latest_fx > 0:
                            usd_amt = row["Target Amount (AUD)"] * latest_fx
                            usd_amounts.append(f"${usd_amt:,.0f}")
                        else:
                            usd_amounts.append("—")

                alloc_df.insert(1, "ETF Ticker", tickers_col)
                alloc_df.insert(2, "Exchange", exchanges)
                alloc_df.insert(3, "Currency", currencies)
                alloc_df["Indicative USD"] = usd_amounts

                st.subheader("Target Allocation")
                if latest_fx:
                    st.caption(f"AUD/USD rate: {latest_fx:.4f} — US-listed ETFs carry currency exposure (flagged as USD)")
                st.dataframe(alloc_df, use_container_width=True, hide_index=True)

                # Pie chart
                equity_alloc = alloc_df[alloc_df["Weight (%)"] > 0]
                fig_pie = px.pie(
                    equity_alloc,
                    values="Weight (%)",
                    names="Country",
                    title="Target Portfolio Allocation (% of Total Portfolio)",
                )
                st.plotly_chart(fig_pie, use_container_width=True)

                # Marginal allocation
                st.subheader("Marginal Allocation")
                st.write(f"If you deploy **${cash_holdings:,.0f} AUD** in cash:")
                marginal = compute_marginal_allocation(weights, cash_holdings)
                st.dataframe(marginal, use_container_width=True, hide_index=True)

                # Kelly estimation uncertainty note
                st.info(
                    "**Note on estimation uncertainty:** Kelly weights are highly sensitive to "
                    "expected return and covariance estimates. The fractional Kelly approach "
                    f"(currently {kelly_fraction:.0%}) helps mitigate overbetting risk. "
                    "Consider these allocations as directional guidance, not precise targets.\n\n"
                    "**Horizon mismatch warning:** Expected returns are derived from CAPE (a 10-year predictor), "
                    "while the covariance matrix is estimated from monthly returns over ~2 years. "
                    "This mismatch means Kelly weights may oversize positions. Use a low Kelly fraction "
                    "(0.25–0.35) to compensate."
                )
            else:
                st.warning("Could not compute Kelly weights — check data overlap between CAPE countries and ETF prices.")
    else:
        st.info("Click 'Fetch / Refresh ETF Prices' to compute the Kelly-optimal portfolio.")

# =============================================================================
# TAB 3: EXIT STRATEGIES & FREE RIDES
# =============================================================================
with tab3:
    st.header("Exit Strategies & Free Rides")

    # --- CAPE Reversion ---
    st.subheader("CAPE Reversion Targets")
    st.caption(
        "⚠️ Expected returns assume constant earnings. In a crisis, earnings can collapse "
        "causing CAPE to spike even as prices fall. Use alongside other signals."
    )
    cape_target_pct = st.slider("Target Percentile for Reversion", 30, 70, config.DEFAULT_CAPE_REVERSION_PERCENTILE, key="cape_target")
    reversion_df = cape_reversion_target(cape_df, target_percentile=cape_target_pct)
    st.dataframe(reversion_df, use_container_width=True, hide_index=True)

    # --- Trailing Stop ---
    st.subheader("Trailing Stop Monitor")
    if "etf_prices" in st.session_state:
        # Build entry_dates from positions if available (Fix #5)
        entry_dates = {}
        if "positions" in st.session_state:
            for pos in st.session_state["positions"]:
                entry_date = pos.get("entry_date")
                if entry_date:
                    entry_dates[pos["country"]] = entry_date

        stop_df = trailing_stop_check(
            st.session_state["etf_prices"],
            stop_pct=trailing_stop_pct,
            entry_dates=entry_dates,
        )
        triggered = stop_df[stop_df["Stop Triggered"]]
        if len(triggered) > 0:
            st.error(f"⚠️ Trailing stop triggered for: {', '.join(triggered['Country'].tolist())}")
        st.dataframe(stop_df, use_container_width=True, hide_index=True)
    else:
        st.info("Fetch ETF prices in the Kelly Portfolio tab to enable trailing stop monitoring.")

    # --- Free Ride Calculator ---
    st.subheader("Free Ride / Principal Harvesting Calculator")
    st.write("Enter your current positions below to compute harvesting schedules.")

    # Position input
    if "positions" not in st.session_state:
        st.session_state["positions"] = []

    with st.expander("Add / Edit Positions", expanded=True):
        num_positions = st.number_input("Number of positions", min_value=0, max_value=30, value=len(st.session_state["positions"]), key="num_pos")

        positions = []
        for i in range(int(num_positions)):
            cols = st.columns(5)
            default = st.session_state["positions"][i] if i < len(st.session_state["positions"]) else {}
            country = cols[0].selectbox(
                f"Country #{i+1}",
                options=cape_df.columns.tolist(),
                index=cape_df.columns.tolist().index(default.get("country", cape_df.columns[0])) if default.get("country") in cape_df.columns.tolist() else 0,
                key=f"pos_country_{i}",
            )
            shares = cols[1].number_input(f"Shares #{i+1}", value=default.get("shares", 0.0), step=1.0, key=f"pos_shares_{i}")
            entry_price = cols[2].number_input(f"Entry Price #{i+1}", value=default.get("entry_price", 0.0), step=0.01, key=f"pos_entry_{i}")
            # Currency of entry price (Fix #7)
            entry_currency_options = ["AUD", "USD"]
            default_currency = default.get("entry_currency", "AUD")
            entry_currency = cols[3].selectbox(
                f"Currency #{i+1}",
                entry_currency_options,
                index=entry_currency_options.index(default_currency) if default_currency in entry_currency_options else 0,
                key=f"pos_cur_{i}",
            )
            recovered = cols[4].number_input(f"Recovered #{i+1}", value=default.get("principal_recovered", 0.0), step=100.0, key=f"pos_recovered_{i}")
            if shares > 0 and entry_price > 0:
                positions.append({
                    "country": country,
                    "shares": shares,
                    "entry_price": entry_price,
                    "entry_currency": entry_currency,
                    "principal_recovered": recovered,
                })

        if st.button("Save Positions"):
            st.session_state["positions"] = positions
            st.success("Positions saved!")

    if positions and "etf_prices" in st.session_state:
        prices = st.session_state["etf_prices"]
        currency_map = st.session_state.get("currency_map", {})
        fx_rate = st.session_state.get("fx_rate", pd.Series(dtype=float))
        latest_fx = get_latest_fx_rate(fx_rate) if len(fx_rate) > 0 else None

        current_prices = {}
        for country in etf_map:
            if country in prices.columns:
                last_price = prices[country].dropna()
                if len(last_price) > 0:
                    current_prices[country] = last_price.iloc[-1]

        fr_df = free_ride_calculator(
            positions, current_prices,
            currency_map=currency_map,
            fx_rate=latest_fx,
        )
        if len(fr_df) > 0:
            st.dataframe(fr_df, use_container_width=True, hide_index=True)

            # Action signals
            st.subheader("🚨 Actions Required")
            action_df = generate_action_signals(
                reversion_df,
                stop_df if "etf_prices" in st.session_state else pd.DataFrame(),
                fr_df,
            )
            for _, row in action_df.iterrows():
                if row["Priority"] == "High":
                    st.error(f"**{row['Country']}** — {row['Signal']}: {row['Action']}")
                elif row["Priority"] == "Medium":
                    st.warning(f"**{row['Country']}** — {row['Signal']}: {row['Action']}")
                else:
                    st.info(f"**{row['Country']}** — {row['Signal']}: {row['Action']}")
    elif positions:
        st.info("Fetch ETF prices in the Kelly Portfolio tab to see harvesting calculations.")

# =============================================================================
# TAB 4: REBALANCING
# =============================================================================
with tab4:
    st.header("Rebalancing Advisor")

    st.write(f"**Next rebalance:** {next_rebalance_date()}")

    st.subheader("Current Holdings")
    st.write("Enter your current holdings (AUD value per country):")

    if "current_holdings" not in st.session_state:
        st.session_state["current_holdings"] = {}

    holdings_input = {}
    mapped_countries = [c for c in sorted(etf_map.keys()) if get_ticker_for_country(etf_map, c) is not None]

    cols_per_row = 4
    rows = [mapped_countries[i:i+cols_per_row] for i in range(0, len(mapped_countries), cols_per_row)]

    for row_countries in rows:
        cols = st.columns(cols_per_row)
        for j, country in enumerate(row_countries):
            val = cols[j].number_input(
                country,
                value=st.session_state["current_holdings"].get(country, 0.0),
                step=100.0,
                format="%.0f",
                key=f"hold_{country}",
            )
            if val > 0:
                holdings_input[country] = val

    if st.button("Save Holdings"):
        st.session_state["current_holdings"] = holdings_input
        st.success("Holdings saved!")

    # Compute trades
    if "kelly_weights" in st.session_state and holdings_input:
        weights = st.session_state["kelly_weights"]

        # Identify free ride positions
        free_ride_countries = []
        if "positions" in st.session_state:
            for pos in st.session_state["positions"]:
                if pos.get("principal_recovered", 0) >= pos.get("shares", 0) * pos.get("entry_price", 0):
                    free_ride_countries.append(pos["country"])

        trades = compute_rebalance_trades(
            weights, holdings_input, portfolio_value,
            free_ride_countries=free_ride_countries,
            rebalance_threshold=rebalance_threshold,
        )

        st.subheader("Recommended Trades")
        st.dataframe(trades, use_container_width=True, hide_index=True)

        # Bar chart: current vs target
        trade_countries = trades[trades["Country"] != "Cash"]
        if len(trade_countries) > 0:
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                name="Current",
                x=trade_countries["Country"],
                y=trade_countries["Current Weight (%)"],
            ))
            fig_bar.add_trace(go.Bar(
                name="Target",
                x=trade_countries["Country"],
                y=trade_countries["Target Weight (%)"],
            ))
            fig_bar.update_layout(
                title="Current vs Target Allocation",
                barmode="group",
                yaxis_title="Weight (%)",
                height=400,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Log rebalance
        if st.button("Log This Rebalance"):
            save_rebalance_event(trades, portfolio_value)
            st.success("Rebalance logged!")

    elif "kelly_weights" not in st.session_state:
        st.info("Compute Kelly weights in the Kelly Portfolio tab first.")

    # History
    st.subheader("Rebalancing History")
    history = load_rebalance_history()
    if history:
        for event in reversed(history[-10:]):  # Show last 10
            with st.expander(f"Rebalance: {event['date'][:10]} — ${event['portfolio_value']:,.0f} AUD"):
                st.dataframe(pd.DataFrame(event["trades"]), hide_index=True)
    else:
        st.write("No rebalancing history yet.")

# =============================================================================
# TAB 5: BACKTEST
# =============================================================================
with tab5:
    st.header("Historical Backtest")

    if "etf_prices" not in st.session_state:
        st.info("Fetch ETF prices in the Kelly Portfolio tab before running a backtest.")
    else:
        prices = st.session_state["etf_prices"]

        col1, col2 = st.columns(2)
        min_date = prices.index[0].date()
        max_date = prices.index[-1].date()

        bt_start = col1.date_input("Start Date", value=min_date, min_value=min_date, max_value=max_date)
        bt_end = col2.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)

        bt_col1, bt_col2 = st.columns(2)
        bt_rebal_freq = bt_col1.selectbox("Rebalance Frequency", [1, 3, 6, 12], index=1, format_func=lambda x: f"Every {x} months")
        bt_txn_cost = bt_col2.slider(
            "Transaction Cost (%)", min_value=0.0, max_value=1.0, value=0.15, step=0.05,
            help="Cost per trade as % of trade value (covers brokerage + spread)"
        ) / 100.0

        bt_use_cape_cash = st.checkbox(
            "Use CAPE Cash Overlay in Backtest", value=use_cape_cash,
            help="Apply the CAPE-based dynamic cash allocation at each rebalance date"
        )

        if st.button("Run Backtest", type="primary"):
            with st.spinner("Running backtest... this may take a minute."):
                results = run_backtest(
                    cape_df, prices,
                    risk_free_rate=risk_free_rate,
                    kelly_fraction=kelly_fraction,
                    max_single_country=max_single,
                    rebalance_freq_months=bt_rebal_freq,
                    start_date=str(bt_start),
                    end_date=str(bt_end),
                    shrinkage_factor=shrinkage_factor,
                    transaction_cost_pct=bt_txn_cost,
                    use_cape_cash=bt_use_cape_cash,
                    cape_cash_country=cape_cash_country,
                    min_equity_pct=min_equity_pct,
                    max_equity_pct=max_equity_pct,
                    use_trend=trend_enabled,
                    trend_lookback_months=trend_lookback,
                    trend_down_factor=trend_down_factor,
                    cape_window_years=window_years,
                )

            if "error" in results:
                st.error(results["error"])
            else:
                st.session_state["backtest_results"] = results

        if "backtest_results" in st.session_state:
            results = st.session_state["backtest_results"]

            # Metrics
            st.subheader("Performance Metrics")
            metrics = results["metrics"]
            metric_cols = st.columns(4)
            metric_items = list(metrics.items())
            for i, (key, val) in enumerate(metric_items[:8]):
                metric_cols[i % 4].metric(key, val)

            # Show transaction costs if present
            if "Total Transaction Costs" in metrics:
                st.caption(
                    f"Total transaction costs: {metrics['Total Transaction Costs']:.2f} "
                    f"({metrics.get('Transaction Cost (% of final)', 0):.1f}% of final portfolio value)"
                )

            # Equity curve
            st.subheader("Equity Curve")
            portfolio_vals = results["portfolio_values"]
            benchmark = results["benchmark_eq"]

            fig_equity = go.Figure()
            fig_equity.add_trace(go.Scatter(
                x=portfolio_vals.index, y=portfolio_vals.values,
                name="Kelly CAPE Strategy", line=dict(width=2),
            ))
            if benchmark is not None and len(benchmark) > 0:
                bench_aligned = benchmark.reindex(portfolio_vals.index).ffill()
                fig_equity.add_trace(go.Scatter(
                    x=bench_aligned.index, y=bench_aligned.values,
                    name="Equal Weight Benchmark", line=dict(width=2, dash="dash"),
                ))
            fig_equity.update_layout(
                title="Portfolio Value Over Time",
                yaxis_title="Value (indexed to 100)",
                hovermode="x unified",
                height=500,
            )
            st.plotly_chart(fig_equity, use_container_width=True)

            # Drawdown chart
            st.subheader("Drawdown")
            cummax = portfolio_vals.cummax()
            drawdown = (portfolio_vals - cummax) / cummax * 100
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(
                x=drawdown.index, y=drawdown.values,
                fill="tozeroy", name="Drawdown",
                line=dict(color="red", width=1),
            ))
            fig_dd.update_layout(
                title="Portfolio Drawdown",
                yaxis_title="Drawdown (%)",
                height=350,
            )
            st.plotly_chart(fig_dd, use_container_width=True)

            # CAPE allocation over time (if enabled)
            if "cape_allocations" in results:
                st.subheader("CAPE Cash Overlay Through Time")
                cape_allocs = results["cape_allocations"]
                cape_allocs["Date"] = pd.to_datetime(cape_allocs["Date"])

                fig_ca = go.Figure()
                fig_ca.add_trace(go.Scatter(
                    x=cape_allocs["Date"],
                    y=cape_allocs["Equity %"],
                    fill="tozeroy",
                    name="Equity Allocation %",
                    line=dict(width=1, color="steelblue"),
                    fillcolor="rgba(70,130,180,0.3)",
                ))
                fig_ca.add_trace(go.Scatter(
                    x=cape_allocs["Date"],
                    y=cape_allocs["CAPE"],
                    name=f"{cape_cash_country} CAPE",
                    yaxis="y2",
                    line=dict(width=1, color="orange"),
                ))
                fig_ca.update_layout(
                    yaxis=dict(title="Equity Allocation (%)", range=[0, 105]),
                    yaxis2=dict(title="CAPE Ratio", overlaying="y", side="right"),
                    height=400,
                    hovermode="x unified",
                )
                st.plotly_chart(fig_ca, use_container_width=True)

                avg_eq = cape_allocs["Equity %"].mean()
                st.caption(f"Average equity allocation over backtest period: {avg_eq:.0f}%")

            # Backtest caveats
            with st.expander("⚠️ Backtest Limitations"):
                st.markdown("""
- **Survivorship bias:** The backtest uses countries present in both the CAPE dataset and ETF price history. Countries whose markets closed or ETFs that were delisted are excluded.
- **Equal-weight benchmark:** The benchmark equally weights all available countries, which may not have been investable at earlier dates.
- **No tax modelling:** Transaction costs are included but capital gains tax is not.
- **Covariance uses trailing 2-year monthly returns** — this partially addresses the horizon mismatch with CAPE-implied 10-year returns, but is still an approximation.
                """)

            # Trade log
            st.subheader("Historical Trades")
            trades_df = results["trades"]
            if len(trades_df) > 0:
                st.dataframe(trades_df, use_container_width=True, hide_index=True, height=400)
            else:
                st.write("No trades recorded.")
