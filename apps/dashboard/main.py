from __future__ import annotations

from datetime import date
from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from tradingdesk_core.bootstrap import block_bootstrap_paths
from tradingdesk_core.data_access import log_returns, prices_wide
from tradingdesk_core.pnl import simulate_portfolio_pnl
from tradingdesk_core.recommend import scale_to_target_var
from tradingdesk_core.risk import max_drawdown_sims, var_es_from_pnl
from tradingdesk_core.scenarios import apply_correlation_break, apply_historical_shock, apply_vol_up
from tradingdesk_data.connectors import get_connector
from tradingdesk_data.db import connect, get_db_path, init_schema
from tradingdesk_data.ingest import ingest_prices_daily_df, ingest_symbol_daily


def _db_summary() -> dict[str, object]:
    with connect(read_only=True) as con:
        n_prices = con.execute("select count(*) as n from prices_daily").fetchone()[0]
        n_symbols = con.execute("select count(distinct symbol) as n from prices_daily").fetchone()[0]
        last_date = con.execute("select max(date) from prices_daily").fetchone()[0]
        n_dq = con.execute("select count(*) as n from data_quality").fetchone()[0]
    return {"rows_prices_daily": int(n_prices), "symbols": int(n_symbols), "last_date": last_date, "dq_rows": int(n_dq)}


def _overview_page(default_watchlist: list[str]) -> None:
    st.subheader("DeskOverview")

    watchlist = st.text_input("Watchlist (comma separated)", value=",".join(default_watchlist))
    symbols = [s.strip().upper() for s in watchlist.split(",") if s.strip()]
    if not symbols:
        st.warning("Please input at least one symbol.")
        return

    px_wide = prices_wide(symbols=symbols)
    if px_wide.empty:
        st.warning("No data in DuckDB yet. Use the ingest section in the sidebar.")
        return

    latest = px_wide.dropna(how="all").iloc[-1]
    prev = px_wide.dropna(how="all").iloc[-2] if len(px_wide) >= 2 else latest
    df = pd.DataFrame(
        {
            "symbol": latest.index,
            "close": latest.values,
            "ret_1d": (latest.values / prev.values) - 1.0,
        }
    ).sort_values("ret_1d")
    st.dataframe(df, use_container_width=True)
    st.plotly_chart(px.line(px_wide, title="Prices (adj_close)"), use_container_width=True)


def _single_name_page(default_symbol: str) -> None:
    st.subheader("SingleName")
    symbol = st.text_input("Symbol", value=default_symbol).strip().upper()
    if not symbol:
        return

    prices = prices_wide([symbol])
    if prices.empty:
        st.warning("No data for this symbol. Ingest first.")
        return
    st.plotly_chart(px.line(prices, title=f"{symbol} price"), use_container_width=True)

    rets = log_returns(prices).dropna()
    if rets.empty or len(rets) < 60:
        st.warning("Not enough history for simulation (need ~60+ days).")
        return

    horizon = st.slider("Horizon (trading days)", 1, 60, 20)
    n_sims = st.slider("Simulations", 500, 20000, 5000, step=500)
    block = st.slider("Block size (days)", 1, 20, 5)

    scenario = st.selectbox("Scenario", ["Base (bootstrap)", "VolUp", "CorrelationBreak", "HistoricalShock"])
    vol_mult = st.slider("Vol multiplier (VolUp)", 1.0, 3.0, 1.5, step=0.1)
    corr_mult = st.slider("Corr multiplier (CorrelationBreak)", 1.0, 3.0, 1.25, step=0.05)
    shock = st.slider("Shock (HistoricalShock, 1-day simple return)", -0.2, 0.0, -0.05, step=0.01)

    paths = block_bootstrap_paths(rets, horizon_days=horizon, n_sims=n_sims, block_size=block, seed=42)
    if scenario == "VolUp":
        paths = apply_vol_up(paths, vol_mult=vol_mult)
    elif scenario == "CorrelationBreak":
        paths = apply_correlation_break(paths, corr_mult=corr_mult)
    elif scenario == "HistoricalShock":
        paths = apply_historical_shock(paths, shock_log_return=float(np.log(1.0 + shock)))

    sim = simulate_portfolio_pnl(paths, weights=np.array([1.0]), initial_value=1_000_000.0)
    stats = var_es_from_pnl(sim["pnl"], alpha=0.01)
    dd = max_drawdown_sims(sim["values"])
    st.metric("VaR(1%)", f"{stats['var']:.0f}")
    st.metric("ES(1%)", f"{stats['es']:.0f}")
    st.metric("Median Max DD", f"{np.median(dd)*100:.1f}%")

    st.plotly_chart(px.histogram(pd.DataFrame({"pnl": sim["pnl"]}), x="pnl", nbins=60, title="Terminal PnL"), use_container_width=True)


def _portfolio_page(default_watchlist: list[str]) -> None:
    st.subheader("Portfolio")
    symbols_s = st.text_input("Symbols (comma separated)", value=",".join(default_watchlist))
    weights_s = st.text_input("Weights (comma separated, same length)", value=",".join(["0.5", "0.5"][: len(default_watchlist)]))

    symbols = [s.strip().upper() for s in symbols_s.split(",") if s.strip()]
    weights = [float(x.strip()) for x in weights_s.split(",") if x.strip()]
    if not symbols or len(symbols) != len(weights):
        st.warning("Symbols and weights must be same length.")
        return

    prices = prices_wide(symbols)
    if prices.empty:
        st.warning("No data for portfolio symbols. Ingest first.")
        return
    rets = log_returns(prices).dropna()
    if rets.empty or len(rets) < 60:
        st.warning("Not enough history for simulation (need ~60+ days).")
        return

    horizon = st.slider("Horizon (days)", 1, 60, 20, key="p_h")
    n_sims = st.slider("Simulations", 500, 20000, 5000, step=500, key="p_s")
    block = st.slider("Block size", 1, 20, 5, key="p_b")
    target_var = st.number_input("Target VaR(1%) (JPY)", min_value=1000.0, value=200000.0, step=1000.0)

    paths = block_bootstrap_paths(rets, horizon_days=horizon, n_sims=n_sims, block_size=block, seed=7)
    sim = simulate_portfolio_pnl(paths, weights=np.asarray(weights, dtype=float), initial_value=10_000_000.0)
    stats = var_es_from_pnl(sim["pnl"], alpha=0.01)
    rec = scale_to_target_var(np.asarray(weights, dtype=float), sim["pnl"], target_var=target_var, alpha=0.01)

    c1, c2, c3 = st.columns(3)
    c1.metric("VaR(1%)", f"{stats['var']:.0f}")
    c2.metric("ES(1%)", f"{stats['es']:.0f}")
    c3.metric("Recommended scale", f"{rec['scale']:.2f}")
    st.write({"recommended_weights": {s: float(w) for s, w in zip(symbols, rec["recommended_weights"])}})
    st.plotly_chart(px.histogram(pd.DataFrame({"pnl": sim["pnl"]}), x="pnl", nbins=60, title="Terminal PnL"), use_container_width=True)


def _model_monitor_page() -> None:
    st.subheader("ModelMonitor / Data Quality")
    with connect(read_only=True) as con:
        dq = con.execute(
            """
            SELECT created_at, symbol, date, level, code, message, context_json
            FROM data_quality
            ORDER BY created_at DESC
            LIMIT 200
            """
        ).fetchdf()
    if dq is None or dq.empty:
        st.info("No data quality issues logged yet.")
        return
    st.dataframe(dq, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="TradingDesk DI", layout="wide")
    st.title("Trading DI Dashboard")

    init_schema()
    st.caption(f"DuckDB: {get_db_path()}")
    st.write(_db_summary())

    default_watchlist = ["AAPL", "MSFT"]

    with st.sidebar:
        st.header("Controls")
        page = st.radio("Page", ["DeskOverview", "SingleName", "Portfolio", "ModelMonitor"], index=0)

        st.divider()
        st.subheader("Ingest (daily)")
        provider = st.selectbox("Provider", ["yfinance", "stooq", "local_csv", "csv_upload"], index=0)
        symbols = st.text_input("Symbols", value=",".join(default_watchlist))
        start = st.date_input("Start", value=date(2015, 1, 1))
        end = st.date_input("End", value=date.today())
        uploaded = None
        upload_symbol = None
        if provider == "csv_upload":
            st.caption("Upload one CSV (single symbol) or multi-symbol CSV with 'symbol' column.")
            uploaded = st.file_uploader("CSV file", type=["csv"])
            upload_symbol = st.text_input("Symbol (optional if CSV has symbol column)", value=default_watchlist[0])

        if st.button("Run ingest now"):
            syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
            if provider == "csv_upload":
                if uploaded is None:
                    st.error("Please upload a CSV file.")
                else:
                    df = pd.read_csv(StringIO(uploaded.getvalue().decode("utf-8", errors="ignore")))
                    res = ingest_prices_daily_df(
                        df,
                        provider="csv_upload",
                        symbol=(upload_symbol.strip().upper() if upload_symbol else None),
                    )
                    st.write(res)
                    st.rerun()
            else:
                conn = get_connector(provider)
                for sym in syms:
                    res = ingest_symbol_daily(connector=conn, symbol=sym, start=start, end=end)
                    st.write(res)
                st.rerun()

        if provider == "local_csv":
            st.info("Place CSV files in `data/import/SYMBOL.csv` (e.g. `data/import/AAPL.csv`).")
        if provider == "yfinance":
            st.info("Uses Yahoo Finance via `yfinance` (may be blocked by network policies).")

    if page == "DeskOverview":
        _overview_page(default_watchlist)
    elif page == "SingleName":
        _single_name_page(default_symbol=default_watchlist[0])
    elif page == "Portfolio":
        _portfolio_page(default_watchlist=default_watchlist[:2])
    else:
        _model_monitor_page()


if __name__ == "__main__":
    main()

