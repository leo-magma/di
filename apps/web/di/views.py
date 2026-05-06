from __future__ import annotations

from datetime import date
from io import StringIO
from typing import Any

from django.http import HttpRequest, HttpResponse
from django.shortcuts import render

import pandas as pd
import plotly.express as px
import plotly.io as pio
import numpy as np

from di.forms import IngestForm
from tradingdesk_core.bootstrap import block_bootstrap_paths
from tradingdesk_core.backtest import rolling_factor_var_backtest
from tradingdesk_core.factor_model import factor_contribution_to_var, fit_single_factor
from tradingdesk_core.pnl import simulate_portfolio_pnl
from tradingdesk_core.recommend import scale_to_target_var
from tradingdesk_core.risk import max_drawdown_sims, var_es_from_pnl
from tradingdesk_core.scenarios import apply_correlation_break, apply_historical_shock, apply_vol_up
from tradingdesk_data.connectors import get_connector
from tradingdesk_data.db import connect, init_schema
from tradingdesk_data.ingest import ingest_prices_daily_df, ingest_symbol_daily


def _safe_records(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    out: list[dict[str, Any]] = []
    for r in df.to_dict(orient="records"):
        rr: dict[str, Any] = {}
        for k, v in r.items():
            if pd.isna(v):
                rr[k] = None
            elif isinstance(v, (pd.Timestamp,)):
                rr[k] = v.to_pydatetime().strftime("%Y-%m-%d %H:%M:%S")
            else:
                rr[k] = v
        out.append(rr)
    return out


def _db_summary() -> dict[str, Any]:
    init_schema()
    with connect(read_only=True) as con:
        n_prices = con.execute("select count(*) as n from prices_daily").fetchone()[0]
        n_symbols = con.execute("select count(distinct symbol) as n from prices_daily").fetchone()[0]
        last_date = con.execute("select max(date) from prices_daily").fetchone()[0]
        n_dq = con.execute("select count(*) as n from data_quality").fetchone()[0]
    return {
        "rows_prices_daily": int(n_prices),
        "symbols": int(n_symbols),
        "last_date": last_date,
        "dq_rows": int(n_dq),
    }


def overview(request: HttpRequest) -> HttpResponse:
    init_schema()
    watchlist_s = (request.GET.get("watchlist") or "AAPL,MSFT").strip()
    symbols = [s.strip().upper() for s in watchlist_s.split(",") if s.strip()]

    prices_wide = pd.DataFrame()
    table_rows: list[dict[str, Any]] = []
    chart_html: str | None = None

    if symbols:
        with connect(read_only=True) as con:
            df = con.execute(
                """
                SELECT symbol, date, adj_close
                FROM prices_daily
                WHERE symbol IN (SELECT * FROM unnest(?))
                ORDER BY date ASC, symbol ASC
                """,
                [symbols],
            ).fetchdf()
        if df is not None and not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            prices_wide = df.pivot(index="date", columns="symbol", values="adj_close").sort_index()
            latest = prices_wide.dropna(how="all").iloc[-1]
            prev = prices_wide.dropna(how="all").iloc[-2] if len(prices_wide) >= 2 else latest
            view = pd.DataFrame(
                {
                    "symbol": latest.index,
                    "close": latest.values,
                    "ret_1d": (latest.values / prev.values) - 1.0,
                }
            ).sort_values("ret_1d")
            table_rows = view.to_dict(orient="records")

            fig = px.line(prices_wide, title="Prices (adj_close)")
            fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=420, legend_title_text="")
            chart_html = pio.to_html(fig, include_plotlyjs=False, full_html=False)

    return render(
        request,
        "di/overview.html",
        {
            "title": "Overview",
            "db_summary": _db_summary(),
            "watchlist": watchlist_s,
            "table_rows": table_rows,
            "chart_html": chart_html,
            "has_data": bool(table_rows),
        },
    )


def ingest(request: HttpRequest) -> HttpResponse:
    init_schema()
    results: list[dict[str, Any]] = []
    error: str | None = None
    last_dq: list[dict[str, Any]] = []

    if request.method == "POST":
        form = IngestForm(request.POST, request.FILES)
        if form.is_valid():
            provider = form.cleaned_data["provider"]
            start = form.cleaned_data["start"]
            end = form.cleaned_data["end"]

            try:
                if provider == "csv_upload":
                    f = form.cleaned_data["csv_file"]
                    upload_symbol = (form.cleaned_data.get("upload_symbol") or "").strip().upper() or None
                    raw = f.read()
                    df = pd.read_csv(StringIO(raw.decode("utf-8", errors="ignore")))
                    res = ingest_prices_daily_df(df, provider="csv_upload", symbol=upload_symbol)
                    results.append(
                        {
                            "symbol": res.symbol,
                            "rows_fetched": res.rows_fetched,
                            "rows_upserted": res.rows_upserted,
                            "quality_issues": res.quality_issues,
                        }
                    )
                else:
                    symbols = [s.strip().upper() for s in form.cleaned_data["symbols"].split(",") if s.strip()]
                    conn = get_connector(provider)
                    for sym in symbols:
                        res = ingest_symbol_daily(connector=conn, symbol=sym, start=start, end=end)
                        results.append(
                            {
                                "symbol": res.symbol,
                                "rows_fetched": res.rows_fetched,
                                "rows_upserted": res.rows_upserted,
                                "quality_issues": res.quality_issues,
                            }
                        )
            except Exception as e:  # noqa: BLE001
                error = str(e)
        else:
            error = "Invalid form input."
    else:
        form = IngestForm()

    with connect(read_only=True) as con:
        dq = con.execute(
            """
            SELECT created_at, symbol, date, level, code, message
            FROM data_quality
            ORDER BY created_at DESC
            LIMIT 20
            """
        ).fetchdf()
    last_dq = _safe_records(dq)

    return render(
        request,
        "di/ingest.html",
        {
            "title": "Ingest",
            "db_summary": _db_summary(),
            "today": date.today(),
            "form": form,
            "results": results,
            "error": error,
            "last_dq": last_dq,
        },
    )


def single_name(request: HttpRequest) -> HttpResponse:
    init_schema()
    symbol = (request.GET.get("symbol") or "AAPL").strip().upper()
    horizon = int(request.GET.get("horizon") or 20)
    n_sims = int(request.GET.get("n_sims") or 5000)
    block = int(request.GET.get("block") or 5)
    scenario = (request.GET.get("scenario") or "base").strip().lower()
    vol_mult = float(request.GET.get("vol_mult") or 1.5)
    corr_mult = float(request.GET.get("corr_mult") or 1.25)
    shock = float(request.GET.get("shock") or -0.05)

    prices = pd.DataFrame()
    chart_html = None
    pnl_hist_html = None
    metrics: dict[str, Any] | None = None

    if symbol:
        with connect(read_only=True) as con:
            df = con.execute(
                """
                SELECT date, adj_close
                FROM prices_daily
                WHERE symbol = ?
                ORDER BY date ASC
                """,
                [symbol],
            ).fetchdf()
        if df is not None and not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            prices = df.set_index("date")[["adj_close"]].rename(columns={"adj_close": symbol})
            fig = px.line(prices, title=f"{symbol} price (adj_close)")
            fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=320)
            chart_html = pio.to_html(fig, include_plotlyjs=False, full_html=False)

            rets = np.log(prices).diff().dropna()
            if len(rets) >= 60:
                paths = block_bootstrap_paths(rets, horizon_days=horizon, n_sims=n_sims, block_size=block, seed=42)
                if scenario == "volup":
                    paths = apply_vol_up(paths, vol_mult=vol_mult)
                elif scenario == "correlationbreak":
                    paths = apply_correlation_break(paths, corr_mult=corr_mult)
                elif scenario == "historicalshock":
                    paths = apply_historical_shock(paths, shock_log_return=float(np.log(1.0 + shock)))

                sim = simulate_portfolio_pnl(paths, weights=np.array([1.0]), initial_value=1_000_000.0)
                stats = var_es_from_pnl(sim["pnl"], alpha=0.01)
                dd = max_drawdown_sims(sim["values"])
                metrics = {
                    "var": stats["var"],
                    "es": stats["es"],
                    "median_dd": float(np.median(dd)),
                }
                fig2 = px.histogram(pd.DataFrame({"pnl": sim["pnl"]}), x="pnl", nbins=60, title="Terminal PnL")
                fig2.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=320)
                pnl_hist_html = pio.to_html(fig2, include_plotlyjs=False, full_html=False)

    return render(
        request,
        "di/single_name.html",
        {
            "title": "Single Name",
            "db_summary": _db_summary(),
            "symbol": symbol,
            "horizon": horizon,
            "n_sims": n_sims,
            "block": block,
            "scenario": scenario,
            "vol_mult": vol_mult,
            "corr_mult": corr_mult,
            "shock": shock,
            "chart_html": chart_html,
            "pnl_hist_html": pnl_hist_html,
            "metrics": metrics,
            "has_prices": not prices.empty,
        },
    )


def portfolio(request: HttpRequest) -> HttpResponse:
    init_schema()
    symbols_s = (request.GET.get("symbols") or "AAPL,MSFT").strip()
    weights_s = (request.GET.get("weights") or "0.5,0.5").strip()
    horizon = int(request.GET.get("horizon") or 20)
    n_sims = int(request.GET.get("n_sims") or 5000)
    block = int(request.GET.get("block") or 5)
    target_var = float(request.GET.get("target_var") or 200000.0)

    symbols = [s.strip().upper() for s in symbols_s.split(",") if s.strip()]
    weights: list[float] = []
    error: str | None = None
    pnl_hist_html = None
    metrics: dict[str, Any] | None = None
    rec: dict[str, Any] | None = None

    try:
        weights = [float(x.strip()) for x in weights_s.split(",") if x.strip()]
        if not symbols or len(symbols) != len(weights):
            raise ValueError("Symbols and weights must be the same length.")

        with connect(read_only=True) as con:
            df = con.execute(
                """
                SELECT symbol, date, adj_close
                FROM prices_daily
                WHERE symbol IN (SELECT * FROM unnest(?))
                ORDER BY date ASC, symbol ASC
                """,
                [symbols],
            ).fetchdf()
        if df is None or df.empty:
            raise ValueError("No data for symbols. Ingest first.")

        df["date"] = pd.to_datetime(df["date"])
        prices_wide = df.pivot(index="date", columns="symbol", values="adj_close").sort_index()
        rets = np.log(prices_wide).diff().dropna()
        if len(rets) < 60:
            raise ValueError("Not enough history (need ~60+ days).")

        paths = block_bootstrap_paths(rets, horizon_days=horizon, n_sims=n_sims, block_size=block, seed=7)
        sim = simulate_portfolio_pnl(paths, weights=np.asarray(weights, dtype=float), initial_value=10_000_000.0)
        stats = var_es_from_pnl(sim["pnl"], alpha=0.01)
        dd = max_drawdown_sims(sim["values"])
        metrics = {
            "var": stats["var"],
            "es": stats["es"],
            "median_dd": float(np.median(dd)),
        }
        rec = scale_to_target_var(np.asarray(weights, dtype=float), sim["pnl"], target_var=target_var, alpha=0.01)

        fig2 = px.histogram(pd.DataFrame({"pnl": sim["pnl"]}), x="pnl", nbins=60, title="Terminal PnL")
        fig2.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=320)
        pnl_hist_html = pio.to_html(fig2, include_plotlyjs=False, full_html=False)
    except Exception as e:  # noqa: BLE001
        error = str(e)

    return render(
        request,
        "di/portfolio.html",
        {
            "title": "Portfolio",
            "db_summary": _db_summary(),
            "symbols": symbols_s,
            "weights": weights_s,
            "horizon": horizon,
            "n_sims": n_sims,
            "block": block,
            "target_var": target_var,
            "error": error,
            "metrics": metrics,
            "rec": rec,
            "pnl_hist_html": pnl_hist_html,
        },
    )


def data_quality(request: HttpRequest) -> HttpResponse:
    init_schema()
    with connect(read_only=True) as con:
        dq = con.execute(
            """
            SELECT created_at, symbol, date, level, code, message
            FROM data_quality
            ORDER BY created_at DESC
            LIMIT 200
            """
        ).fetchdf()
    rows = _safe_records(dq)
    return render(
        request,
        "di/data_quality.html",
        {
            "title": "Data Quality",
            "db_summary": _db_summary(),
            "rows": rows,
        },
    )


def model_monitor(request: HttpRequest) -> HttpResponse:
    """
    Market-factor (SPY) model monitor + rolling VaR backtest for a watchlist portfolio.
    """
    init_schema()
    watchlist_s = (request.GET.get("watchlist") or "AAPL,MSFT,SPY").strip()
    symbols = [s.strip().upper() for s in watchlist_s.split(",") if s.strip()]
    factor_symbol = (request.GET.get("factor") or "SPY").strip().upper()
    window = int(request.GET.get("window") or 252)
    alpha = float(request.GET.get("alpha") or 0.01)

    # equal-weight on non-factor assets by default
    assets = [s for s in symbols if s != factor_symbol]
    if not assets:
        assets = [s for s in symbols if s]
    weights = np.ones(len(assets), dtype=float) / max(1, len(assets))

    error: str | None = None
    beta_rows: list[dict[str, Any]] = []
    contrib: dict[str, Any] | None = None
    bt_summary: dict[str, Any] | None = None
    bt_chart_html: str | None = None
    regime: str | None = None

    try:
        # Load prices from DuckDB
        with connect(read_only=True) as con:
            df = con.execute(
                """
                SELECT symbol, date, adj_close
                FROM prices_daily
                WHERE symbol IN (SELECT * FROM unnest(?))
                ORDER BY date ASC, symbol ASC
                """,
                [list({*assets, factor_symbol})],
            ).fetchdf()
        if df is None or df.empty:
            raise ValueError("No data. Ingest assets + factor first.")

        df["date"] = pd.to_datetime(df["date"])
        px = df.pivot(index="date", columns="symbol", values="adj_close").sort_index()
        if factor_symbol not in px.columns:
            raise ValueError(f"Missing factor symbol data: {factor_symbol}")
        if any(a not in px.columns for a in assets):
            raise ValueError("Missing some asset data. Ingest the watchlist symbols.")

        asset_px = px[assets]
        factor_px = px[factor_symbol]
        asset_rets = np.log(asset_px).diff().dropna()
        factor_rets = np.log(factor_px).diff().dropna()

        # Regime: market realized vol (20d) high/low
        m = factor_rets.reindex(asset_rets.index).dropna()
        vol20 = float(m.rolling(20).std().iloc[-1]) if len(m) >= 25 else float("nan")
        if np.isfinite(vol20):
            regime = "HighVol" if vol20 > 0.02 else "LowVol"

        # Factor fit (full sample)
        res = fit_single_factor(asset_rets, factor_rets)
        beta_rows = (
            pd.DataFrame({"asset": res.beta.index, "beta": res.beta.values, "resid_var": res.resid_var.values})
            .sort_values("beta", ascending=False)
            .to_dict(orient="records")
        )
        contrib = factor_contribution_to_var(res, weights=weights, alpha=alpha)

        # Rolling VaR backtest for the equal-weight portfolio
        bt_df, bt_sum = rolling_factor_var_backtest(
            asset_returns=asset_rets,
            factor_returns=factor_rets,
            weights=weights,
            window=window,
            alpha=alpha,
        )
        bt_summary = {
            "n": bt_sum.n,
            "breach_rate": bt_sum.breach_rate,
            "avg_pred_sigma": bt_sum.avg_pred_sigma,
            "avg_realized_abs": bt_sum.avg_realized_abs,
        }

        fig = px.line(
            bt_df.reset_index(),
            x="date",
            y=["realized_port_ret", "predicted_var_loss"],
            title="Rolling backtest: realized return vs predicted VaR(loss)",
        )
        fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=420, legend_title_text="")
        bt_chart_html = pio.to_html(fig, include_plotlyjs=False, full_html=False)

    except Exception as e:  # noqa: BLE001
        error = str(e)

    return render(
        request,
        "di/model_monitor.html",
        {
            "title": "Model Monitor",
            "db_summary": _db_summary(),
            "watchlist": watchlist_s,
            "factor": factor_symbol,
            "window": window,
            "alpha": alpha,
            "assets": assets,
            "regime": regime,
            "error": error,
            "beta_rows": beta_rows,
            "contrib": contrib,
            "bt_summary": bt_summary,
            "bt_chart_html": bt_chart_html,
        },
    )

# Create your views here.
