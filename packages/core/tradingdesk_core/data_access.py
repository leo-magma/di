from __future__ import annotations

from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd

from tradingdesk_data.db import connect, init_schema


def load_prices_daily(
    symbols: Iterable[str],
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    """Long dataframe: symbol,date,close,adj_close,volume,provider."""
    init_schema()
    syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    if not syms:
        return pd.DataFrame(columns=["symbol", "date", "close", "adj_close", "volume", "provider"])

    where = ["symbol IN (SELECT * FROM unnest(?))"]
    params: list[object] = [syms]
    if start is not None:
        where.append("date >= ?")
        params.append(start)
    if end is not None:
        where.append("date <= ?")
        params.append(end)

    with connect(read_only=True) as con:
        df = con.execute(
            f"""
            SELECT symbol, date, close, adj_close, volume, provider
            FROM prices_daily
            WHERE {' AND '.join(where)}
            ORDER BY date ASC, symbol ASC
            """,
            params,
        ).fetchdf()

    if df is None or df.empty:
        return pd.DataFrame(columns=["symbol", "date", "close", "adj_close", "volume", "provider"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def prices_wide(
    symbols: Iterable[str],
    start: date | None = None,
    end: date | None = None,
    price_col: str = "adj_close",
) -> pd.DataFrame:
    """Wide dataframe indexed by date with one column per symbol."""
    df = load_prices_daily(symbols=symbols, start=start, end=end)
    if df.empty:
        return pd.DataFrame()
    if price_col not in df.columns:
        raise ValueError(f"Unknown price_col: {price_col}")
    return df.pivot(index="date", columns="symbol", values=price_col).sort_index()


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns: ln(P_t / P_{t-1})."""
    if prices is None or prices.empty:
        return pd.DataFrame()
    px = prices.sort_index().apply(pd.to_numeric, errors="coerce")
    lr = np.log(px).diff()
    return lr.dropna(how="all")

