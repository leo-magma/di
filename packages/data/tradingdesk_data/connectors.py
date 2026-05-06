from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Protocol

import pandas as pd
import requests
from io import StringIO
import yfinance as yf


@dataclass(frozen=True)
class PriceBarDaily:
    symbol: str
    date: date
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    adj_close: float | None
    volume: float | None
    provider: str


class DataConnector(Protocol):
    provider: str

    def fetch_prices_daily(self, symbol: str, start: date, end: date) -> pd.DataFrame: ...


class StooqConnector:
    provider = "stooq"

    def fetch_prices_daily(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        stooq_symbol = symbol
        if "." not in stooq_symbol:
            stooq_symbol = f"{symbol.lower()}.us"

        # Stooq offers direct CSV endpoint; this is more robust than pandas-datareader in locked-down networks.
        # Example: https://stooq.com/q/d/l/?s=aapl.us&i=d
        url = "https://stooq.com/q/d/l/"
        r = requests.get(url, params={"s": stooq_symbol, "i": "d"}, timeout=30)
        r.raise_for_status()
        if "Date,Open,High,Low,Close" not in r.text.splitlines()[0]:
            raise ValueError("Stooq returned non-CSV response (network blocked or HTML error).")
        df = pd.read_csv(StringIO(r.text), parse_dates=["Date"])
        if df is None or df.empty:
            return pd.DataFrame()

        df = df.rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df = df.sort_values("date")

        df["symbol"] = symbol.upper()
        df["adj_close"] = df["close"]
        df["provider"] = self.provider
        cols = ["symbol", "date", "open", "high", "low", "close", "adj_close", "volume", "provider"]
        return df[cols].reset_index(drop=True)


class LocalCsvConnector:
    provider = "local_csv"

    def __init__(self, import_dir: Path):
        self.import_dir = import_dir

    def fetch_prices_daily(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        sym = symbol.upper()
        path = self.import_dir / f"{sym}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing local CSV: {path}")
        df = pd.read_csv(path)
        df = df.rename(
            columns={
                "Date": "date",
                "date": "date",
                "Open": "open",
                "open": "open",
                "High": "high",
                "high": "high",
                "Low": "low",
                "low": "low",
                "Close": "close",
                "close": "close",
                "Adj Close": "adj_close",
                "adj_close": "adj_close",
                "Volume": "volume",
                "volume": "volume",
            }
        )
        if "date" not in df.columns or "close" not in df.columns:
            raise ValueError(f"CSV must contain at least date and close columns: {path}")
        df["date"] = pd.to_datetime(df["date"]).dt.date
        if "adj_close" not in df.columns:
            df["adj_close"] = df["close"]
        if "open" not in df.columns:
            df["open"] = None
        if "high" not in df.columns:
            df["high"] = None
        if "low" not in df.columns:
            df["low"] = None
        if "volume" not in df.columns:
            df["volume"] = None

        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df = df.sort_values("date")
        df["symbol"] = sym
        df["provider"] = self.provider
        cols = ["symbol", "date", "open", "high", "low", "close", "adj_close", "volume", "provider"]
        return df[cols].reset_index(drop=True)


class YFinanceConnector:
    provider = "yfinance"

    def fetch_prices_daily(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        sym = symbol.strip().upper()
        df = yf.download(
            tickers=sym,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if df is None or df.empty:
            return pd.DataFrame()

        # Normalize MultiIndex columns (can happen depending on yfinance version/settings)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns.to_list()]

        df = df.reset_index()
        # yfinance uses "Date" or "Datetime" depending on response
        if "Date" in df.columns:
            df = df.rename(columns={"Date": "date"})
        elif "Datetime" in df.columns:
            df = df.rename(columns={"Datetime": "date"})
        elif "index" in df.columns:
            # when the index has no name, reset_index creates "index"
            df = df.rename(columns={"index": "date"})
        else:
            raise ValueError(f"yfinance response missing date column. columns={list(df.columns)}")

        df = df.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.date
        if "adj_close" not in df.columns:
            df["adj_close"] = df["close"]
        for c in ["open", "high", "low", "volume"]:
            if c not in df.columns:
                df[c] = None
        df["symbol"] = sym
        df["provider"] = self.provider
        cols = ["symbol", "date", "open", "high", "low", "close", "adj_close", "volume", "provider"]
        return df[cols].dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)


def get_connector(provider: str) -> DataConnector:
    p = provider.strip().lower()
    if p == "stooq":
        return StooqConnector()
    if p in {"yfinance", "yf", "yahoo"}:
        return YFinanceConnector()
    if p in {"local_csv", "local"}:
        from tradingdesk_data.settings import get_paths

        paths = get_paths()
        import_dir = paths.data_dir / "import"
        import_dir.mkdir(parents=True, exist_ok=True)
        return LocalCsvConnector(import_dir=import_dir)
    raise ValueError(f"Unsupported provider: {provider}")


def parse_iso_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()

