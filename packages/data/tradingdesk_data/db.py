from __future__ import annotations

from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Iterator

import duckdb

from tradingdesk_data.settings import get_paths


def ensure_dirs() -> None:
    paths = get_paths()
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    paths.logs_dir.mkdir(parents=True, exist_ok=True)


def get_db_path() -> Path:
    ensure_dirs()
    return get_paths().duckdb_path


@contextmanager
def connect(read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    db_path = str(get_db_path())
    con = duckdb.connect(database=db_path, read_only=read_only)
    try:
        con.execute("PRAGMA enable_progress_bar=false;")
        yield con
    finally:
        con.close()


def init_schema() -> None:
    ensure_dirs()
    with connect(read_only=False) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS prices_daily (
              symbol VARCHAR NOT NULL,
              date DATE NOT NULL,
              open DOUBLE,
              high DOUBLE,
              low DOUBLE,
              close DOUBLE,
              adj_close DOUBLE,
              volume DOUBLE,
              provider VARCHAR,
              ingested_at TIMESTAMP DEFAULT now(),
              PRIMARY KEY(symbol, date)
            );
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS data_quality (
              id UUID DEFAULT uuid() PRIMARY KEY,
              symbol VARCHAR,
              date DATE,
              level VARCHAR NOT NULL,
              code VARCHAR NOT NULL,
              message VARCHAR NOT NULL,
              context_json VARCHAR,
              created_at TIMESTAMP DEFAULT now()
            );
            """
        )

def get_last_price_date(symbol: str) -> date | None:
    """
    Latest date stored for a symbol (prices_daily).
    """
    init_schema()
    sym = symbol.strip().upper()
    with connect(read_only=True) as con:
        v = con.execute("SELECT max(date) FROM prices_daily WHERE symbol = ?", [sym]).fetchone()[0]
    if v is None:
        return None
    # duckdb may return datetime/date; normalize
    return v if isinstance(v, date) else v.date()


def next_ingest_start(symbol: str, default_start: date) -> date:
    """
    Incremental ingest start date: (last_date + 1) if exists, else default_start.
    """
    last = get_last_price_date(symbol)
    if last is None:
        return default_start
    return last + timedelta(days=1)
