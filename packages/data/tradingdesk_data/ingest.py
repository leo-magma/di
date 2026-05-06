from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from tradingdesk_data.connectors import DataConnector
from tradingdesk_data.db import connect, init_schema


@dataclass(frozen=True)
class IngestResult:
    symbol: str
    rows_fetched: int
    rows_upserted: int
    quality_issues: int


def record_data_quality_issue(
    *,
    symbol: str | None,
    asof_date: date | None,
    level: str,
    code: str,
    message: str,
    context: dict[str, Any] | None = None,
) -> None:
    init_schema()
    row = {
        "symbol": symbol.upper() if symbol else None,
        "date": asof_date,
        "level": level,
        "code": code,
        "message": message,
        "context_json": json.dumps(context or {}, ensure_ascii=False),
    }
    with connect(read_only=False) as con:
        dq_df = pd.DataFrame([row])
        con.register("df_dq", dq_df)
        con.execute(
            """
            INSERT INTO data_quality(symbol, date, level, code, message, context_json)
            SELECT symbol, date, level, code, message, context_json
            FROM df_dq;
            """
        )


def _quality_checks(df: pd.DataFrame) -> list[dict]:
    issues: list[dict] = []
    if df.empty:
        return issues
    # Basic sanity checks for trading desk day bars.
    for _, r in df.iterrows():
        d = r["date"]
        c = r.get("close")
        v = r.get("volume")
        if c is None or (isinstance(c, float) and (pd.isna(c) or c <= 0)):
            issues.append(
                {
                    "date": d,
                    "level": "error",
                    "code": "CLOSE_NON_POSITIVE",
                    "message": "close is missing or non-positive",
                    "context": {"close": None if pd.isna(c) else float(c)},
                }
            )
        if v is not None and isinstance(v, float) and (pd.isna(v) or v < 0):
            issues.append(
                {
                    "date": d,
                    "level": "warn",
                    "code": "VOLUME_NEGATIVE",
                    "message": "volume is missing or negative",
                    "context": {"volume": None if pd.isna(v) else float(v)},
                }
            )
    return issues


def ingest_symbol_daily(
    connector: DataConnector, symbol: str, start: date, end: date
) -> IngestResult:
    init_schema()
    try:
        df = connector.fetch_prices_daily(symbol=symbol, start=start, end=end)
    except Exception as e:  # noqa: BLE001
        record_data_quality_issue(
            symbol=symbol,
            asof_date=None,
            level="error",
            code="FETCH_FAILED",
            message=str(e),
            context={"provider": getattr(connector, "provider", None), "start": str(start), "end": str(end)},
        )
        return IngestResult(symbol=symbol.upper(), rows_fetched=0, rows_upserted=0, quality_issues=1)
    rows_fetched = 0 if df is None else int(len(df))
    if df is None or df.empty:
        return IngestResult(symbol=symbol, rows_fetched=0, rows_upserted=0, quality_issues=0)

    issues = _quality_checks(df)

    with connect(read_only=False) as con:
        con.register("df_prices", df)
        con.execute(
            """
            INSERT INTO prices_daily AS t
            SELECT
              symbol,
              date,
              open,
              high,
              low,
              close,
              adj_close,
              volume,
              provider,
              now() AS ingested_at
            FROM df_prices
            ON CONFLICT(symbol, date) DO UPDATE SET
              open=excluded.open,
              high=excluded.high,
              low=excluded.low,
              close=excluded.close,
              adj_close=excluded.adj_close,
              volume=excluded.volume,
              provider=excluded.provider,
              ingested_at=excluded.ingested_at
            ;
            """
        )
        rows_upserted = rows_fetched

        if issues:
            dq_rows = []
            for it in issues:
                dq_rows.append(
                    {
                        "symbol": symbol.upper(),
                        "date": it["date"],
                        "level": it["level"],
                        "code": it["code"],
                        "message": it["message"],
                        "context_json": json.dumps(it.get("context", {}), ensure_ascii=False),
                    }
                )
            dq_df = pd.DataFrame(dq_rows)
            con.register("df_dq", dq_df)
            con.execute(
                """
                INSERT INTO data_quality(symbol, date, level, code, message, context_json)
                SELECT symbol, date, level, code, message, context_json
                FROM df_dq;
                """
            )

    return IngestResult(
        symbol=symbol.upper(),
        rows_fetched=rows_fetched,
        rows_upserted=rows_upserted,
        quality_issues=len(issues),
    )


def ingest_prices_daily_df(df: pd.DataFrame, *, provider: str, symbol: str | None = None) -> IngestResult:
    """
    Ingest a dataframe that already contains daily OHLCV-like columns.
    Expected columns (case-insensitive mapping supported): date, open, high, low, close, adj_close, volume.
    """
    init_schema()
    if df is None or df.empty:
        return IngestResult(symbol=(symbol or "UNKNOWN"), rows_fetched=0, rows_upserted=0, quality_issues=0)

    df2 = df.copy()
    df2 = df2.rename(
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
            "Symbol": "symbol",
            "symbol": "symbol",
        }
    )

    if "date" not in df2.columns or "close" not in df2.columns:
        raise ValueError("CSV/DataFrame must contain at least 'date' and 'close'")

    df2["date"] = pd.to_datetime(df2["date"]).dt.date
    if "symbol" not in df2.columns:
        if not symbol:
            raise ValueError("symbol is required when dataframe has no 'symbol' column")
        df2["symbol"] = str(symbol).upper()
    else:
        df2["symbol"] = df2["symbol"].astype(str).str.upper()

    if "adj_close" not in df2.columns:
        df2["adj_close"] = df2["close"]
    for c in ["open", "high", "low", "volume"]:
        if c not in df2.columns:
            df2[c] = None

    df2["provider"] = provider
    cols = ["symbol", "date", "open", "high", "low", "close", "adj_close", "volume", "provider"]
    df2 = df2[cols].dropna(subset=["symbol", "date"]).drop_duplicates(subset=["symbol", "date"]).sort_values(
        ["symbol", "date"]
    )

    rows_fetched = int(len(df2))
    issues = _quality_checks(df2)

    with connect(read_only=False) as con:
        con.register("df_prices", df2)
        con.execute(
            """
            INSERT INTO prices_daily AS t
            SELECT
              symbol,
              date,
              open,
              high,
              low,
              close,
              adj_close,
              volume,
              provider,
              now() AS ingested_at
            FROM df_prices
            ON CONFLICT(symbol, date) DO UPDATE SET
              open=excluded.open,
              high=excluded.high,
              low=excluded.low,
              close=excluded.close,
              adj_close=excluded.adj_close,
              volume=excluded.volume,
              provider=excluded.provider,
              ingested_at=excluded.ingested_at
            ;
            """
        )

        if issues:
            dq_rows = []
            for it in issues:
                dq_rows.append(
                    {
                        "symbol": it.get("symbol", None) or (symbol.upper() if symbol else None),
                        "date": it["date"],
                        "level": it["level"],
                        "code": it["code"],
                        "message": it["message"],
                        "context_json": json.dumps(it.get("context", {}), ensure_ascii=False),
                    }
                )
            dq_df = pd.DataFrame(dq_rows)
            con.register("df_dq", dq_df)
            con.execute(
                """
                INSERT INTO data_quality(symbol, date, level, code, message, context_json)
                SELECT symbol, date, level, code, message, context_json
                FROM df_dq;
                """
            )

    out_symbol = str(symbol).upper() if symbol else "MULTI"
    return IngestResult(symbol=out_symbol, rows_fetched=rows_fetched, rows_upserted=rows_fetched, quality_issues=len(issues))

