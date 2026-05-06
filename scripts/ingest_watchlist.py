from __future__ import annotations

import argparse
from datetime import date

from tradingdesk_data.connectors import get_connector, parse_iso_date
from tradingdesk_data.ingest import ingest_symbol_daily


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest daily prices for a watchlist into DuckDB.")
    p.add_argument("--symbols", required=True, help='Comma separated, e.g. "AAPL,MSFT,GOOGL"')
    p.add_argument("--provider", default="stooq", help="Data provider (default: stooq)")
    p.add_argument("--start", default="2010-01-01", help="YYYY-MM-DD")
    p.add_argument("--end", default=str(date.today()), help="YYYY-MM-DD")
    return p.parse_args()


def main() -> None:
    # Backward-compatible wrapper. Prefer: scripts/tdi.py ingest ...
    args = _parse_args()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    connector = get_connector(args.provider)
    start = parse_iso_date(args.start)
    end = parse_iso_date(args.end)

    total_rows = 0
    total_issues = 0
    for sym in symbols:
        res = ingest_symbol_daily(connector=connector, symbol=sym, start=start, end=end)
        total_rows += res.rows_upserted
        total_issues += res.quality_issues
        print(
            f"{res.symbol}: fetched={res.rows_fetched} upserted={res.rows_upserted} quality_issues={res.quality_issues}"
        )
    print(f"TOTAL: upserted={total_rows} quality_issues={total_issues}")


if __name__ == "__main__":
    main()

