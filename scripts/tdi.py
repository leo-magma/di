from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from tradingdesk_data.connectors import get_connector, parse_iso_date
from tradingdesk_data.db import connect, init_schema, next_ingest_start
from tradingdesk_data.ingest import IngestResult, ingest_prices_daily_df, ingest_symbol_daily, record_data_quality_issue
from tradingdesk_data.settings import get_paths


@dataclass(frozen=True)
class RunSummary:
    provider: str
    start: str
    end: str
    symbols: list[str]
    results: list[dict[str, Any]]
    total_upserted: int
    total_quality_issues: int


def _load_watchlist_toml(path: Path) -> dict[str, Any]:
    # Python 3.11+: tomllib in stdlib
    import tomllib

    if not path.exists():
        raise FileNotFoundError(f"Missing watchlist file: {path}")
    return tomllib.loads(path.read_bytes().decode("utf-8"))


def _write_json_log(obj: dict[str, Any], *, name: str) -> Path:
    paths = get_paths()
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    out = paths.logs_dir / name
    out.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _export_prices(*, fmt: str) -> Path | None:
    paths = get_paths()
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    out = paths.data_dir / ("prices_daily.parquet" if fmt == "parquet" else "prices_daily.csv")

    with connect(read_only=True) as con:
        df = con.execute(
            """
            SELECT symbol, date, open, high, low, close, adj_close, volume, provider, ingested_at
            FROM prices_daily
            ORDER BY date ASC, symbol ASC
            """
        ).fetchdf()

    if df is None or df.empty:
        return None

    if fmt == "parquet":
        df.to_parquet(out, index=False)
    elif fmt == "csv":
        df.to_csv(out, index=False)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")
    return out


def cmd_ingest(args: argparse.Namespace) -> int:
    init_schema()
    connector = get_connector(args.provider)
    end = parse_iso_date(args.end) if args.end else date.today()

    symbols = [s.strip().upper() for s in (args.symbols or "").split(",") if s.strip()]
    if args.watchlist and Path(str(args.watchlist)).exists():
        cfg = _load_watchlist_toml(Path(args.watchlist))
        ingest_cfg = cfg.get("ingest", {})
        if not args.provider:
            connector = get_connector(str(ingest_cfg.get("provider", "yfinance")))
        if not symbols:
            symbols = [str(x).upper() for x in ingest_cfg.get("symbols", [])]
        if args.start is None:
            args.start = str(ingest_cfg.get("default_start", "2015-01-01"))
        export_cfg = cfg.get("export", {})
        export_enabled = bool(export_cfg.get("enabled", False))
        export_fmt = str(export_cfg.get("format", "parquet"))
    else:
        export_enabled = bool(args.export)
        export_fmt = str(args.export_format)

    if not symbols:
        raise ValueError("No symbols provided. Use --symbols or --watchlist.")

    default_start = parse_iso_date(args.start) if args.start else date(2015, 1, 1)

    results: list[dict[str, Any]] = []
    total_upserted = 0
    total_issues = 0

    for sym in symbols:
        start = default_start if args.full_refresh else next_ingest_start(sym, default_start)
        if start > end:
            results.append(
                {
                    "symbol": sym,
                    "skipped": True,
                    "reason": f"start({start}) > end({end})",
                }
            )
            continue
        res: IngestResult = ingest_symbol_daily(connector=connector, symbol=sym, start=start, end=end)
        results.append(asdict(res))
        total_upserted += res.rows_upserted
        total_issues += res.quality_issues

    summary = RunSummary(
        provider=getattr(connector, "provider", str(args.provider)),
        start=str(default_start),
        end=str(end),
        symbols=symbols,
        results=results,
        total_upserted=total_upserted,
        total_quality_issues=total_issues,
    )
    out = _write_json_log(asdict(summary), name="last_ingest.json")
    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    print(f"Wrote log: {out}")

    if export_enabled:
        try:
            p = _export_prices(fmt=export_fmt)
            print(f"Exported: {p}" if p else "Export skipped (no rows).")
        except Exception as e:  # noqa: BLE001
            record_data_quality_issue(
                symbol=None,
                asof_date=None,
                level="error",
                code="EXPORT_FAILED",
                message=str(e),
                context={"format": export_fmt},
            )
            print(f"Export failed: {e}", file=sys.stderr)

    return 0


def cmd_ingest_csv(args: argparse.Namespace) -> int:
    init_schema()
    path = Path(args.path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    res = ingest_prices_daily_df(df, provider="csv_file", symbol=(args.symbol.upper() if args.symbol else None))
    print(json.dumps(asdict(res), ensure_ascii=False, indent=2))
    return 0


def cmd_dq(args: argparse.Namespace) -> int:
    init_schema()
    limit = int(args.limit)
    with connect(read_only=True) as con:
        df = con.execute(
            """
            SELECT created_at, symbol, date, level, code, message, context_json
            FROM data_quality
            ORDER BY created_at DESC
            LIMIT ?
            """,
            [limit],
        ).fetchdf()
    if df is None or df.empty:
        print("No data quality rows.")
        return 0
    print(df.to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tdi", description="TradingDesk DI ops tool")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest daily prices (incremental by default)")
    p_ing.add_argument("--provider", default="yfinance", help="yfinance|stooq|local_csv")
    p_ing.add_argument("--symbols", default="", help='Comma separated, e.g. "AAPL,MSFT"')
    p_ing.add_argument("--start", default=None, help="Default start (for symbols without history), YYYY-MM-DD")
    p_ing.add_argument("--end", default=str(date.today()), help="YYYY-MM-DD")
    p_ing.add_argument("--full-refresh", action="store_true", help="Ignore last date and re-fetch from --start")
    p_ing.add_argument("--watchlist", default="watchlist.toml", help="Path to watchlist.toml (optional)")
    p_ing.add_argument("--no-watchlist", action="store_true", help="Do not read watchlist.toml")
    p_ing.add_argument("--export", action="store_true", help="Export prices_daily after ingest")
    p_ing.add_argument("--export-format", default="parquet", help="parquet|csv")
    p_ing.set_defaults(func=cmd_ingest)

    p_csv = sub.add_parser("ingest-csv", help="Ingest a CSV file into prices_daily")
    p_csv.add_argument("--path", required=True, help="Path to CSV file")
    p_csv.add_argument("--symbol", default=None, help="Symbol (if CSV has no symbol column)")
    p_csv.set_defaults(func=cmd_ingest_csv)

    p_dq = sub.add_parser("dq", help="Show recent data quality logs")
    p_dq.add_argument("--limit", default="50")
    p_dq.set_defaults(func=cmd_dq)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "no_watchlist", False):
        args.watchlist = None
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

