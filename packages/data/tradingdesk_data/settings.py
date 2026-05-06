from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppPaths:
    repo_root: Path
    data_dir: Path
    logs_dir: Path
    duckdb_path: Path


def get_paths() -> AppPaths:
    load_dotenv(override=False)
    repo_root = Path(__file__).resolve().parents[3]
    data_dir = repo_root / "data"
    logs_dir = repo_root / "logs"
    duckdb_path = data_dir / "tradingdesk.duckdb"
    return AppPaths(
        repo_root=repo_root,
        data_dir=data_dir,
        logs_dir=logs_dir,
        duckdb_path=duckdb_path,
    )

