# TradingDesk DI (MVP)

株（日次）データをローカルで取り込み、ダッシュボード＋シナリオ/予測＋アラート（推奨ポジション/リスク指標）までを一体で扱うDI基盤です。

## セットアップ（Windows / PowerShell）

Python 3.10+ を用意してください。

### 依存関係インストール（uv 推奨）

```powershell
cd "c:\Users\NEC-PCuser\OneDrive\デスクトップ\DI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r .\requirements.txt
```

## 起動（推奨: Django版）

```powershell
cd "c:\Users\NEC-PCuser\OneDrive\デスクトップ\DI\apps\web"
python .\manage.py runserver
```

ブラウザで `http://127.0.0.1:8000/` を開いてください。

## 初回データ取得（例）

### 公開API（stooq）

```powershell
python .\scripts\ingest_watchlist.py --symbols "AAPL,MSFT,GOOGL" --provider stooq --start 2015-01-01
```

補足: ネットワーク制限がある環境では `stooq` が HTML エラーを返すことがあり、その場合は `data_quality` に `FETCH_FAILED` が記録されます（ダッシュボードの `ModelMonitor` で確認）。

### 本格運用向け（推奨）: `scripts/tdi.py`

- `watchlist.toml` に provider / symbols / default_start を書いて、**差分更新（インクリメンタル）** で回す想定です。\n
- 実行結果は `logs/last_ingest.json` に出ます。

```powershell
python .\scripts\tdi.py ingest
```

銘柄や provider を上書きする場合:

```powershell
python .\scripts\tdi.py ingest --provider yfinance --symbols "AAPL,MSFT" --start 2015-01-01
```

CSVファイルを取り込む（ファイルパス指定）:

```powershell
python .\scripts\tdi.py ingest-csv --path "C:\path\to\AAPL.csv" --symbol AAPL
```

データ品質ログを見る:

```powershell
python .\scripts\tdi.py dq --limit 50
```

### ローカルCSV（オフライン/社内持ち込みデータ向け）

- `data/import/` に `SYMBOL.csv` を配置してください（例: `data/import/AAPL.csv`）
- 必須列: `date`, `close`（他に `open,high,low,adj_close,volume` があれば利用）

```powershell
python .\scripts\ingest_watchlist.py --symbols "AAPL,MSFT" --provider local_csv --start 2015-01-01
```

## ダッシュボード起動

```powershell
streamlit run .\apps\dashboard\main.py
```

起動後、左サイドバーの **Ingest** からも同じ取り込みを実行できます。

## フォルダ構成

- `apps/dashboard/`: Streamlit UI
- `packages/data/`: コネクタ、ETL、DuckDB操作
- `packages/core/`: 予測/シナリオ/リスク/推奨ロジック
- `scripts/`: バッチ実行（取り込み等）
- `data/`: ローカルDB・キャッシュ（gitignore）

## タスクスケジューラ（概要）

MVPは Windows タスクスケジューラで `scripts/ingest_watchlist.py` を日次実行してください。
（推奨は `scripts/tdi.py ingest` に置き換え）

### 例: 平日 18:00 に日次更新

1. 「タスク スケジューラ」→「基本タスクの作成」\n
2. トリガー: 「毎週」→ 月〜金 → 18:00\n
3. 操作: 「プログラムの開始」\n
   - **プログラム/スクリプト**: `python`\n
   - **引数の追加**:\n
     - `.\scripts\ingest_watchlist.py --symbols "AAPL,MSFT" --provider stooq --start 2015-01-01`\n
   - **開始 (オプション)**:\n
     - `c:\Users\NEC-PCuser\OneDrive\デスクトップ\DI`\n

※ 仮想環境を使う場合は、`python` を `.venv\\Scripts\\python.exe` に置き換えてください。

