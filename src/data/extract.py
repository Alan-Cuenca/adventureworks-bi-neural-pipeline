"""Extract the warehouse tables the project uses, one file per query in sql/.

python -m src.data.extract                  every dataset
python -m src.data.extract --only products  one dataset

Needs a SQL Server with AdventureWorksDW2022 and the connection in .env (see .env.example).
The files are written so that the same data always gives the same bytes, which lets
data/extracts/manifest.json record a checksum per file.
"""
import argparse
import decimal
import gzip
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from src.config import FULL_EXTRACTS_DIR, SQL_DIR
from src.data.connection import connect
from src.data.schema import DATASETS, Dataset

MANIFEST = "manifest.json"


def _plain(value):
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, bool):
        return int(value)
    return value


def write_extract(frame: pd.DataFrame, path: Path) -> str:
    """Write a gzipped CSV with fixed bytes for fixed data and return its SHA-256."""
    text = frame.to_csv(index=False, lineterminator="\n", date_format="%Y-%m-%d")
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=9) as stream:
        stream.write(text.encode("utf-8"))
    payload = buffer.getvalue()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def read_extract(dataset: Dataset, directory: Path) -> pd.DataFrame:
    # Only an empty cell is missing: "NA" is a real AdventureWorks value (color "not applicable").
    return pd.read_csv(
        directory / dataset.file_name,
        parse_dates=list(dataset.dates),
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )


def run_query(connection, dataset: Dataset) -> pd.DataFrame:
    query = (SQL_DIR / dataset.sql_name).read_text(encoding="utf-8")
    cursor = connection.cursor().execute(query)
    columns = [column[0] for column in cursor.description]
    if tuple(columns) != dataset.columns:
        raise SystemExit(f"{dataset.sql_name} returns {columns}, but schema.py expects {list(dataset.columns)}")
    rows = [[_plain(value) for value in row] for row in cursor.fetchall()]
    return pd.DataFrame(rows, columns=columns)


def update_manifest(directory: Path, entries: dict) -> None:
    path = directory / MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest.update(entries)
    ordered = {name: manifest[name] for name in sorted(manifest)}
    path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(DATASETS), action="append", help="default: every dataset")
    parser.add_argument("--output", type=Path, default=FULL_EXTRACTS_DIR)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    connection = connect()
    entries = {}
    try:
        for name in args.only or DATASETS:
            dataset = DATASETS[name]
            frame = run_query(connection, dataset)
            sha256 = write_extract(frame, args.output / dataset.file_name)
            entries[name] = {"file": dataset.file_name, "rows": len(frame), "sha256": sha256}
            print(f"{name:16} {len(frame):>8,} rows", flush=True)
    finally:
        connection.close()
    update_manifest(args.output, entries)


if __name__ == "__main__":
    main()
