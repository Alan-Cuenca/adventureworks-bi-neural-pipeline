"""Check the extracts before anything is built on them.

python -m src.data.validate            data/extracts
python -m src.data.validate --sample   data/sample/extracts

Exits with status 1 if any check fails, so CI stops on bad data.
"""
import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import FULL_EXTRACTS_DIR, SAMPLE_EXTRACTS_DIR
from src.data.extract import MANIFEST, read_extract
from src.data.schema import DATASETS

FIRST_ORDER, LAST_ORDER = pd.Timestamp("2010-12-29"), pd.Timestamp("2014-01-28")


@dataclass(frozen=True)
class Problem:
    dataset: str
    check: str
    detail: str

    def __str__(self) -> str:
        return f"{self.dataset}: {self.check}: {self.detail}"


def _sample(values, limit: int = 5) -> str:
    values = list(values)
    shown = ", ".join(str(value) for value in values[:limit])
    return shown + (f" and {len(values) - limit} more" if len(values) > limit else "")


def check_files(directory: Path) -> list[Problem]:
    path = directory / MANIFEST
    if not path.exists():
        return [Problem("manifest", "present", f"{path} is missing")]
    manifest, problems = json.loads(path.read_text(encoding="utf-8")), []
    for name, dataset in DATASETS.items():
        entry, file = manifest.get(name), directory / dataset.file_name
        if entry is None or not file.exists():
            problems.append(Problem(name, "present", "missing from the manifest or the folder"))
        elif hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
            problems.append(Problem(name, "checksum", "the file differs from the one the manifest records"))
    return problems


def check_table(name: str, frame: pd.DataFrame, rows: int | None) -> list[Problem]:
    dataset, problems = DATASETS[name], []
    if tuple(frame.columns) != dataset.columns:
        return [Problem(name, "columns", f"expected {list(dataset.columns)}, found {list(frame.columns)}")]
    if rows is not None and len(frame) != rows:
        problems.append(Problem(name, "rows", f"manifest says {rows}, file has {len(frame)}"))
    duplicated = frame.duplicated(list(dataset.key), keep=False)
    if duplicated.any():
        problems.append(Problem(name, "unique key", f"{duplicated.sum()} rows share a {'+'.join(dataset.key)}"))
    missing_key = frame[list(dataset.key)].isna().any(axis=1)
    if missing_key.any():
        problems.append(Problem(name, "key present", f"{missing_key.sum()} rows without a key"))
    return problems


def _orphans(child: pd.DataFrame, column: str, parent: pd.DataFrame, name: str, parent_name: str) -> list[Problem]:
    missing = set(child[column].dropna()) - set(parent[column])
    if not missing:
        return []
    return [Problem(name, f"{column} exists in {parent_name}", f"unknown keys {_sample(sorted(missing))}")]


def check_relations(tables: dict[str, pd.DataFrame]) -> list[Problem]:
    products = tables["products"]
    problems = []
    for name in ("internet_sales", "reseller_sales", "inventory_daily"):
        problems += _orphans(tables[name], "ProductKey", products, name, "products")
    problems += _orphans(tables["internet_sales"], "CustomerKey", tables["customers"], "internet_sales", "customers")
    problems += _orphans(tables["reseller_sales"], "ResellerKey", tables["resellers"], "reseller_sales", "resellers")
    return problems


def check_values(tables: dict[str, pd.DataFrame]) -> list[Problem]:
    problems = []
    for name in ("internet_sales", "reseller_sales"):
        sales = tables[name]
        if (sales["OrderQuantity"] <= 0).any():
            problems.append(Problem(name, "quantity > 0", f"{(sales['OrderQuantity'] <= 0).sum()} lines"))
        outside = ~sales["OrderDate"].between(FIRST_ORDER, LAST_ORDER)
        if outside.any():
            problems.append(Problem(name, "order date in range", f"{outside.sum()} lines outside {FIRST_ORDER:%Y-%m-%d}"
                                                                 f" to {LAST_ORDER:%Y-%m-%d}"))
        expected = sales["OrderQuantity"] * sales["UnitPrice"] * (1 - sales["UnitPriceDiscountPct"])
        wrong = (sales["SalesAmount"] - expected).abs() > 0.01
        if wrong.any():
            problems.append(Problem(name, "amount = quantity x price x (1 - discount)", f"{wrong.sum()} lines"))

    weight = tables["products"]["WeightKg"]
    if not weight.dropna().between(0, 25).all():
        problems.append(Problem("products", "weight 0-25 kg", f"values {_sample(weight[~weight.between(0, 25)].dropna())}"))

    inventory = tables["inventory_daily"]
    if (inventory[["UnitsIn", "UnitsOut"]] < 0).any().any():
        problems.append(Problem("inventory_daily", "units in and out >= 0", "negative movements found"))
    return problems


def check_inventory(tables: dict[str, pd.DataFrame]) -> list[Problem]:
    inventory = tables["inventory_daily"].sort_values(["ProductKey", "MovementDate"])
    by_product = inventory.groupby("ProductKey")
    problems = []

    gaps = by_product["MovementDate"].diff().dropna() != pd.Timedelta(days=1)
    if gaps.any():
        problems.append(Problem("inventory_daily", "one row per day", f"{gaps.sum()} gaps or repeated days"))

    previous = by_product["UnitsBalance"].shift()
    balance = (previous + inventory["UnitsIn"] - inventory["UnitsOut"] != inventory["UnitsBalance"]) & previous.notna()
    if balance.any():
        problems.append(Problem("inventory_daily", "balance = previous + in - out", f"{balance.sum()} days"))

    sales = pd.concat([tables["internet_sales"], tables["reseller_sales"]])
    sold = sales.groupby(["ProductKey", sales["OrderDate"].dt.to_period("M")])["OrderQuantity"].sum()
    out = inventory.groupby(["ProductKey", inventory["MovementDate"].dt.to_period("M")])["UnitsOut"].sum()
    both = pd.concat([sold.rename("sold"), out.rename("out")], axis=1).fillna(0)
    both = both[both.index.get_level_values(0).isin(inventory["ProductKey"].unique())]
    mismatch = both["sold"] != both["out"]
    if mismatch.any():
        problems.append(Problem("inventory_daily", "units out = units sold, per product and month",
                                f"{mismatch.sum()} product-months differ"))
    return problems


def validate(directory: Path) -> list[Problem]:
    problems = check_files(directory)
    if any(problem.check == "present" for problem in problems):
        return problems
    manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    tables = {name: read_extract(dataset, directory) for name, dataset in DATASETS.items()}
    for name, frame in tables.items():
        problems += check_table(name, frame, manifest[name]["rows"])
    if any(problem.check == "columns" for problem in problems):
        return problems
    return problems + check_relations(tables) + check_values(tables) + check_inventory(tables)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true", help="check data/sample/extracts")
    args = parser.parse_args()
    directory = SAMPLE_EXTRACTS_DIR if args.sample else FULL_EXTRACTS_DIR
    problems = validate(directory)
    for problem in problems:
        print(f"FAIL {problem}")
    if problems:
        sys.exit(1)
    print(f"All checks passed for {directory}")


if __name__ == "__main__":
    main()
