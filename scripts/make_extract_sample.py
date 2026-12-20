"""Build data/sample/extracts from data/extracts: python -m scripts.make_extract_sample

Two slices, so that every task has something to run on:
- by product: 5 sold products per category, at least 2 of which ran out of stock, with
  every sale and every inventory day of those products;
- by customer: the whole online history of 600 random customers, so repurchase has
  both outcomes. Their other products join the product table without inventory.
Customers and resellers are the ones in those sales. Inventory stays whole for the
products it covers, so every check in src.data.validate still holds.
"""
import numpy as np
import pandas as pd

from src.config import FULL_EXTRACTS_DIR, SAMPLE_EXTRACTS_DIR
from src.data.extract import read_extract, update_manifest, write_extract
from src.data.schema import DATASETS

SEED = 42
PER_CATEGORY = 5
STOCKOUTS_PER_CATEGORY = 2
MAX_LINES_PER_PRODUCT = 400  # keeps the sample small by skipping best-sellers
CUSTOMERS = 600


def choose_products(tables: dict) -> list[int]:
    sales = pd.concat([tables["internet_sales"], tables["reseller_sales"]])
    lines = sales.groupby("ProductKey").size()
    stocked_out = set(tables["inventory_daily"].query("UnitsBalance <= 0")["ProductKey"])
    candidates = tables["products"].set_index("ProductKey").loc[lines[lines <= MAX_LINES_PER_PRODUCT].index]
    rng = np.random.default_rng(SEED)
    chosen = []
    for _, group in candidates.groupby("Category"):
        keys = group.index.to_numpy()
        out = [key for key in keys if key in stocked_out]
        first = list(rng.choice(out, size=min(STOCKOUTS_PER_CATEGORY, len(out)), replace=False))
        rest = [key for key in keys if key not in first]
        chosen += first + list(rng.choice(rest, size=PER_CATEGORY - len(first), replace=False))
    return sorted(int(key) for key in chosen)


def main() -> None:
    tables = {name: read_extract(dataset, FULL_EXTRACTS_DIR) for name, dataset in DATASETS.items()}
    products = choose_products(tables)
    online = tables["internet_sales"]
    customers = np.random.default_rng(SEED).choice(online["CustomerKey"].unique(), size=CUSTOMERS, replace=False)
    online = online[online["ProductKey"].isin(products) | online["CustomerKey"].isin(customers)]
    sample = {
        "products": tables["products"][tables["products"]["ProductKey"].isin(set(products) | set(online["ProductKey"]))],
        "internet_sales": online,
        "reseller_sales": tables["reseller_sales"][tables["reseller_sales"]["ProductKey"].isin(products)],
        "inventory_daily": tables["inventory_daily"][tables["inventory_daily"]["ProductKey"].isin(products)],
        "sales_quota": tables["sales_quota"],
    }
    sample["customers"] = tables["customers"][tables["customers"]["CustomerKey"].isin(sample["internet_sales"]["CustomerKey"])]
    sample["resellers"] = tables["resellers"][tables["resellers"]["ResellerKey"].isin(sample["reseller_sales"]["ResellerKey"])]

    SAMPLE_EXTRACTS_DIR.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, frame in sample.items():
        dataset = DATASETS[name]
        sha256 = write_extract(frame, SAMPLE_EXTRACTS_DIR / dataset.file_name)
        entries[name] = {"file": dataset.file_name, "rows": len(frame), "sha256": sha256}
        print(f"{name:16} {len(frame):>7,} rows")
    update_manifest(SAMPLE_EXTRACTS_DIR, entries)


if __name__ == "__main__":
    main()
