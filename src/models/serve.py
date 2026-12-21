"""Score with the published networks. The app and the command line both use this module.

python -m src.models.serve repurchase -o customers.csv    customers, likeliest to order again first
python -m src.models.serve stockout -o products.csv       products in stock, likeliest to run out first
python -m src.models.serve cart "Touring Tire"            what goes with a cart

Rankings are made as of the last sale in the extracts, 2014-01-28: the outcomes they talk about
come after the data ends, so nobody can check them. The backtests in outputs/ are the evidence.
"""
import argparse
import json
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import FULL_EXTRACTS_DIR, PUBLISHED_MODELS_DIR
from src.data.extract import read_extract
from src.data.schema import DATASETS
from src.features.repurchase import build_snapshot, order_lines
from src.features.stockout import WINDOW, build_examples, daily_panel
from src.models.cart_models import item_ids
from src.models.repurchase_models import as_inputs

LAST_SALE = pd.Timestamp("2014-01-28")


@dataclass(frozen=True)
class Served:
    model: object
    encoder: object
    metadata: dict


@lru_cache(maxsize=None)
def load(task: str) -> Served:
    import keras

    folder = PUBLISHED_MODELS_DIR / task
    return Served(keras.models.load_model(folder / "model.keras"), joblib.load(folder / "encoder.joblib"),
                  json.loads((folder / "metadata.json").read_text(encoding="utf-8")))


def read_tables(names, directory=FULL_EXTRACTS_DIR) -> dict:
    return {name: read_extract(DATASETS[name], directory) for name in names}


def rank_customers(tables: dict) -> pd.DataFrame:
    """Every online customer with the chance of ordering again in the 90 days after the last sale."""
    served = load("repurchase")
    lines = order_lines(tables["internet_sales"], tables["products"])
    snapshot = build_snapshot(lines, tables["customers"], LAST_SALE + pd.Timedelta(days=1)).drop(columns="label")
    inputs = served.encoder.transform(as_inputs(snapshot))
    snapshot["probability"] = served.model.predict(inputs, batch_size=4096, verbose=0).ravel()
    columns = ["CustomerKey", "probability", "recency_days", "orders", "spend", "last_order_value", "country"]
    return snapshot[columns].sort_values("probability", ascending=False, ignore_index=True)


def rank_products(tables: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Products in stock with the chance of running out in 7 days, and the daily stock behind it.

    Only products sold in the last 28 days are ranked: the network never saw any other.
    """
    served = load("stockout")
    panel = daily_panel(tables["inventory_daily"], tables["internet_sales"], tables["reseller_sales"])
    table, sequences = build_examples(panel, tables["products"], LAST_SALE, LAST_SALE)
    inputs = served.encoder.transform(table)
    if served.metadata["model"] == "lstm":
        inputs = [sequences, inputs]
    table["probability"] = served.model.predict(inputs, batch_size=4096, verbose=0).ravel()
    table = table.merge(tables["products"][["ProductKey", "ProductName"]], on="ProductKey", validate="many_to_one")
    recent = panel[panel["MovementDate"].between(LAST_SALE - pd.Timedelta(days=WINDOW - 1), LAST_SALE)]
    columns = ["ProductKey", "ProductName", "category", "probability", "balance", "out_mean_28", "cover_days",
               "stockout_days_28"]
    return (table[columns].sort_values("probability", ascending=False, ignore_index=True),
            recent[["ProductKey", "MovementDate", "units_in", "units_out", "balance"]].reset_index(drop=True))


def suggest(cart, count: int = 3) -> pd.DataFrame:
    """The add-ons that best complete a cart, given as product model names."""
    served = load("cart")
    items, add_ons = served.metadata["items"], served.metadata["add_ons"]
    unknown = [name for name in cart if name not in items]
    if unknown:
        raise ValueError(f"Unknown products: {', '.join(unknown)}")
    if not cart:
        raise ValueError("The cart is empty")
    contents = np.isin(items, list(cart)).astype(np.float32)[None, :]
    probability = served.model.predict(item_ids(contents, len(items)), verbose=0).ravel()
    probability[np.isin(add_ons, list(cart))] = 0
    # What is left after removing the cart is shared out again, so the shares add up to one.
    ranking = pd.DataFrame({"product": add_ons, "probability": probability / probability.sum()})
    ranking = ranking[~ranking["product"].isin(cart)]
    return ranking.sort_values("probability", ascending=False, ignore_index=True).head(count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tasks = parser.add_subparsers(dest="task", required=True)
    for name in ("repurchase", "stockout"):
        tasks.add_parser(name).add_argument("-o", "--output", help="CSV file to write (default: show the first 10)")
    tasks.add_parser("cart").add_argument("products", nargs="+", help="product models, such as 'Touring Tire'")
    args = parser.parse_args()

    if args.task == "cart":
        try:
            print(suggest(args.products).to_string(index=False))
        except ValueError as error:
            raise SystemExit(str(error)) from None
        return
    if args.task == "repurchase":
        ranking = rank_customers(read_tables(("internet_sales", "products", "customers")))
    else:
        ranking, _ = rank_products(read_tables(("inventory_daily", "internet_sales", "reseller_sales", "products")))
    if args.output:
        ranking.to_csv(args.output, index=False, encoding="utf-8")
        print(f"{len(ranking):,} rows written to {args.output}")
    else:
        print(ranking.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
