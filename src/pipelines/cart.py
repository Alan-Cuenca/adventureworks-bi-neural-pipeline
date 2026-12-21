"""Cart: which accessory or garment is missing from an online order?

python -m src.pipelines.cart           full extracts, writes outputs/cart and outputs/models/cart
DATA_SOURCE=sample python -m src.pipelines.cart   quick run on the sample, writes under outputs/sample

A backtest on three test quarters. For a quarter starting on T, the models learn from orders
placed before T. The last 28 of those days are the validation period: the first fit uses the
orders before it and sets the number of epochs or trees, then the model is refitted on every
order before T and scored on the quarter.
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")  # small layers: more threads only get in each other's way

from src.config import DATA_SOURCE, EXTRACTS_DIR, OUTPUT_DIR
from src.data.extract import read_extract
from src.data.schema import DATASETS
from src.evaluation.backtest import summarise
from src.evaluation.ranking import paired_hit_difference, ranking_report, ranks
from src.features.cart import CATEGORICAL, NUMERIC, Examples, build_examples, model_lines
from src.models.cart_models import (MODELS, NETWORKS, fit_and_score, fit_network, make_encoder, profile_inputs,
                                    refit_network)

IS_SAMPLE = DATA_SOURCE == "sample"
FIRST_DAY = pd.Timestamp("2012-12-28")  # accessories and clothing go on sale online
LAST_DAY = pd.Timestamp("2013-12-31")   # January 2014 has no bike sales: the extract stops mid-month
TEST_STARTS = pd.to_datetime(["2013-04-01", "2013-07-01", "2013-10-01"])
VALID_DAYS = 28
ONE_DAY = pd.Timedelta(days=1)
SEEDS = (0,) if IS_SAMPLE else (0, 1, 2)
MAX_EPOCHS = 20 if IS_SAMPLE else 500
MAX_TREES = 20 if IS_SAMPLE else 300
METRICS = ("valid_mrr", "valid_hit_3", "hit_1", "hit_3", "mrr")
TASK_DIR = OUTPUT_DIR / "cart"
MODEL_DIR = OUTPUT_DIR / "models" / "cart"


def periods(test_start):
    """Day ranges (inclusive) for the first fit, validation and all training before `test_start`."""
    train_end = test_start - ONE_DAY
    valid_start = test_start - pd.Timedelta(days=VALID_DAYS)
    return (FIRST_DAY, valid_start - ONE_DAY), (valid_start, train_end), (FIRST_DAY, train_end)


def quarter_days(position: int):
    end = TEST_STARTS[position + 1] - ONE_DAY if position + 1 < len(TEST_STARTS) else LAST_DAY
    return TEST_STARTS[position], end


def score_quarter(examples: Examples, position: int):
    """Every model and seed on one test quarter. Quarters share nothing, so they can run side by side."""
    test_start = TEST_STARTS[position]
    fit, valid, full = (examples.between(*days) for days in periods(test_start))
    test = examples.between(*quarter_days(position))
    label = test_start.date().isoformat()
    rows, fits, positions = [], [], {}
    for seed in SEEDS:
        for name in MODELS:
            if name not in NETWORKS and seed != SEEDS[0]:
                continue  # only the networks depend on the seed
            started = time.perf_counter()
            scores, details = fit_and_score(name, fit, valid, full, test, seed, MAX_EPOCHS, MAX_TREES)
            rank = ranks(scores, test.target, test.allowed)
            report = ranking_report(rank)
            rows.append({"test_cutoff": label, "model": name, "seed": seed, "fit_rows": len(fit.target),
                         "valid_rows": len(valid.target), "train_rows": len(full.target),
                         "valid_mrr": details["valid_mrr"], "valid_hit_3": details["valid_hit_3"],
                         "seconds": round(time.perf_counter() - started, 1), **report})
            fits.append({"test_cutoff": label, "model": name, "seed": seed, **details})
            positions[(position, name, seed)] = rank
            print(f"{label} {name:12} seed {seed}  validation MRR {details['valid_mrr']:.3f}  test MRR"
                  f" {report['mrr']:.3f}  hit@1 {report['hit_1']:.3f}  hit@3 {report['hit_3']:.3f}", flush=True)
    return rows, fits, positions


def backtest(examples: Examples, jobs: int = 1):
    parts = joblib.Parallel(n_jobs=jobs)(
        joblib.delayed(score_quarter)(examples, position) for position in range(len(TEST_STARTS)))
    rows = [row for part in parts for row in part[0]]
    fits = [fit for part in parts for fit in part[1]]
    return pd.DataFrame(rows), fits, {key: rank for part in parts for key, rank in part[2].items()}


def chosen_network(results: pd.DataFrame) -> str:
    """The network with the better mean validation MRR: the test quarters play no part."""
    return results[results["model"].isin(NETWORKS)].groupby("model")["valid_mrr"].mean().idxmax()


def train_final(examples: Examples, name: str) -> dict:
    """The served network, trained the same way on every order up to the end of the data."""
    fit, valid, full = (examples.between(*days) for days in periods(LAST_DAY + ONE_DAY))
    _, details = fit_network(name, fit, valid, make_encoder().fit(profile_inputs(fit.table)), SEEDS[0], MAX_EPOCHS)
    encoder = make_encoder().fit(profile_inputs(full.table))
    model = refit_network(name, full, encoder, details["best_epoch"], SEEDS[0])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "model.keras")
    joblib.dump(encoder, MODEL_DIR / "encoder.joblib")
    metadata = {
        "task": "cart", "model": name, "items": list(examples.items), "add_ons": list(examples.add_ons),
        "item_ids": "0 is padding, 1 is nothing, item k of `items` is k + 2", "profile": [*NUMERIC, *CATEGORICAL],
        "training_days": [FIRST_DAY.date().isoformat(), LAST_DAY.date().isoformat()], "rows": len(full.target),
        **details,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=1, help="test quarters to run at the same time (1 to 3)")
    args = parser.parse_args()

    tables = {name: read_extract(DATASETS[name], EXTRACTS_DIR) for name in ("internet_sales", "products", "customers")}
    lines = model_lines(tables["internet_sales"], tables["products"])
    examples = build_examples(lines, tables["customers"], FIRST_DAY, LAST_DAY)
    print(f"{len(examples.target):,} hidden add-ons from {examples.table['SalesOrderNumber'].nunique():,} orders, "
          f"{len(examples.add_ons)} add-ons to choose from")

    results, fits, positions = backtest(examples, args.jobs)
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    results.round(5).to_csv(TASK_DIR / "backtest.csv", index=False, lineterminator="\n")
    last = len(TEST_STARTS) - 1
    test = examples.between(*quarter_days(last))
    rank = {name: positions[(last, name, SEEDS[0])] for name in MODELS}
    np.savez_compressed(TASK_DIR / "last_quarter_ranks.npz", customer=test.table["CustomerKey"].to_numpy(),
                        cart_size=test.cart.sum(axis=1).astype(int), returning=test.history.any(axis=1), **rank)
    network = chosen_network(results)
    report = {
        "task": "Name the accessory or garment that was hidden from an online order",
        "data_source": DATA_SOURCE,
        "examples": len(examples.target), "orders": int(examples.table["SalesOrderNumber"].nunique()),
        "items": len(examples.items), "add_ons": len(examples.add_ons),
        "test_cutoffs": [start.date().isoformat() for start in TEST_STARTS],
        "seeds": list(SEEDS),
        "summary": summarise(results, MODELS, METRICS, seed_metric="mrr"),
        "chosen_network": network,
        "chosen_network_hit3_vs_others_last_quarter": {
            name: paired_hit_difference(rank[network], rank[name], test.table["CustomerKey"],
                                        resamples=200 if IS_SAMPLE else 1000)
            for name in MODELS if name != network},
        "fits": fits,
        "final_model": train_final(examples, network),
    }
    (TASK_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, values in report["summary"].items():
        print(f"{name:12} hit@1 {values['hit_1']['mean']:.3f}  hit@3 {values['hit_3']['mean']:.3f}"
              f"  MRR {values['mrr']['mean']:.3f}")


if __name__ == "__main__":
    main()
