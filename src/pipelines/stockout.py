"""Stockout: will a product in stock today run out within the next 7 days?

python -m src.pipelines.stockout           full extracts, writes outputs/stockout and outputs/models/stockout
DATA_SOURCE=sample python -m src.pipelines.stockout   quick run on the sample, writes under outputs/sample

A backtest on three test quarters. For a test period starting on T, training uses days whose
7-day outcome ended before T. Validation is the last 91 of those days; the first fit uses only
days whose outcome ended before validation starts. That fit sets the number of epochs or
trees, and the model is refitted on every training day before scoring the test quarter.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd

from src.config import DATA_SOURCE, EXTRACTS_DIR, OUTPUT_DIR
from src.data.extract import read_extract
from src.data.schema import DATASETS
from src.evaluation.backtest import summarise
from src.evaluation.metrics import classification_report, paired_auc_difference
from src.features.stockout import FEATURES, HORIZON, STEP_FEATURES, WINDOW, build_examples, daily_panel
from src.models.stockout_models import MODELS, NETWORKS, fit_and_score, fit_network, make_encoder, refit_network

IS_SAMPLE = DATA_SOURCE == "sample"
FIRST_DAY = pd.Timestamp("2011-03-01")
LAST_DAY = pd.Timestamp("2014-01-21")  # sales stop on 2014-01-28: later windows would be empty by construction
TEST_STARTS = pd.to_datetime(["2013-04-01", "2013-07-01", "2013-10-01"])
VALID_DAYS = 91
SEEDS = (0,) if IS_SAMPLE else (0, 1, 2)
MAX_EPOCHS = 10 if IS_SAMPLE else 100
TASK_DIR = OUTPUT_DIR / "stockout"
MODEL_DIR = OUTPUT_DIR / "models" / "stockout"


def periods(test_start):
    """Day ranges (inclusive) for the first fit, validation and the whole training set before `test_start`."""
    train_end = test_start - pd.Timedelta(days=HORIZON + 1)
    valid_start = train_end - pd.Timedelta(days=VALID_DAYS - 1)
    fit_end = valid_start - pd.Timedelta(days=HORIZON + 1)
    return (FIRST_DAY, fit_end), (valid_start, train_end), (FIRST_DAY, train_end)


def quarter_days(position: int):
    start = TEST_STARTS[position]
    end = TEST_STARTS[position + 1] - pd.Timedelta(days=1) if position + 1 < len(TEST_STARTS) else LAST_DAY
    return start, end


def select(table, sequences, days):
    rows = table["day"].between(*days).to_numpy()
    return table[rows].reset_index(drop=True), sequences[rows]


def backtest(table, sequences):
    rows, fits, predictions = [], [], {}
    for position, test_start in enumerate(TEST_STARTS):
        fit_days, valid_days, full_days = periods(test_start)
        parts = [select(table, sequences, days) for days in (fit_days, valid_days, full_days, quarter_days(position))]
        test_table = parts[3][0]
        label = test_start.date().isoformat()
        for seed in SEEDS:
            for name in MODELS:
                if name == "cover" and seed != SEEDS[0]:
                    continue
                started = time.perf_counter()
                probability, details = fit_and_score(name, *parts, seed=seed, max_epochs=MAX_EPOCHS)
                report = classification_report(test_table["label"], probability)
                rows.append({"test_cutoff": label, "model": name, "seed": seed, "fit_rows": len(parts[0][0]),
                             "valid_rows": len(parts[1][0]), "train_rows": len(parts[2][0]),
                             "valid_roc_auc": details["valid_auc"], "seconds": round(time.perf_counter() - started, 1),
                             **report})
                fits.append({"test_cutoff": label, "model": name, "seed": seed, **details})
                predictions[(test_start, name, seed)] = probability
                print(f"{label} {name:8} seed {seed}  validation ROC AUC {details['valid_auc']:.3f}"
                      f"  test ROC AUC {report['roc_auc']:.3f}  PR AUC {report['pr_auc']:.3f}", flush=True)
    return pd.DataFrame(rows), fits, predictions


def chosen_network(results: pd.DataFrame) -> str:
    """The network with the better mean validation ROC AUC: the test quarters play no part."""
    return results[results["model"].isin(NETWORKS)].groupby("model")["valid_roc_auc"].mean().idxmax()


def train_final(table, sequences, name: str) -> dict:
    """The served network, trained the same way on every day up to the end of the data."""
    fit_days, valid_days, full_days = periods(LAST_DAY + pd.Timedelta(days=HORIZON + 1))
    (fit_table, fit_seq), (valid_table, valid_seq), (full_table, full_seq) = (
        select(table, sequences, days) for days in (fit_days, valid_days, full_days))
    first_encoder = make_encoder().fit(fit_table)
    _, details = fit_network(name, (first_encoder.transform(fit_table), fit_seq, fit_table["label"].to_numpy()),
                             (first_encoder.transform(valid_table), valid_seq, valid_table["label"].to_numpy()),
                             SEEDS[0], max_epochs=MAX_EPOCHS)
    encoder = make_encoder().fit(full_table)
    model = refit_network(name, (encoder.transform(full_table), full_seq, full_table["label"].to_numpy()),
                          details["best_epoch"], SEEDS[0])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "model.keras")
    joblib.dump(encoder, MODEL_DIR / "encoder.joblib")
    metadata = {
        "task": "stockout", "model": name, "window_days": WINDOW, "horizon_days": HORIZON,
        "step_features": list(STEP_FEATURES), "features": list(FEATURES),
        "training_days": [day.date().isoformat() for day in full_days],
        "validation_days": [day.date().isoformat() for day in valid_days], "rows": len(full_table), **details,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    return metadata


def main() -> None:
    read = lambda name: read_extract(DATASETS[name], EXTRACTS_DIR)  # noqa: E731
    panel = daily_panel(read("inventory_daily"), read("internet_sales"), read("reseller_sales"))
    table, sequences = build_examples(panel, read("products"), FIRST_DAY, LAST_DAY)
    quarters = table.groupby(table["day"].dt.to_period("Q"))["label"].agg(["size", "mean"])
    print(f"{len(table):,} product-days from {table['ProductKey'].nunique()} products, "
          f"stockout within {HORIZON} days: {table['label'].mean():.1%}")

    results, fits, predictions = backtest(table, sequences)
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    results.round(5).to_csv(TASK_DIR / "backtest.csv", index=False, lineterminator="\n")
    last = select(table, sequences, quarter_days(len(TEST_STARTS) - 1))[0]
    scores = {name: predictions[(TEST_STARTS[-1], name, SEEDS[0])] for name in MODELS}
    np.savez_compressed(TASK_DIR / "last_cutoff_scores.npz", label=last["label"].to_numpy(),
                        product=last["ProductKey"].to_numpy(), **scores)
    network = chosen_network(results)
    report = {
        "task": f"A product in stock at the end of a day runs out within the next {HORIZON} days",
        "data_source": DATA_SOURCE,
        "examples": {str(quarter): {"rows": int(row["size"]), "stockout_rate": float(row["mean"])}
                     for quarter, row in quarters.iterrows()},
        "test_cutoffs": [start.date().isoformat() for start in TEST_STARTS],
        "seeds": list(SEEDS),
        "summary": summarise(results, MODELS),
        "chosen_network": network,
        "chosen_network_vs_others_last_cutoff": {
            name: paired_auc_difference(last["label"], scores[network], scores[name], groups=last["ProductKey"],
                                        resamples=200 if IS_SAMPLE else 1000)
            for name in MODELS if name != network},
        "fits": fits,
        "final_model": train_final(table, sequences, network),
    }
    (TASK_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, values in report["summary"].items():
        print(f"{name:8} test ROC AUC {values['roc_auc']['mean']:.3f}  PR AUC {values['pr_auc']['mean']:.3f}")


if __name__ == "__main__":
    main()
