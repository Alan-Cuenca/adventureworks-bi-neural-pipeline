"""Repurchase: will a customer place another online order in the next 90 days?

python -m src.pipelines.repurchase           full extracts, writes outputs/repurchase and outputs/models/repurchase
DATA_SOURCE=sample python -m src.pipelines.repurchase   quick run on the sample, writes under outputs/sample

Evaluation is a backtest. For each test cutoff T, the models learn from monthly snapshots
whose 90-day outcome was already known at T (cutoff + 90 days <= T) and are scored on the
customers as they stood at T. Nothing from on or after T reaches training.

Validation follows the same rule one step earlier: the last training cutoff V is the validation
set, and the first fit only uses cutoffs whose outcome was known at V. That fit sets the number
of epochs or trees; the model is then refitted on every training cutoff and scored on T.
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
from src.evaluation.metrics import classification_report, paired_auc_difference
from src.features.repurchase import FEATURES, HORIZON_DAYS, build_snapshots, numeric_matrix_sanity, order_lines
from src.models.repurchase_models import MODELS, as_inputs, fit_and_score, fit_network, make_encoder, refit_network

IS_SAMPLE = DATA_SOURCE == "sample"
# Repeat orders only become common once accessories and clothing launch online on 2012-12-28:
# before that the 90-day repurchase rate is about 0%, a different business. Snapshots start in 2013.
CUTOFFS = pd.date_range("2013-01-01", "2013-10-01", freq="MS")
TEST_CUTOFFS = pd.to_datetime(["2013-08-01", "2013-09-01", "2013-10-01"])
SEEDS = (0,) if IS_SAMPLE else (0, 1, 2)
MAX_EPOCHS = 20 if IS_SAMPLE else 200
TASK_DIR = OUTPUT_DIR / "repurchase"
MODEL_DIR = OUTPUT_DIR / "models" / "repurchase"


def training_cutoffs(test_cutoff) -> pd.DatetimeIndex:
    """Cutoffs whose whole label window ends before the test cutoff."""
    return CUTOFFS[CUTOFFS + pd.Timedelta(days=HORIZON_DAYS) <= test_cutoff]


def validation_split(cutoffs: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, pd.Timestamp]:
    """The last cutoff validates; the first fit uses the cutoffs whose outcome was known by then."""
    valid_cutoff = cutoffs.max()
    return cutoffs[cutoffs + pd.Timedelta(days=HORIZON_DAYS) <= valid_cutoff], valid_cutoff


def stages(snapshots: pd.DataFrame, cutoffs: pd.DatetimeIndex):
    fit_cutoffs, valid_cutoff = validation_split(cutoffs)
    return (snapshots[snapshots["cutoff"].isin(fit_cutoffs)], snapshots[snapshots["cutoff"] == valid_cutoff],
            snapshots[snapshots["cutoff"].isin(cutoffs)])


def score_cutoff(snapshots: pd.DataFrame, test_cutoff) -> tuple[list, list, dict]:
    """Every model and seed on one test cutoff."""
    rows, fits, predictions = [], [], {}
    fit, valid, full = stages(snapshots, training_cutoffs(test_cutoff))
    test = snapshots[snapshots["cutoff"] == test_cutoff]
    label = test_cutoff.date().isoformat()
    for seed in SEEDS:
        for name in MODELS:
            if name == "recency" and seed != SEEDS[0]:
                continue
            started = time.perf_counter()
            probability, details = fit_and_score(name, fit, valid, full, test, seed, max_epochs=MAX_EPOCHS)
            report = classification_report(test["label"], probability)
            rows.append({"test_cutoff": label, "model": name, "seed": seed, "fit_rows": len(fit), "valid_rows": len(valid),
                         "train_rows": len(full), "valid_roc_auc": details["valid_auc"],
                         "seconds": round(time.perf_counter() - started, 1), **report})
            fits.append({"test_cutoff": label, "model": name, "seed": seed, **details})
            predictions[(test_cutoff, name, seed)] = probability
            print(f"{label} {name:13} seed {seed}  validation ROC AUC {details['valid_auc']:.3f}"
                  f"  test ROC AUC {report['roc_auc']:.3f}  PR AUC {report['pr_auc']:.3f}", flush=True)
    return rows, fits, predictions


def backtest(snapshots: pd.DataFrame, jobs: int = 1) -> tuple[pd.DataFrame, dict, dict]:
    parts = joblib.Parallel(n_jobs=jobs)(joblib.delayed(score_cutoff)(snapshots, cutoff) for cutoff in TEST_CUTOFFS)
    rows = [row for part in parts for row in part[0]]
    fits = [fit for part in parts for fit in part[1]]
    return pd.DataFrame(rows), {"fits": fits}, {key: value for part in parts for key, value in part[2].items()}


def chosen_variant(results: pd.DataFrame) -> str:
    """The network variant with the better mean validation ROC AUC: the test cutoffs play no part."""
    variants = results[results["model"].isin(["network", "network_plain"])]
    return variants.groupby("model")["valid_roc_auc"].mean().idxmax()


def comparisons(labels, scores: dict, variant: str) -> dict:
    """Paired bootstrap of the chosen network against each other model on the last test cutoff, seed 0."""
    return {name: paired_auc_difference(labels, scores[variant], scores[name], resamples=200 if IS_SAMPLE else 1000)
            for name in MODELS if name != variant}


def train_final(snapshots: pd.DataFrame, results: pd.DataFrame) -> dict:
    """The model to serve: the network variant with the better validation ROC AUC in the backtest,
    trained with the same two stages on every snapshot whose outcome is known."""
    variant = chosen_variant(results)
    fit, valid, full = stages(snapshots, CUTOFFS)
    bins = variant == "network"
    first_encoder = make_encoder(bins=bins).fit(as_inputs(fit))
    first, details = fit_network(first_encoder.transform(as_inputs(fit)), fit["label"].to_numpy(),
                                 first_encoder.transform(as_inputs(valid)), valid["label"].to_numpy(),
                                 seed=SEEDS[0], max_epochs=MAX_EPOCHS)
    encoder = make_encoder(bins=bins).fit(as_inputs(full))
    model = refit_network(encoder.transform(as_inputs(full)), full["label"].to_numpy(), details["best_epoch"], SEEDS[0])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "model.keras")
    joblib.dump(encoder, MODEL_DIR / "encoder.joblib")
    metadata = {
        "task": "repurchase", "horizon_days": HORIZON_DAYS, "variant": variant, "binned_inputs": bins,
        "features": list(FEATURES), "training_cutoffs": [cutoff.date().isoformat() for cutoff in CUTOFFS],
        "validation_cutoff": valid["cutoff"].max().date().isoformat(), "rows": len(full), **details,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=1, help="test cutoffs to run at the same time (1 to 3)")
    args = parser.parse_args()

    tables = {name: read_extract(DATASETS[name], EXTRACTS_DIR) for name in ("internet_sales", "products", "customers")}
    lines = order_lines(tables["internet_sales"], tables["products"])
    snapshots = build_snapshots(lines, tables["customers"], CUTOFFS)
    numeric_matrix_sanity(snapshots)
    rates = snapshots.groupby("cutoff")["label"].agg(["size", "mean"])
    print(f"{len(snapshots):,} customer snapshots, repurchase rate {rates['mean'].min():.1%}-{rates['mean'].max():.1%}")

    results, fits, predictions = backtest(snapshots, args.jobs)
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    results.round(5).to_csv(TASK_DIR / "backtest.csv", index=False, lineterminator="\n")
    labels = snapshots.loc[snapshots["cutoff"] == TEST_CUTOFFS[-1], "label"].to_numpy()
    scores = {name: predictions[(TEST_CUTOFFS[-1], name, SEEDS[0])] for name in MODELS}
    np.savez_compressed(TASK_DIR / "last_cutoff_scores.npz", label=labels, **scores)
    variant = chosen_variant(results)
    report = {
        "task": "Online customer places another order within 90 days of the cutoff",
        "data_source": DATA_SOURCE,
        "snapshots": {cutoff.date().isoformat(): {"customers": int(row["size"]), "repurchase_rate": float(row["mean"])}
                      for cutoff, row in rates.iterrows()},
        "test_cutoffs": [cutoff.date().isoformat() for cutoff in TEST_CUTOFFS],
        "seeds": list(SEEDS),
        "summary": summarise(results, MODELS),
        "chosen_network": variant,
        "chosen_network_vs_others_last_cutoff": comparisons(labels, scores, variant),
        **fits,
        "final_model": train_final(snapshots, results),
    }
    (TASK_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["summary"], indent=1)[:2000])


if __name__ == "__main__":
    main()
