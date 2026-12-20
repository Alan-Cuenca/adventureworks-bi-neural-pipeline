"""Repurchase: will a customer place another online order in the next 90 days?

python -m src.pipelines.repurchase           full extracts, writes outputs/repurchase and outputs/models/repurchase
DATA_SOURCE=sample python -m src.pipelines.repurchase   quick run on the sample, writes under outputs/sample

Evaluation is a backtest. For each test cutoff T, the models learn from monthly snapshots
whose 90-day outcome was already known at T (cutoff + 90 days <= T) and are scored on the
customers as they stood at T. Nothing from on or after T reaches training.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import DATA_SOURCE, EXTRACTS_DIR, OUTPUT_DIR
from src.data.extract import read_extract
from src.data.schema import DATASETS
from src.evaluation.metrics import classification_report, paired_auc_difference
from src.features.repurchase import FEATURES, HORIZON_DAYS, build_snapshots, numeric_matrix_sanity, order_lines
from src.models.repurchase_models import MODELS, as_inputs, fit_network, make_encoder

IS_SAMPLE = DATA_SOURCE == "sample"
# Repeat orders only become common once accessories and clothing launch online on 2012-12-28:
# before that the 90-day repurchase rate is about 0%, a different business. Snapshots start in 2013.
CUTOFFS = pd.date_range("2013-01-01", "2013-10-01", freq="MS")
TEST_CUTOFFS = pd.to_datetime(["2013-08-01", "2013-09-01", "2013-10-01"])
SEEDS = (0,) if IS_SAMPLE else (0, 1, 2)
MAX_EPOCHS = 20 if IS_SAMPLE else 200
VALID_SHARE = 0.2
TASK_DIR = OUTPUT_DIR / "repurchase"
MODEL_DIR = OUTPUT_DIR / "models" / "repurchase"


def training_cutoffs(test_cutoff) -> pd.DatetimeIndex:
    """Cutoffs whose whole label window ends before the test cutoff."""
    return CUTOFFS[CUTOFFS + pd.Timedelta(days=HORIZON_DAYS) <= test_cutoff]


def split_by_customer(frame: pd.DataFrame, seed: int):
    splitter = GroupShuffleSplit(n_splits=1, test_size=VALID_SHARE, random_state=seed)
    train_rows, valid_rows = next(splitter.split(frame, groups=frame["CustomerKey"]))
    return frame.iloc[train_rows], frame.iloc[valid_rows]


def backtest(snapshots: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    from src.models.repurchase_models import fit_and_score

    rows, fits, predictions = [], [], {}
    for test_cutoff in TEST_CUTOFFS:
        history = snapshots[snapshots["cutoff"].isin(training_cutoffs(test_cutoff))]
        test = snapshots[snapshots["cutoff"] == test_cutoff]
        for seed in SEEDS:
            train, valid = split_by_customer(history, seed)
            for name in MODELS:
                if name == "recency" and seed != SEEDS[0]:
                    continue
                started = time.perf_counter()
                probability, details = fit_and_score(name, train, valid, test, seed, max_epochs=MAX_EPOCHS)
                report = classification_report(test["label"], probability)
                rows.append({"test_cutoff": test_cutoff.date().isoformat(), "model": name, "seed": seed,
                             "train_rows": len(train), "seconds": round(time.perf_counter() - started, 1), **report})
                fits.append({"test_cutoff": test_cutoff.date().isoformat(), "model": name, "seed": seed, **details})
                predictions[(test_cutoff, name, seed)] = probability
                print(f"{test_cutoff:%Y-%m-%d} {name:9} seed {seed}  ROC AUC {report['roc_auc']:.3f}"
                      f"  PR AUC {report['pr_auc']:.3f}", flush=True)
    return pd.DataFrame(rows), {"fits": fits}, predictions


def summarise(results: pd.DataFrame) -> dict:
    metrics = ["roc_auc", "pr_auc", "brier", "lift_top10"]
    by_origin = results.groupby(["model", "test_cutoff"])[metrics].mean()
    summary = {}
    for name in MODELS:
        frame = by_origin.loc[name]
        summary[name] = {metric: {"mean": float(frame[metric].mean()), "min": float(frame[metric].min()),
                                  "max": float(frame[metric].max())} for metric in metrics}
        seeds = results[results["model"] == name].groupby("seed")["roc_auc"].mean()
        summary[name]["roc_auc_seed_sd"] = float(seeds.std(ddof=0)) if len(seeds) > 1 else 0.0
    return summary


def comparisons(snapshots, predictions) -> dict:
    """Paired bootstrap of the network against each other model on the last test cutoff, seed 0."""
    cutoff = TEST_CUTOFFS[-1]
    labels = snapshots.loc[snapshots["cutoff"] == cutoff, "label"].to_numpy()
    network = predictions[(cutoff, "network", SEEDS[0])]
    return {name: paired_auc_difference(labels, network, predictions[(cutoff, name, SEEDS[0])],
                                        resamples=200 if IS_SAMPLE else 1000)
            for name in MODELS if name != "network"}


def train_final(snapshots: pd.DataFrame) -> dict:
    """The model to serve: the network trained on every snapshot whose outcome is known."""
    train, valid = split_by_customer(snapshots, SEEDS[0])
    encoder = make_encoder().fit(as_inputs(train))
    model, details = fit_network(encoder.transform(as_inputs(train)), train["label"].to_numpy(),
                                 encoder.transform(as_inputs(valid)), valid["label"].to_numpy(),
                                 seed=SEEDS[0], max_epochs=MAX_EPOCHS)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "model.keras")
    joblib.dump(encoder, MODEL_DIR / "encoder.joblib")
    metadata = {
        "task": "repurchase", "horizon_days": HORIZON_DAYS, "features": list(FEATURES),
        "training_cutoffs": [cutoff.date().isoformat() for cutoff in CUTOFFS], "rows": len(train),
        "validation_rows": len(valid), **details,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    return metadata


def main() -> None:
    tables = {name: read_extract(DATASETS[name], EXTRACTS_DIR) for name in ("internet_sales", "products", "customers")}
    lines = order_lines(tables["internet_sales"], tables["products"])
    snapshots = build_snapshots(lines, tables["customers"], CUTOFFS)
    numeric_matrix_sanity(snapshots)
    rates = snapshots.groupby("cutoff")["label"].agg(["size", "mean"])
    print(f"{len(snapshots):,} customer snapshots, repurchase rate {rates['mean'].min():.1%}-{rates['mean'].max():.1%}")

    results, fits, predictions = backtest(snapshots)
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    results.round(5).to_csv(TASK_DIR / "backtest.csv", index=False, lineterminator="\n")
    np.savez_compressed(TASK_DIR / "last_cutoff_scores.npz", label=snapshots.loc[
        snapshots["cutoff"] == TEST_CUTOFFS[-1], "label"].to_numpy(),
        **{name: predictions[(TEST_CUTOFFS[-1], name, SEEDS[0])] for name in MODELS})
    report = {
        "task": "Online customer places another order within 90 days of the cutoff",
        "data_source": DATA_SOURCE,
        "snapshots": {cutoff.date().isoformat(): {"customers": int(row["size"]), "repurchase_rate": float(row["mean"])}
                      for cutoff, row in rates.iterrows()},
        "test_cutoffs": [cutoff.date().isoformat() for cutoff in TEST_CUTOFFS],
        "seeds": list(SEEDS),
        "summary": summarise(results),
        "network_vs_others_last_cutoff": comparisons(snapshots, predictions),
        **fits,
        "final_model": train_final(snapshots),
    }
    (TASK_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["summary"], indent=1)[:2000])


if __name__ == "__main__":
    main()
