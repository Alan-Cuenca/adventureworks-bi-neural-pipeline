"""Two checks for the model card of the repurchase network: python -m src.evaluation.groups

1. Does it need personal data? The backtest is repeated with gender, marital status and age added to the
   inputs, and with the whole profile hidden.
2. Does it treat groups alike? On the last test cutoff, contact the 20% of customers with the
   highest score and compare who is reached.

Writes outputs/repurchase/groups.json. The served network is not changed.
"""
import json
import os

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from src.config import EXTRACTS_DIR
from src.data.extract import read_extract
from src.data.schema import DATASETS
from src.features.repurchase import CATEGORICAL, SENSITIVE, build_snapshots, order_lines
from src.models.repurchase_models import fit_and_score
from src.pipelines.repurchase import CUTOFFS, MAX_EPOCHS, SEEDS, TASK_DIR, TEST_CUTOFFS, stages, training_cutoffs

PROFILE = ("yearly_income", "total_children", "children_at_home", "cars_owned", *CATEGORICAL)
# Name: (columns added, columns hidden)
INPUTS = {"served": ((), ()), "with gender, marital status and age": (SENSITIVE, ()),
          "orders only, no profile": ((), PROFILE)}
CONTACTED = 0.20


def hide(snapshots: pd.DataFrame, columns) -> pd.DataFrame:
    """The same value for everybody: the network has the column but learns nothing from it."""
    return snapshots.assign(**{column: "hidden" if column in CATEGORICAL else 0.0 for column in columns})


def score(snapshots: pd.DataFrame, added, removed, cutoff) -> np.ndarray:
    hidden = hide(snapshots, removed)
    test = hidden[hidden["cutoff"] == cutoff]
    parts = stages(hidden, training_cutoffs(cutoff))
    return np.stack([fit_and_score("network_plain", *parts, test, seed, max_epochs=MAX_EPOCHS, extra=added)[0]
                     for seed in SEEDS])


def group_table(test: pd.DataFrame, probability: np.ndarray, share: float = CONTACTED) -> dict:
    contacted = pd.Series(probability, index=test.index).rank(ascending=False, method="first") <= round(len(test) * share)
    table = test.assign(probability=probability, contacted=contacted)
    table["age"] = pd.cut(table["age_years"], [0, 45, 60, 200], right=False, labels=["under 45", "45 to 59", "60 or more"])
    return {
        column: {
            str(value): {
                "customers": len(group), "ordered": float(group["label"].mean()),
                "mean_probability": float(group["probability"].mean()), "contacted": float(group["contacted"].mean()),
                "buyers_reached": float(group.loc[group["label"] == 1, "contacted"].mean()),
                "roc_auc": float(roc_auc_score(group["label"], group["probability"])),
            } for value, group in table.groupby(column, observed=True)
        } for column in ("gender", "marital_status", "age", "country")
    }


def main() -> None:
    tables = {name: read_extract(DATASETS[name], EXTRACTS_DIR) for name in ("internet_sales", "products", "customers")}
    snapshots = build_snapshots(order_lines(tables["internet_sales"], tables["products"]), tables["customers"], CUTOFFS)
    runs = [(name, cutoff) for name in INPUTS for cutoff in TEST_CUTOFFS]
    scores = dict(zip(runs, Parallel(n_jobs=3)(delayed(score)(snapshots, *INPUTS[name], cutoff) for name, cutoff in runs)))
    report = {"inputs": {}, "contacted_share": CONTACTED, "cutoff": TEST_CUTOFFS[-1].date().isoformat()}
    for name in INPUTS:
        report["inputs"][name] = {
            cutoff.date().isoformat(): float(np.mean([roc_auc_score(snapshots.loc[snapshots["cutoff"] == cutoff, "label"], p)
                                                      for p in scores[name, cutoff]])) for cutoff in TEST_CUTOFFS}
    last = snapshots[snapshots["cutoff"] == TEST_CUTOFFS[-1]]
    report["groups"] = {name: group_table(last, scores[name, TEST_CUTOFFS[-1]][0]) for name in INPUTS}
    (TASK_DIR / "groups.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(pd.DataFrame(report["inputs"]).T.assign(mean=lambda t: t.mean(axis=1)).round(3).to_string())
    for name in INPUTS:
        print("\n" + name)
        for groups in report["groups"][name].values():
            print(pd.DataFrame(groups).T.round(3).to_string())


if __name__ == "__main__":
    main()
