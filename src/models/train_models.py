"""Train and evaluate the four networks with cross-validation.

Everything that learns from data (the median threshold, imputation, scaling, encoding)
is fitted on the training fold only. The saved model is the one from the first fold, and
its reported metrics come from the rows that fold held out.
"""
import argparse
import json

import joblib
import keras
import numpy as np
from keras.callbacks import EarlyStopping
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.config import DATA_SOURCE, MODELS_DIR
from src.models.model_factory import build_model, build_preprocessor
from src.models.tasks import TASKS, Task, load_training_frame, prepare_features

SEED = 42


def _curve(y_true, probability, points: int = 60) -> list[list[float]]:
    fpr, tpr, _ = roc_curve(y_true, probability)
    grid = np.linspace(0, 1, points)
    return [[0.0, 0.0]] + [[round(float(x), 4), round(float(np.interp(x, fpr, tpr)), 4)] for x in grid]


def _scores(y_true, probability) -> dict:
    predicted = (probability > 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
        "roc_curve": _curve(y_true, probability),
    }


def _fit_fold(task: Task, features, target, groups, train, test, epochs: int):
    threshold = float(target.iloc[train].median())
    y_train = (target.iloc[train] > threshold).astype(int).to_numpy()
    y_test = (target.iloc[test] > threshold).astype(int).to_numpy()

    preprocessor = build_preprocessor(task)
    x_train = preprocessor.fit_transform(features.iloc[train]).astype("float32")
    x_test = preprocessor.transform(features.iloc[test]).astype("float32")

    # Early stopping watches a slice of the training fold, also split by group.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    fit, validation = next(splitter.split(x_train, y_train, groups[train]))
    keras.utils.set_random_seed(SEED)
    network = build_model(x_train.shape[1])
    network.fit(
        x_train[fit],
        y_train[fit],
        validation_data=(x_train[validation], y_train[validation]),
        epochs=epochs,
        batch_size=256 if len(fit) > 10_000 else 32,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
        verbose=0,
    )
    baseline = LogisticRegression(max_iter=2000).fit(x_train, y_train)
    return {
        "threshold": threshold,
        "preprocessor": preprocessor,
        "network": network,
        "network_scores": _scores(y_test, network.predict(x_test, verbose=0).ravel()),
        "baseline_scores": _scores(y_test, baseline.predict_proba(x_test)[:, 1]),
        "n_train": len(train),
        "n_test": len(test),
    }


def _describe_inputs(task: Task, features) -> dict:
    """Ranges and categories the app needs to draw its form without the dataset."""
    description = {
        "numeric": {
            column: {
                "min": float(features[column].min()),
                "median": float(features[column].median()),
                "max": float(features[column].max()),
            }
            for column in task.numeric
        },
        "categorical": {column: sorted(features[column].astype(str).unique()) for column in task.categorical},
    }
    if "Subcategoria" in task.categorical:  # each subcategory belongs to one category
        pairs = features[["Subcategoria", "CategoriaPrincipal"]].drop_duplicates().sort_values("Subcategoria")
        description["category_of"] = dict(zip(pairs["Subcategoria"], pairs["CategoriaPrincipal"]))
    return description


def train_task(task: Task, folds: int = 5, epochs: int = 60) -> dict:
    frame = load_training_frame(task)
    features, target = prepare_features(frame, task), frame[task.target]
    groups = (frame[task.group] if task.group else frame.index.to_series()).to_numpy()

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    splits = splitter.split(features, target > target.median(), groups)
    results = [_fit_fold(task, features, target, groups, tr, te, epochs) for tr, te in splits]
    chosen = results[0]

    directory = MODELS_DIR / task.name
    directory.mkdir(parents=True, exist_ok=True)
    chosen["network"].save(directory / "model.keras")
    joblib.dump(chosen["preprocessor"], directory / "preprocessor.joblib")
    report = {
        "task": task.name,
        "data_source": DATA_SOURCE,
        "rows": len(frame),
        "threshold": chosen["threshold"],
        "n_train": chosen["n_train"],
        "n_test": chosen["n_test"],
        "network": chosen["network_scores"],
        "baseline": chosen["baseline_scores"],
        "cv_roc_auc": {
            kind: {
                "mean": float(np.mean([r[f"{kind}_scores"]["roc_auc"] for r in results])),
                "std": float(np.std([r[f"{kind}_scores"]["roc_auc"] for r in results])),
                "folds": folds,
            }
            for kind in ("network", "baseline")
        },
        "inputs": _describe_inputs(task, features),
    }
    (directory / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    cv = report["cv_roc_auc"]
    print(
        f"{task.name:10} rows={len(frame):6}  "
        f"AUC network {cv['network']['mean']:.3f} ± {cv['network']['std']:.3f}  "
        f"logistic {cv['baseline']['mean']:.3f} ± {cv['baseline']['std']:.3f}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS), action="append", help="default: all tasks")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    for name in args.task or TASKS:
        train_task(TASKS[name], args.folds, args.epochs)


if __name__ == "__main__":
    main()
