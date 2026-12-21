"""The candidates for the repurchase task, all fed the same features.

- recency: ranks customers by days since their last order. The direction is read from the
  training rows: in this data customers come back one to two years after an order, so the
  usual "recent buyers buy again" rule points the wrong way
- logistic: logistic regression on the encoded features
- boosting: histogram gradient boosting, the strong tabular reference
- network: a small Keras multilayer perceptron
- network_plain: the same network without the binned inputs, kept as an ablation

The logistic regression and `network` also see every numeric feature cut into quantile bins
(one-hot), next to its scaled value; `network_plain` and boosting do not.

Every candidate is fitted in two stages (see `fit_and_score`):
1. fit on the earlier cutoffs and measure on a later validation cutoff, which also sets the
   number of epochs (network) or trees (boosting);
2. refit on every training cutoff with that number, then score the test cutoff.
Encoders are fitted on the rows each stage trains on, never on validation or test rows.
"""
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder, StandardScaler

from src.features.repurchase import CATEGORICAL, NUMERIC

SKEWED = (
    "recency_days", "tenure_days", "orders", "orders_90d", "orders_180d", "spend", "spend_90d",
    "mean_order_value", "last_order_value", "distinct_products", "mean_gap_days", "yearly_income",
)
FEW_VALUES = ("total_children", "children_at_home", "cars_owned")  # 0-5: scaled values say it all
BINNED = tuple(name for name in NUMERIC if name not in FEW_VALUES)
BINS = 32
MODELS = ("recency", "logistic", "boosting", "network_plain", "network")

# Shares and counts pile up on a few values, so some quantile bins coincide and are merged.
warnings.filterwarnings("ignore", message="Bins whose width are too small", category=UserWarning)


def _categorical(extra) -> list:
    return [*CATEGORICAL, *(name for name in extra if name != "age_years")]


def make_encoder(bins: bool = True, extra=()) -> ColumnTransformer:
    """`extra` adds columns of SENSITIVE as inputs. Only the comparison in src.evaluation.groups uses it."""
    plain = [name for name in (*NUMERIC, *extra) if name not in SKEWED and name not in _categorical(extra)]
    parts = [
        ("skewed", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                 SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), list(SKEWED)),
        ("plain", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), plain),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), _categorical(extra)),
    ]
    if bins:
        parts.append(("bins", make_pipeline(
            SimpleImputer(strategy="median"),
            KBinsDiscretizer(n_bins=BINS, encode="onehot-dense", strategy="quantile",
                             quantile_method="averaged_inverted_cdf"),
        ), list(BINNED)))
    return ColumnTransformer(parts)


def as_inputs(frame, extra=()):
    """Categorical columns as plain objects: pandas 3 strings would confuse the encoder."""
    frame = frame[[*NUMERIC, *CATEGORICAL, *extra]].copy()
    frame[_categorical(extra)] = frame[_categorical(extra)].astype(object)
    return frame


def build_network(inputs: int, seed: int):
    import keras
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")  # one model per fold retraces on purpose

    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        keras.Input((inputs,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc")])
    return model


def fit_network(x_train, y_train, x_valid, y_valid, seed: int, max_epochs: int = 200, patience: int = 10):
    import keras

    model = build_network(x_train.shape[1], seed)
    stop = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience, restore_best_weights=True)
    history = model.fit(x_train, y_train, validation_data=(x_valid, y_valid), epochs=max_epochs, batch_size=512,
                        callbacks=[stop], verbose=0)
    epochs = len(history.history["loss"])
    best = int(np.argmax(history.history["val_auc"])) + 1
    return model, {"epochs_run": epochs, "best_epoch": best, "hit_epoch_cap": epochs == max_epochs}


def _encode(name: str, extra, train, *others):
    encoder = make_encoder(bins=name not in {"boosting", "network_plain"}, extra=extra).fit(as_inputs(train, extra))
    return encoder, [encoder.transform(as_inputs(part, extra)) for part in (train, *others)]


def refit_network(x, y, epochs: int, seed: int):
    """Train for a fixed number of epochs, the one early stopping chose on the validation cutoff."""
    model = build_network(x.shape[1], seed)
    model.fit(x, y, epochs=epochs, batch_size=512, verbose=0)
    return model


def fit_and_score(name: str, fit, valid, full, test, seed: int, max_epochs: int = 200, extra=()):
    """Stage 1 on `fit` measured on `valid`, stage 2 on `full` scored on `test`.

    Returns the test probabilities and the fit details, including the validation ROC AUC.
    """
    y_fit, y_valid, y_full = fit["label"].to_numpy(), valid["label"].to_numpy(), full["label"].to_numpy()

    if name == "recency":
        sign = 1.0 if roc_auc_score(y_fit, fit["recency_days"]) >= 0.5 else -1.0
        valid_auc = roc_auc_score(y_valid, sign * valid["recency_days"])
        sign = 1.0 if roc_auc_score(y_full, full["recency_days"]) >= 0.5 else -1.0
        score = sign * test["recency_days"].to_numpy(dtype=float)
        return (score - score.min()) / (np.ptp(score) or 1), {"valid_auc": valid_auc, "older_is_likelier": sign > 0}

    _, (x_fit, x_valid) = _encode(name, extra, fit, valid)
    encoder, (x_full, x_test) = _encode(name, extra, full, test)

    if name == "logistic":
        valid_auc = roc_auc_score(y_valid, LogisticRegression(max_iter=2000).fit(x_fit, y_fit).predict_proba(x_valid)[:, 1])
        model = LogisticRegression(max_iter=2000).fit(x_full, y_full)
        return model.predict_proba(x_test)[:, 1], {"valid_auc": valid_auc}
    if name == "boosting":
        patience = 30
        first = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=1000, early_stopping=True,
                                               n_iter_no_change=patience, random_state=seed)
        first.fit(x_fit, y_fit, X_val=x_valid, y_val=y_valid)
        trees = first.n_iter_ if first.n_iter_ == 1000 else max(1, first.n_iter_ - patience)
        model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=trees, early_stopping=False,
                                               random_state=seed).fit(x_full, y_full)
        details = {"valid_auc": roc_auc_score(y_valid, first.predict_proba(x_valid)[:, 1]), "trees": int(trees)}
        return model.predict_proba(x_test)[:, 1], details
    if name in {"network", "network_plain"}:
        first, details = fit_network(x_fit, y_fit, x_valid, y_valid, seed, max_epochs=max_epochs)
        details["valid_auc"] = roc_auc_score(y_valid, first.predict(x_valid, batch_size=4096, verbose=0).ravel())
        model = refit_network(x_full, y_full, details["best_epoch"], seed)
        return model.predict(x_test, batch_size=4096, verbose=0).ravel(), details
    raise ValueError(f"Unknown model {name!r}")
