"""The candidates for the repurchase task, all fed the same features.

- recency: ranks customers by days since their last order. The direction is read from the
  training rows: in this data customers come back one to two years after an order, so the
  usual "recent buyers buy again" rule points the wrong way
- logistic: logistic regression on the encoded features
- boosting: histogram gradient boosting, the strong tabular reference
- network: a small Keras multilayer perceptron
- network_plain: the same network without the binned inputs, kept as an ablation

The logistic regression and the network also see every numeric feature cut into quantile bins
(one-hot), next to its scaled value. On validation customers of the first backtest origin this
lifted the network's ROC AUC from 0.80 to 0.88: repurchase here depends on sharp ranges of income,
recency and tenure, which trees find on their own and a small MLP on smooth inputs does not.
Boosting gets no bins: they did not help it on the same validation rows.

The encoder is fitted on training rows only. Validation rows, used for early stopping,
are whole customers held out from the training cutoffs, never rows from the test cutoff.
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


def make_encoder(bins: bool = True) -> ColumnTransformer:
    plain = [name for name in NUMERIC if name not in SKEWED]
    parts = [
        ("skewed", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                 SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), list(SKEWED)),
        ("plain", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), plain),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL)),
    ]
    if bins:
        parts.append(("bins", make_pipeline(
            SimpleImputer(strategy="median"),
            KBinsDiscretizer(n_bins=BINS, encode="onehot-dense", strategy="quantile",
                             quantile_method="averaged_inverted_cdf"),
        ), list(BINNED)))
    return ColumnTransformer(parts)


def as_inputs(frame):
    """Categorical columns as plain objects: pandas 3 strings would confuse the encoder."""
    frame = frame[[*NUMERIC, *CATEGORICAL]].copy()
    frame[list(CATEGORICAL)] = frame[list(CATEGORICAL)].astype(object)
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


def fit_and_score(name: str, train, valid, test, seed: int, max_epochs: int = 200):
    """Fit one candidate on `train` (early stopping on `valid`) and return test probabilities and fit details."""
    if name == "recency":
        sign = 1.0 if roc_auc_score(train["label"], train["recency_days"]) >= 0.5 else -1.0
        score = sign * test["recency_days"].to_numpy(dtype=float)
        return (score - score.min()) / (np.ptp(score) or 1), {"older_is_likelier": sign > 0}

    encoder = make_encoder(bins=name not in {"boosting", "network_plain"}).fit(as_inputs(train))
    x_train, x_valid, x_test = (encoder.transform(as_inputs(part)) for part in (train, valid, test))
    y_train, y_valid = train["label"].to_numpy(), valid["label"].to_numpy()

    if name == "logistic":
        model = LogisticRegression(max_iter=2000).fit(x_train, y_train)
        return model.predict_proba(x_test)[:, 1], {}
    if name == "boosting":
        model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=1000, early_stopping=True,
                                               n_iter_no_change=30, random_state=seed)
        model.fit(x_train, y_train, X_val=x_valid, y_val=y_valid)
        return model.predict_proba(x_test)[:, 1], {"iterations": int(model.n_iter_)}
    if name in {"network", "network_plain"}:
        model, details = fit_network(x_train, y_train, x_valid, y_valid, seed, max_epochs=max_epochs)
        return model.predict(x_test, batch_size=4096, verbose=0).ravel(), details
    raise ValueError(f"Unknown model {name!r}")
