"""The candidates for the stockout task.

- cover: days of cover (stock on hand over average daily sales), the textbook rule. No training
  beyond reading its direction from the training rows
- logistic: logistic regression on the window summaries
- boosting: histogram gradient boosting on the same summaries
- mlp: a dense Keras network on the same summaries
- lstm: a Keras LSTM over the raw 28-day sequence of daily movements, joined with the same
  summaries. Against `mlp`, it shows what reading the sequence itself adds

Every candidate is fitted in two stages, as in the repurchase task: fit on the earlier days and
early-stop on a later validation period, then refit on every training day with the chosen number
of epochs or trees and score the test period.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features.stockout import CATEGORICAL, NUMERIC, signed_log

MODELS = ("cover", "logistic", "boosting", "mlp", "lstm")
NETWORKS = ("mlp", "lstm")


def make_encoder() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", make_pipeline(FunctionTransformer(signed_log, feature_names_out="one-to-one"), StandardScaler()),
         list(NUMERIC)),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL)),
    ])


def _inputs(frame):
    frame = frame[[*NUMERIC, *CATEGORICAL]].copy()
    frame[list(CATEGORICAL)] = frame[list(CATEGORICAL)].astype(object)
    return frame


def build_network(name: str, tabular: int, sequence_shape, seed: int):
    import keras
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    keras.utils.set_random_seed(seed)
    table_input = keras.Input((tabular,), name="summaries")
    table = keras.layers.Dense(32, activation="relu")(table_input)
    inputs = [table_input]
    if name == "lstm":
        sequence_input = keras.Input(sequence_shape, name="days")
        inputs = [sequence_input, table_input]
        table = keras.layers.Concatenate()([keras.layers.LSTM(32)(sequence_input), table])
    hidden = keras.layers.Dropout(0.2)(keras.layers.Dense(32, activation="relu")(table))
    output = keras.layers.Dense(1, activation="sigmoid")(hidden)
    model = keras.Model(inputs, output)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc")])
    return model


def _network_inputs(name, tabular, sequences):
    return [sequences, tabular] if name == "lstm" else [tabular]


def fit_network(name, fit_data, valid_data, seed: int, max_epochs: int = 100, patience: int = 8):
    """Early stopping on validation ROC AUC; `*_data` are (tabular, sequences, labels)."""
    import keras

    model = build_network(name, fit_data[0].shape[1], fit_data[1].shape[1:], seed)
    stop = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience, restore_best_weights=True)
    history = model.fit(_network_inputs(name, *fit_data[:2]), fit_data[2],
                        validation_data=(_network_inputs(name, *valid_data[:2]), valid_data[2]),
                        epochs=max_epochs, batch_size=512, callbacks=[stop], verbose=0)
    epochs = len(history.history["loss"])
    best = int(np.argmax(history.history["val_auc"])) + 1
    return model, {"epochs_run": epochs, "best_epoch": best, "hit_epoch_cap": epochs == max_epochs}


def refit_network(name, data, epochs: int, seed: int):
    model = build_network(name, data[0].shape[1], data[1].shape[1:], seed)
    model.fit(_network_inputs(name, *data[:2]), data[2], epochs=epochs, batch_size=512, verbose=0)
    return model


def _predict(model, name, tabular, sequences):
    return model.predict(_network_inputs(name, tabular, sequences), batch_size=4096, verbose=0).ravel()


def fit_and_score(name: str, fit, valid, full, test, seed: int, max_epochs: int = 100):
    """Each argument is a (table, sequences) pair. Returns test probabilities and fit details."""
    (fit_table, fit_seq), (valid_table, valid_seq), (full_table, full_seq), (test_table, test_seq) = fit, valid, full, test
    y_fit, y_valid, y_full = (part["label"].to_numpy() for part in (fit_table, valid_table, full_table))

    if name == "cover":
        sign = 1.0 if roc_auc_score(y_fit, fit_table["cover_days"]) >= 0.5 else -1.0
        valid_auc = roc_auc_score(y_valid, sign * valid_table["cover_days"])
        sign = 1.0 if roc_auc_score(y_full, full_table["cover_days"]) >= 0.5 else -1.0
        score = sign * test_table["cover_days"].to_numpy(dtype=float)
        return (score - score.min()) / (np.ptp(score) or 1), {"valid_auc": valid_auc, "more_cover_is_riskier": sign > 0}

    first_encoder = make_encoder().fit(_inputs(fit_table))
    x_fit, x_valid = (first_encoder.transform(_inputs(part)) for part in (fit_table, valid_table))
    encoder = make_encoder().fit(_inputs(full_table))
    x_full, x_test = (encoder.transform(_inputs(part)) for part in (full_table, test_table))

    if name == "logistic":
        first = LogisticRegression(max_iter=3000).fit(x_fit, y_fit)
        model = LogisticRegression(max_iter=3000).fit(x_full, y_full)
        return model.predict_proba(x_test)[:, 1], {"valid_auc": roc_auc_score(y_valid, first.predict_proba(x_valid)[:, 1])}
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
    if name in NETWORKS:
        first, details = fit_network(name, (x_fit, fit_seq, y_fit), (x_valid, valid_seq, y_valid), seed,
                                     max_epochs=max_epochs)
        details["valid_auc"] = roc_auc_score(y_valid, _predict(first, name, x_valid, valid_seq))
        model = refit_network(name, (x_full, full_seq, y_full), details["best_epoch"], seed)
        return _predict(model, name, x_test, test_seq), details
    raise ValueError(f"Unknown model {name!r}")
