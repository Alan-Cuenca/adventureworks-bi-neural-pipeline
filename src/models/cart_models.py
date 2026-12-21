"""The candidates for the cart task. Each returns one score per add-on.

- popularity: the add-ons sold most often in the training orders
- also_bought: "customers who bought this also bought", the share of training orders with each cart
  item that also hold the candidate, averaged over the cart. The rule shops use without a network
- logistic: multinomial logistic regression on cart, history and profile
- boosting: histogram gradient boosting on the same inputs
- network_cart: item embeddings averaged over the cart, then a dense layer (ablation)
- network: the same embeddings over the cart and over past purchases, joined with the profile

Two stages, as in the other tasks: an early fit measured on a later validation period sets the
number of epochs or trees, and the model is refitted on every training order.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluation.ranking import ranking_report, ranks
from src.features.cart import CATEGORICAL, NUMERIC, Examples

MODELS = ("popularity", "also_bought", "logistic", "boosting", "network_cart", "network")
NETWORKS = ("network_cart", "network")
EMBEDDING = 16


def make_encoder() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", StandardScaler(), list(NUMERIC)),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL)),
    ])


def profile_inputs(table):
    frame = table[[*NUMERIC, *CATEGORICAL]].copy()
    frame[list(CATEGORICAL)] = frame[list(CATEGORICAL)].astype(object)
    return frame


def item_ids(matrix: np.ndarray, length: int) -> np.ndarray:
    """0/1 rows as padded lists of item ids: 0 is padding, 1 means "nothing", items start at 2."""
    ids = np.zeros((len(matrix), length), dtype=np.int32)
    for row, values in enumerate(matrix):
        found = np.flatnonzero(values)[:length] + 2
        ids[row, :max(1, len(found))] = found if len(found) else 1
    return ids


def network_inputs(name: str, examples: Examples, encoder) -> list:
    """Every list is as long as the item vocabulary, so no cart or history is ever cut."""
    length = len(examples.items)
    inputs = [item_ids(examples.cart, length)]
    if name == "network":
        inputs += [item_ids(examples.history, length),
                   encoder.transform(profile_inputs(examples.table)).astype(np.float32)]
    return inputs


def build_network(name: str, items: int, add_ons: int, profile: int, seed: int):
    import keras
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    keras.utils.set_random_seed(seed)
    embedding = keras.layers.Embedding(items + 2, EMBEDDING, mask_zero=True, name="item_embedding")
    average = keras.layers.GlobalAveragePooling1D()
    cart = keras.Input((items,), dtype="int32", name="cart")
    inputs, joined = [cart], average(embedding(cart))
    if name == "network":
        history, person = keras.Input((items,), dtype="int32", name="history"), keras.Input((profile,), name="profile")
        inputs += [history, person]
        joined = keras.layers.Concatenate()([joined, average(embedding(history)),
                                             keras.layers.Dense(16, activation="relu")(person)])
    hidden = keras.layers.Dropout(0.2)(keras.layers.Dense(64, activation="relu")(joined))
    model = keras.Model(inputs, keras.layers.Dense(add_ons, activation="softmax")(hidden))
    model.compile(optimizer=keras.optimizers.Adam(3e-3), loss="sparse_categorical_crossentropy")
    return model


def fit_network(name, fit: Examples, valid: Examples, encoder, seed: int, max_epochs: int = 500, patience: int = 8):
    import keras

    x_fit, x_valid = network_inputs(name, fit, encoder), network_inputs(name, valid, encoder)
    model = build_network(name, len(fit.items), len(fit.add_ons), len(encoder.get_feature_names_out()), seed)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    history = model.fit(x_fit, fit.target, validation_data=(x_valid, valid.target), epochs=max_epochs, batch_size=256,
                        callbacks=[stop], verbose=0)
    losses = history.history["val_loss"]
    return model, {"epochs_run": len(losses), "best_epoch": int(np.argmin(losses)) + 1,
                   "hit_epoch_cap": len(losses) == max_epochs}


def refit_network(name, full: Examples, encoder, epochs: int, seed: int):
    model = build_network(name, len(full.items), len(full.add_ons), len(encoder.get_feature_names_out()), seed)
    model.fit(network_inputs(name, full, encoder), full.target, epochs=epochs, batch_size=256, verbose=0)
    return model


def predict_network(model, name, examples: Examples, encoder) -> np.ndarray:
    return model.predict(network_inputs(name, examples, encoder), batch_size=4096, verbose=0)


def popularity(train: Examples) -> np.ndarray:
    return (np.bincount(train.target, minlength=len(train.add_ons)) + 1) / (len(train.target) + len(train.add_ons))


def also_bought(train: Examples, examples: Examples, smoothing: float = 10.0) -> np.ndarray:
    # Rebuild each training order once: its cart plus the hidden item.
    first = ~train.table["SalesOrderNumber"].duplicated().to_numpy()
    orders = train.cart[first].copy()
    orders[np.arange(first.sum()), train.add_on_columns[train.target[first]]] = 1
    together = orders.T @ orders[:, train.add_on_columns]
    share = (together + smoothing * popularity(train)) / (orders.sum(axis=0)[:, None] + smoothing)
    return examples.cart @ share / examples.cart.sum(axis=1, keepdims=True)


def _matrix(examples: Examples, encoder) -> np.ndarray:
    return np.hstack([examples.cart, examples.history, encoder.transform(profile_inputs(examples.table))])


def _all_classes(model, x, add_ons: int) -> np.ndarray:
    """Probabilities for every add-on, zero for the ones the training orders never had."""
    scores = np.zeros((len(x), add_ons))
    scores[:, model.classes_] = model.predict_proba(x)
    return scores


def _boosting(trees: int, seed: int, **options):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=trees, max_leaf_nodes=15, random_state=seed,
                                          **options)


def fit_and_score(name: str, fit: Examples, valid: Examples, full: Examples, test: Examples, seed: int,
                  max_epochs: int = 500, max_trees: int = 300):
    """Stage 1 on `fit` measured on `valid`, stage 2 on `full` scored on `test`."""
    size, details = len(fit.add_ons), {}
    if name == "popularity":
        on_valid = np.tile(popularity(fit), (len(valid.target), 1))
        on_test = np.tile(popularity(full), (len(test.target), 1))
    elif name == "also_bought":
        on_valid, on_test = also_bought(fit, valid), also_bought(full, test)
    else:
        early, encoder = (make_encoder().fit(profile_inputs(part.table)) for part in (fit, full))
        if name == "logistic":
            first = LogisticRegression(max_iter=3000).fit(_matrix(fit, early), fit.target)
            model = LogisticRegression(max_iter=3000).fit(_matrix(full, encoder), full.target)
        elif name == "boosting":
            patience = 10
            # Early stopping can only be measured on add-ons the first fit has seen.
            seen = np.isin(valid.target, fit.target)
            first = _boosting(max_trees, seed, early_stopping=True, n_iter_no_change=patience)
            first.fit(_matrix(fit, early), fit.target, X_val=_matrix(valid, early)[seen], y_val=valid.target[seen])
            trees = first.n_iter_ if first.n_iter_ == max_trees else max(1, first.n_iter_ - patience)
            model = _boosting(trees, seed, early_stopping=False).fit(_matrix(full, encoder), full.target)
            details["trees"] = int(trees)
        elif name in NETWORKS:
            first, details = fit_network(name, fit, valid, early, seed, max_epochs=max_epochs)
            model = refit_network(name, full, encoder, details["best_epoch"], seed)
        else:
            raise ValueError(f"Unknown model {name!r}")
        if name in NETWORKS:
            on_valid, on_test = predict_network(first, name, valid, early), predict_network(model, name, test, encoder)
        else:
            on_valid = _all_classes(first, _matrix(valid, early), size)
            on_test = _all_classes(model, _matrix(test, encoder), size)
    report = ranking_report(ranks(on_valid, valid.target, valid.allowed))
    return on_test, {"valid_mrr": report["mrr"], "valid_hit_3": report["hit_3"], **details}
