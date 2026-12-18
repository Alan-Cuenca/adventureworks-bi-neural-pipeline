"""Neural network and feature preprocessing."""
from keras import Input, Sequential
from keras.layers import Dense, Dropout
from keras.metrics import AUC
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models.tasks import Task


def build_preprocessor(task: Task) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), list(task.numeric)),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(task.categorical)),
        ]
    )


def build_model(input_dim: int) -> Sequential:
    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=[AUC(name="auc")])
    return model
