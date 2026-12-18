"""Score new rows with a saved model.

python -m src.models.predict customers new_customers.csv -o scored.csv
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import keras
import pandas as pd

from src.config import PUBLISHED_MODELS_DIR
from src.models.tasks import TASKS, Task, prepare_features


@dataclass(frozen=True)
class Predictor:
    task: Task
    network: Any
    preprocessor: Any
    report: dict

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the input rows plus `probability` and `prediction` (1 = above the median)."""
        if frame.empty:
            raise ValueError("The input has no rows")
        x = self.preprocessor.transform(prepare_features(frame, self.task)).astype("float32")
        scored = frame.copy()
        scored["probability"] = self.network.predict(x, verbose=0).ravel().round(4)
        scored["prediction"] = (scored["probability"] > 0.5).astype(int)
        return scored


def load_predictor(name: str, models_dir: Path = PUBLISHED_MODELS_DIR) -> Predictor:
    directory = models_dir / name
    return Predictor(
        task=TASKS[name],
        network=keras.models.load_model(directory / "model.keras", compile=False),
        preprocessor=joblib.load(directory / "preprocessor.joblib"),
        report=json.loads((directory / "report.json").read_text(encoding="utf-8")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    scored = load_predictor(args.task).predict(pd.read_csv(args.input))
    scored.to_csv(args.output, index=False)
    print(f"{len(scored)} rows written to {args.output}")


if __name__ == "__main__":
    main()
