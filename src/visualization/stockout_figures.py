"""Figures for the stockout task, from outputs/stockout: python -m src.visualization.stockout_figures"""
import json

import numpy as np
import pandas as pd

from src.pipelines.stockout import TASK_DIR, quarter_days, TEST_STARTS
from src.visualization.backtest_figures import BOOSTING, LOGISTIC, NETWORK, backtest_figure, gains_figure


def main() -> None:
    figures = TASK_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    served = json.loads((TASK_DIR / "report.json").read_text(encoding="utf-8"))["chosen_network"]
    other = "mlp" if served == "lstm" else "lstm"
    names = {"lstm": "LSTM over the 28 days", "mlp": "Dense network on summaries"}
    labels = {"cover": "Days of cover", "logistic": "Logistic regression", "boosting": "Gradient boosting",
              served: f"{names[served]} (served)", other: names[other]}
    colors = {"boosting": BOOSTING, "logistic": LOGISTIC, served: NETWORK}
    results = pd.read_csv(TASK_DIR / "backtest.csv")
    backtest_figure(results, figures / "backtest.png", ["cover", "logistic", other, "boosting", served], labels,
                    colors, "Stockout within 7 days: three test quarters (dots) and their mean (bar)")
    stored = np.load(TASK_DIR / "last_cutoff_scores.npz")
    start, end = quarter_days(len(TEST_STARTS) - 1)
    gains_figure(stored["label"], stored, figures / "gains.png", ["logistic", "boosting", served], labels, colors,
                 f"Which products to check: {start:%Y-%m-%d} to {end:%Y-%m-%d}, top 20% marked",
                 "Product-days reviewed, highest score first (%)", "Coming stockouts caught (%)", hit="stockouts")
    print(f"Figures written to {figures}")


if __name__ == "__main__":
    main()
