"""Figures for the repurchase task, from outputs/repurchase: python -m src.visualization.repurchase_figures"""
import json

import numpy as np
import pandas as pd

from src.pipelines.repurchase import TASK_DIR
from src.visualization.backtest_figures import BOOSTING, LOGISTIC, NETWORK, backtest_figure, gains_figure


def main() -> None:
    figures = TASK_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    served = json.loads((TASK_DIR / "report.json").read_text(encoding="utf-8"))["chosen_network"]
    other = "network" if served == "network_plain" else "network_plain"
    labels = {"boosting": "Gradient boosting", "logistic": "Logistic regression", "recency": "Days since last order",
              served: "Neural network (served)",
              other: "Same network, binned inputs" if other == "network" else "Same network, plain inputs"}
    colors = {"boosting": BOOSTING, "logistic": LOGISTIC, served: NETWORK}
    results = pd.read_csv(TASK_DIR / "backtest.csv")
    backtest_figure(results, figures / "backtest.png", ["recency", "logistic", other, "boosting", served], labels,
                    colors, "Repurchase within 90 days: three backtest cutoffs (dots) and their mean (bar)")
    stored = np.load(TASK_DIR / "last_cutoff_scores.npz")
    gains_figure(stored["label"], stored, figures / "gains.png", ["logistic", "boosting", served], labels, colors,
                 f"Who to contact: customers on {results['test_cutoff'].max()}, top 20% marked",
                 "Customers contacted, highest score first (%)", "Repurchasers reached (%)", hit="buyers")
    print(f"Figures written to {figures}")


if __name__ == "__main__":
    main()
