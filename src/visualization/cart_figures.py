"""Figures for the cart task, from outputs/cart: python -m src.visualization.cart_figures"""
import json

import numpy as np
import pandas as pd

from src.pipelines.cart import TASK_DIR, TEST_STARTS, quarter_days
from src.visualization.backtest_figures import BOOSTING, LOGISTIC, NETWORK, backtest_figure, hits_figure


def main() -> None:
    figures = TASK_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    served = json.loads((TASK_DIR / "report.json").read_text(encoding="utf-8"))["chosen_network"]
    other = "network_cart" if served == "network" else "network"
    names = {"network": "Embeddings, cart + customer", "network_cart": "Embeddings, cart only"}
    labels = {"popularity": "Best sellers", "also_bought": "Also bought together", "logistic": "Logistic regression",
              "boosting": "Gradient boosting", served: f"{names[served]} (served)", other: names[other]}
    colors = {"boosting": BOOSTING, "also_bought": LOGISTIC, served: NETWORK}
    results = pd.read_csv(TASK_DIR / "backtest.csv")
    backtest_figure(results, figures / "backtest.png",
                    ["popularity", "also_bought", "logistic", other, "boosting", served], labels, colors,
                    "Naming the hidden add-on: three test quarters (dots) and their mean (bar)",
                    panels=(("hit_3", "Hit rate with 3 suggestions"), ("mrr", "Mean reciprocal rank")))
    start, end = quarter_days(len(TEST_STARTS) - 1)
    hits_figure(np.load(TASK_DIR / "last_quarter_ranks.npz"), figures / "hits.png",
                ["popularity", "also_bought", "boosting", served], labels, colors,
                f"How many suggestions it takes: orders from {start:%Y-%m-%d} to {end:%Y-%m-%d}")
    print(f"Figures written to {figures}")


if __name__ == "__main__":
    main()
