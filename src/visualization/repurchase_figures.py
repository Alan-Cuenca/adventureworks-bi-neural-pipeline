"""Figures for the repurchase task, from outputs/repurchase: python -m src.visualization.repurchase_figures"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.pipelines.repurchase import TASK_DIR  # noqa: E402

LABELS = {"boosting": "Gradient boosting", "logistic": "Logistic regression", "recency": "Days since last order"}
COLORS = {"boosting": "#f47230", "logistic": "#00b894"}
NETWORK_COLOR = "#257de0"


def name_networks(served: str) -> None:
    """Label and color the network that validation chose; the other variant is a gray reference."""
    other = "network" if served == "network_plain" else "network_plain"
    LABELS[served] = "Neural network (served)"
    LABELS[other] = "Same network, binned inputs" if other == "network" else "Same network, plain inputs"
    COLORS[served] = NETWORK_COLOR
REFERENCE = "#8c8c8c"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=MUTED, length=0, labelsize=9)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def backtest_figure(results: pd.DataFrame, path, served: str):
    other = "network" if served == "network_plain" else "network_plain"
    order = ["recency", "logistic", other, "boosting", served]
    by_origin = results.groupby(["model", "test_cutoff"])[["roc_auc", "pr_auc"]].mean().reset_index()
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for axis, metric, title in zip(axes, ["roc_auc", "pr_auc"], ["ROC AUC", "PR AUC (average precision)"]):
        _style(axis)
        for row, name in enumerate(order):
            values = by_origin.loc[by_origin["model"] == name, metric]
            color = COLORS.get(name, REFERENCE)
            axis.scatter(values, [row] * len(values), s=36, color=color, alpha=0.45, edgecolor="white", linewidth=1.5,
                         zorder=3)
            axis.scatter([values.mean()], [row], s=110, marker="|", color=color, linewidth=2.5, zorder=4)
            axis.annotate(f"{values.mean():.3f}", (values.mean(), row), xytext=(0, 9), textcoords="offset points",
                          ha="center", fontsize=8.5, color=TEXT)
        axis.set_title(title, loc="left", fontsize=10, color=TEXT)
        axis.set_ylim(-0.7, len(order) - 0.4)
    axes[0].set_yticks(range(len(order)), [LABELS[name] for name in order], color=TEXT, fontsize=9)
    base = results["base_rate"].mean()
    axes[1].axvline(base, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    axes[1].annotate(f"base rate {base:.0%}", (base, -0.6), xytext=(4, 0), textcoords="offset points", fontsize=8,
                     color=MUTED)
    figure.suptitle("Repurchase within 90 days: three backtest cutoffs (dots) and their mean (bar)", x=0.01,
                    ha="left", fontsize=11, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def gains_figure(scores, path, network: str):
    labels = scores["label"]
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    _style(axis)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.plot([0, 100], [0, 100], color=REFERENCE, linewidth=1, linestyle=(0, (3, 3)))
    axis.annotate("random order", (74, 62), color=MUTED, fontsize=8.5)
    ends = []
    shown = ["logistic", "boosting", network]
    for name in shown:
        order = np.argsort(-scores[name], kind="stable")
        captured = np.concatenate([[0], np.cumsum(labels[order])]) / labels.sum() * 100
        contacted = np.linspace(0, 100, len(captured))
        axis.plot(contacted, captured, color=COLORS[name], linewidth=2)
        at_20 = captured[int(len(order) * 0.2)]
        ends.append((name, at_20))
    handles = {name: line for name, line in zip(shown, axis.get_lines()[1:])}
    ranked = sorted(ends, key=lambda item: -item[1])
    axis.legend([handles[name] for name, _ in ranked],
                [f"{LABELS[name]}: {at_20:.0f}% of buyers in the top 20%" for name, at_20 in ranked],
                loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    axis.axvline(20, color=GRID, linewidth=1)
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 102)
    axis.set_xlabel("Customers contacted, highest score first (%)", color=MUTED, fontsize=9)
    axis.set_ylabel("Repurchasers reached (%)", color=MUTED, fontsize=9)
    axis.set_title(f"Who to contact: customers on {scores['cutoff']}, top 20% marked", loc="left", fontsize=10,
                   color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    import json

    figures = TASK_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    served = json.loads((TASK_DIR / "report.json").read_text(encoding="utf-8"))["chosen_network"]
    name_networks(served)
    results = pd.read_csv(TASK_DIR / "backtest.csv")
    backtest_figure(results, figures / "backtest.png", served)
    stored = np.load(TASK_DIR / "last_cutoff_scores.npz")
    scores = {name: stored[name] for name in stored.files}
    scores["cutoff"] = results["test_cutoff"].max()
    gains_figure(scores, figures / "gains.png", served)
    print(f"Figures written to {figures}")


if __name__ == "__main__":
    main()
