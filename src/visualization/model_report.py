"""Draw the evaluation figures from the saved reports."""
import json

import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, MODELS_DIR
from src.models.tasks import TASKS

NETWORK, BASELINE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(AXIS)
    axis.tick_params(colors=MUTED, length=0)
    axis.set_axisbelow(True)


def plot_auc(reports: dict) -> None:
    names = list(reports)[::-1]
    figure, axis = plt.subplots(figsize=(9, 4.6))
    for offset, kind, color, label in ((0.14, "network", NETWORK, "Neural network"),
                                       (-0.14, "baseline", BASELINE, "Logistic regression")):
        scores = [reports[name]["cv_roc_auc"][kind] for name in names]
        rows = [index + offset for index in range(len(names))]
        axis.errorbar([s["mean"] for s in scores], rows, xerr=[s["std"] for s in scores],
                      fmt="o", markersize=9, linewidth=2, color=color, label=label)
        for score, row in zip(scores, rows):
            axis.annotate(f"{score['mean']:.2f}", (score["mean"], row), xytext=(0, 8 if offset > 0 else -17),
                          textcoords="offset points", ha="center", fontsize=9, color=INK)
    axis.axvline(0.5, color=AXIS, linewidth=1)
    axis.text(0.503, len(names) - 0.55, "chance", color=MUTED, fontsize=9)
    axis.set_yticks(range(len(names)), [TASKS[name].title for name in names], color=INK)
    axis.set(xlim=(0.48, 1.03), ylim=(-0.5, len(names) - 0.4))
    axis.set_xlabel("ROC AUC, mean and standard deviation across folds", color=MUTED)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    _style(axis)
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    figure.savefig(FIGURES_DIR / "model_auc.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_roc(reports: dict) -> None:
    figure, axes = plt.subplots(1, len(reports), figsize=(3.4 * len(reports), 3.8), sharey=True, squeeze=False)
    for axis, (name, report) in zip(axes[0], reports.items()):
        axis.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
        for kind, color, label in (("baseline", BASELINE, "Logistic regression"),
                                   ("network", NETWORK, "Neural network")):
            axis.plot(*zip(*report[kind]["roc_curve"]), color=color, linewidth=2, label=label)
        axis.set_title(TASKS[name].title, fontsize=11, color=INK)
        axis.set_xlabel("False positive rate", color=MUTED)
        axis.set_aspect("equal")
        axis.grid(color=GRID, linewidth=0.8)
        _style(axis)
    axes[0][0].set_ylabel("True positive rate", color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2, frameon=False)
    figure.savefig(FIGURES_DIR / "model_roc.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    reports = {name: json.loads((MODELS_DIR / name / "report.json").read_text(encoding="utf-8")) for name in TASKS}
    plot_auc(reports)
    plot_roc(reports)
    print(f"Evaluation figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
