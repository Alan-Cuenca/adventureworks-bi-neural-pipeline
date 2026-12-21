"""The two figures every backtested task publishes: scores per test cutoff, and a gains curve."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NETWORK, BOOSTING, LOGISTIC = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3, validated as a set
REFERENCE = "#8c8c8c"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=MUTED, length=0, labelsize=9)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


AUC_PANELS = (("roc_auc", "ROC AUC"), ("pr_auc", "PR AUC (average precision)"))


def backtest_figure(results, path, order, labels, colors, title, panels=AUC_PANELS):
    """Two metrics per model: one dot per test cutoff (seeds averaged) and a bar at the mean."""
    by_origin = results.groupby(["model", "test_cutoff"])[[metric for metric, _ in panels]].mean().reset_index()
    figure, axes = plt.subplots(1, 2, figsize=(9, 0.55 * len(order) + 0.9), sharey=True)
    for axis, (metric, heading) in zip(axes, panels):
        _style(axis)
        for row, name in enumerate(order):
            values = by_origin.loc[by_origin["model"] == name, metric]
            color = colors.get(name, REFERENCE)
            axis.scatter(values, [row] * len(values), s=36, color=color, alpha=0.45, edgecolor="white", linewidth=1.5,
                         zorder=3)
            axis.scatter([values.mean()], [row], s=110, marker="|", color=color, linewidth=2.5, zorder=4)
            axis.annotate(f"{values.mean():.3f}", (values.mean(), row), xytext=(0, 9), textcoords="offset points",
                          ha="center", fontsize=8.5, color=TEXT)
        axis.set_title(heading, loc="left", fontsize=10, color=TEXT)
        axis.set_ylim(-0.7, len(order) - 0.4)
    axes[0].set_yticks(range(len(order)), [labels[name] for name in order], color=TEXT, fontsize=9)
    if "base_rate" in results:
        base = results["base_rate"].mean()
        axes[1].axvline(base, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        axes[1].annotate(f"base rate {base:.0%}", (base, -0.6), xytext=(4, 0), textcoords="offset points", fontsize=8,
                         color=MUTED)
    figure.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def gains_figure(label, scores, path, shown, labels, colors, title, x_label, y_label, hit="positives"):
    """Share of positives reached when going down each model's ranking; the top 20% is marked."""
    label = np.asarray(label)
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    _style(axis)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.plot([0, 100], [0, 100], color=REFERENCE, linewidth=1, linestyle=(0, (3, 3)))
    axis.annotate("random order", (74, 62), color=MUTED, fontsize=8.5)
    lines = []
    for name in shown:
        order = np.argsort(-np.asarray(scores[name]), kind="stable")
        captured = np.concatenate([[0], np.cumsum(label[order])]) / label.sum() * 100
        (line,) = axis.plot(np.linspace(0, 100, len(captured)), captured, color=colors[name], linewidth=2)
        lines.append((captured[int(len(order) * 0.2)], name, line))
    lines.sort(key=lambda item: -item[0])
    axis.legend([line for _, _, line in lines],
                [f"{labels[name]}: {at_20:.0f}% of {hit} in the top 20%" for at_20, name, _ in lines],
                loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    axis.axvline(20, color=GRID, linewidth=1)
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 102)
    axis.set_xlabel(x_label, color=MUTED, fontsize=9)
    axis.set_ylabel(y_label, color=MUTED, fontsize=9)
    axis.set_title(title, loc="left", fontsize=10, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def hits_figure(ranks, path, shown, labels, colors, title, longest: int = 8, marked: int = 3):
    """Share of right answers found in the first k suggestions, for k from 1 to `longest`."""
    lengths = np.arange(1, longest + 1)
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    _style(axis)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    lines = []
    for name in shown:
        hits = np.array([(np.asarray(ranks[name]) <= length).mean() * 100 for length in lengths])
        (line,) = axis.plot(lengths, hits, color=colors.get(name, REFERENCE), linewidth=2, marker="o", markersize=5,
                            markeredgecolor="white")
        lines.append((hits[marked - 1], name, line))
    lines.sort(key=lambda item: -item[0])
    axis.legend([line for _, _, line in lines],
                [f"{labels[name]}: {hit:.0f}% with {marked} suggestions" for hit, name, _ in lines],
                loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    axis.set_xticks(lengths)
    axis.set_ylim(0, 102)
    axis.set_xlabel("Suggestions shown", color=MUTED, fontsize=9)
    axis.set_ylabel("Hidden add-on among them (%)", color=MUTED, fontsize=9)
    axis.set_title(title, loc="left", fontsize=10, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
