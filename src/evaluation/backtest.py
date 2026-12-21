"""Shared pieces of the backtests."""
import pandas as pd

METRICS = ["valid_roc_auc", "roc_auc", "pr_auc", "brier", "lift_top10"]


def summarise(results: pd.DataFrame, models, metrics=METRICS, seed_metric: str = "roc_auc") -> dict:
    """Per model: mean, min and max over test cutoffs (seeds averaged first), and the spread across seeds."""
    by_origin = results.groupby(["model", "test_cutoff"])[list(metrics)].mean()
    summary = {}
    for name in models:
        frame = by_origin.loc[name]
        summary[name] = {metric: {"mean": float(frame[metric].mean()), "min": float(frame[metric].min()),
                                  "max": float(frame[metric].max())} for metric in metrics}
        seeds = results[results["model"] == name].groupby("seed")[seed_metric].mean()
        summary[name][f"{seed_metric}_seed_sd"] = float(seeds.std(ddof=0)) if len(seeds) > 1 else 0.0
    return summary
