"""Metrics for ranking customers by their chance of buying again."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def top_share_precision(y_true, score, share: float = 0.10) -> float:
    """Share of buyers among the `share` of customers with the highest score (a campaign's hit rate)."""
    y_true, score = np.asarray(y_true), np.asarray(score)
    count = max(1, int(round(len(score) * share)))
    order = np.argsort(-score, kind="stable")[:count]
    return float(y_true[order].mean())


def classification_report(y_true, probability) -> dict:
    y_true, probability = np.asarray(y_true), np.asarray(probability, dtype=float)
    base_rate = float(y_true.mean())
    precision = top_share_precision(y_true, probability)
    return {
        "rows": int(len(y_true)),
        "base_rate": base_rate,
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "brier": float(brier_score_loss(y_true, np.clip(probability, 0, 1))),
        "precision_top10": precision,
        "lift_top10": precision / base_rate if base_rate else float("nan"),
    }


def paired_auc_difference(y_true, score_a, score_b, resamples: int = 1000, seed: int = 0, groups=None) -> dict:
    """ROC AUC of A minus B, with a 95% interval from resampling rows, the same rows for both.

    With `groups`, whole groups are resampled (a cluster bootstrap), for rows that are not independent,
    such as many days of the same product.
    """
    y_true, score_a, score_b = (np.asarray(values) for values in (y_true, score_a, score_b))
    rng = np.random.default_rng(seed)
    if groups is not None:
        _, codes = np.unique(np.asarray(groups), return_inverse=True)
        members = [np.flatnonzero(codes == code) for code in range(codes.max() + 1)]
    differences = []
    for _ in range(resamples):
        if groups is None:
            rows = rng.integers(0, len(y_true), len(y_true))
        else:
            rows = np.concatenate([members[group] for group in rng.integers(0, len(members), len(members))])
        if y_true[rows].min() == y_true[rows].max():
            continue
        differences.append(roc_auc_score(y_true[rows], score_a[rows]) - roc_auc_score(y_true[rows], score_b[rows]))
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "difference": float(roc_auc_score(y_true, score_a) - roc_auc_score(y_true, score_b)),
        "ci95": [float(low), float(high)],
    }
