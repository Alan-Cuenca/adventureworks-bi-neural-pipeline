"""Metrics for suggesting a few items out of many, with one right answer per row."""
import numpy as np


def ranks(scores, target, allowed) -> np.ndarray:
    """Position of the right answer (1 = first) among the allowed items. Ties count against the model."""
    scores = np.where(allowed, scores, -np.inf)
    own = scores[np.arange(len(target)), target]
    if not np.isfinite(own).all():
        raise ValueError("Some right answers are not among the allowed items, or have no finite score")
    return (scores >= own[:, None]).sum(axis=1)


def ranking_report(rank) -> dict:
    rank = np.asarray(rank)
    return {"rows": int(len(rank)), "hit_1": float((rank <= 1).mean()), "hit_3": float((rank <= 3).mean()),
            "mrr": float((1 / rank).mean())}


def paired_hit_difference(rank_a, rank_b, groups, top: int = 3, resamples: int = 1000, seed: int = 0) -> dict:
    """Hit rate of A minus B, with a 95% interval from resampling whole groups (customers)."""
    gain = (np.asarray(rank_a) <= top).astype(float) - (np.asarray(rank_b) <= top)
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    total, size = np.bincount(codes, weights=gain), np.bincount(codes)
    draws = np.random.default_rng(seed).integers(0, len(size), (resamples, len(size)))
    low, high = np.percentile(total[draws].sum(axis=1) / size[draws].sum(axis=1), [2.5, 97.5])
    return {"difference": float(gain.mean()), "ci95": [float(low), float(high)]}
