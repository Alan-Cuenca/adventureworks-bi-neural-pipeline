import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import classification_report, paired_auc_difference, top_share_precision
from src.features.repurchase import HORIZON_DAYS
from src.models.repurchase_models import fit_and_score
from src.pipelines.repurchase import CUTOFFS, TEST_CUTOFFS, training_cutoffs, validation_split


def test_training_outcomes_are_known_before_each_test_cutoff():
    for test_cutoff in TEST_CUTOFFS:
        cutoffs = training_cutoffs(test_cutoff)
        assert len(cutoffs) >= 5 and test_cutoff not in cutoffs
        assert (cutoffs + pd.Timedelta(days=HORIZON_DAYS) <= test_cutoff).all()
    assert TEST_CUTOFFS[-1] == CUTOFFS[-1]


def test_validation_is_later_than_the_first_fit_and_its_outcomes():
    for test_cutoff in [*TEST_CUTOFFS, CUTOFFS[-1] + pd.Timedelta(days=HORIZON_DAYS)]:
        cutoffs = training_cutoffs(test_cutoff)
        fit_cutoffs, valid_cutoff = validation_split(cutoffs)
        assert valid_cutoff == cutoffs.max() and len(fit_cutoffs) >= 1
        assert (fit_cutoffs + pd.Timedelta(days=HORIZON_DAYS) <= valid_cutoff).all()


def test_top_share_precision_counts_the_highest_scores():
    labels = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    assert top_share_precision(labels, np.arange(10), share=0.1) == 1.0
    assert top_share_precision(labels, -np.arange(10), share=0.2) == 0.5


def test_report_of_a_perfect_ranking():
    report = classification_report([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert report["roc_auc"] == 1.0 and report["pr_auc"] == 1.0 and report["base_rate"] == 0.5
    assert report["brier"] == pytest.approx((0.01 + 0.04 + 0.04 + 0.01) / 4)


def test_paired_difference_of_a_model_with_itself_is_zero():
    rng = np.random.default_rng(0)
    labels, score = rng.integers(0, 2, 300), rng.random(300)
    result = paired_auc_difference(labels, score, score, resamples=50)
    assert result["difference"] == 0 and result["ci95"] == [0.0, 0.0]


def test_recency_rule_reads_its_direction_from_training():
    train = pd.DataFrame({"recency_days": [10, 20, 400, 500], "label": [0, 0, 1, 1]})
    test = pd.DataFrame({"recency_days": [15.0, 450.0]})
    score, details = fit_and_score("recency", train, train, train, test, seed=0)
    assert details["older_is_likelier"] and score[1] > score[0] and details["valid_auc"] == 1.0
    flipped = train.assign(label=[1, 1, 0, 0])
    score, details = fit_and_score("recency", flipped, flipped, flipped, test, seed=0)
    assert not details["older_is_likelier"] and score[0] > score[1]
