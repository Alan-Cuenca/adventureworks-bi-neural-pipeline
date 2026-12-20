import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import classification_report, paired_auc_difference, top_share_precision
from src.features.repurchase import HORIZON_DAYS
from src.models.repurchase_models import fit_and_score
from src.pipelines.repurchase import CUTOFFS, TEST_CUTOFFS, split_by_customer, training_cutoffs


def test_training_outcomes_are_known_before_each_test_cutoff():
    for test_cutoff in TEST_CUTOFFS:
        cutoffs = training_cutoffs(test_cutoff)
        assert len(cutoffs) >= 5 and test_cutoff not in cutoffs
        assert (cutoffs + pd.Timedelta(days=HORIZON_DAYS) <= test_cutoff).all()
    assert TEST_CUTOFFS[-1] == CUTOFFS[-1]


def test_validation_customers_are_not_in_training():
    frame = pd.DataFrame({"CustomerKey": np.repeat(np.arange(100), 3), "label": 0})
    train, valid = split_by_customer(frame, seed=0)
    assert set(train["CustomerKey"]).isdisjoint(valid["CustomerKey"])
    assert len(valid) == pytest.approx(0.2 * len(frame), abs=3)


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
    score, details = fit_and_score("recency", train, None, test, seed=0)
    assert details["older_is_likelier"] and score[1] > score[0]
    score, details = fit_and_score("recency", train.assign(label=[1, 1, 0, 0]), None, test, seed=0)
    assert not details["older_is_likelier"] and score[0] > score[1]
