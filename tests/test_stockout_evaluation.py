import numpy as np
import pandas as pd

from src.evaluation.metrics import paired_auc_difference
from src.features.stockout import HORIZON
from src.pipelines.stockout import LAST_DAY, TEST_STARTS, periods, quarter_days


def test_training_and_validation_outcomes_end_before_what_follows():
    for position, test_start in enumerate(TEST_STARTS):
        (_, fit_end), (valid_start, valid_end), (_, train_end) = periods(test_start)
        assert train_end + pd.Timedelta(days=HORIZON) < test_start      # labels of training days end before T
        assert valid_end == train_end
        assert fit_end + pd.Timedelta(days=HORIZON) < valid_start       # labels of the first fit end before validation
        start, end = quarter_days(position)
        assert start == test_start and end < (TEST_STARTS[position + 1] if position + 1 < len(TEST_STARTS) else LAST_DAY
                                              + pd.Timedelta(days=1))


def test_test_quarters_do_not_overlap():
    spans = [quarter_days(position) for position in range(len(TEST_STARTS))]
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert end < start


def test_cluster_bootstrap_resamples_whole_groups():
    rng = np.random.default_rng(1)
    labels, a, b = rng.integers(0, 2, 400), rng.random(400), rng.random(400)
    groups = np.repeat(np.arange(20), 20)
    plain = paired_auc_difference(labels, a, b, resamples=200)
    clustered = paired_auc_difference(labels, a, b, resamples=200, groups=groups)
    assert plain["difference"] == clustered["difference"]
    low, high = clustered["ci95"]
    assert low < clustered["difference"] < high
