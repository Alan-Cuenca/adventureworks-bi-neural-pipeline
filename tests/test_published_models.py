"""The committed models must load and behave as their reports say."""
import pandas as pd
import pytest

from src.config import PROJECT_ROOT
from src.models.predict import load_predictor
from src.models.tasks import TASKS, load_training_frame

PUBLISHED = PROJECT_ROOT / "outputs" / "models"


@pytest.mark.parametrize("name", TASKS)
def test_published_model_scores_the_sample(name):
    predictor = load_predictor(name, PUBLISHED)
    frame = load_training_frame(TASKS[name])
    scored = predictor.predict(frame)
    assert len(scored) == len(frame)
    assert scored["probability"].between(0, 1).all()
    assert set(scored["prediction"]) == {0, 1}  # not a constant answer
    actual = (frame[TASKS[name].target] > predictor.report["threshold"]).astype(int)
    assert (scored["prediction"] == actual).mean() > 0.52


@pytest.mark.parametrize("name", TASKS)
def test_report_was_trained_on_the_full_data(name):
    report = load_predictor(name, PUBLISHED).report
    assert report["data_source"] == "full"
    assert report["network"]["roc_auc"] > 0.55


def test_unseen_category_and_empty_input():
    predictor = load_predictor("customers", PUBLISHED)
    row = load_training_frame(TASKS["customers"]).head(1)
    assert len(predictor.predict(row.assign(País="Ecuador"))) == 1
    with pytest.raises(ValueError, match="no rows"):
        predictor.predict(pd.DataFrame(columns=row.columns))
