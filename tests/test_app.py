import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT


def _open(task: str):
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    if task != "repurchase":
        app.segmented_control[0].set_value(task).run()
    assert not app.exception
    return app


def test_customers_are_ranked_and_the_filter_and_slider_change_the_list():
    app = _open("repurchase")
    assert app.metric[0].value == "1,848"  # a tenth of 18,484
    app.slider[0].set_value(1)
    app.multiselect[0].set_value(["Canada"]).run()
    assert not app.exception
    assert set(app.dataframe[0].value["country"]) == {"Canada"}
    assert int(app.metric[0].value) < 100


def test_every_product_at_risk_can_be_charted():
    app = _open("stockout")
    table = app.dataframe[0].value
    assert table["probability"].is_monotonic_decreasing and len(app.selectbox[0].options) == len(table)
    app.selectbox[0].set_value(int(table["ProductKey"].iloc[-1])).run()
    assert not app.exception


def test_cart_suggests_three_other_products_and_accepts_an_empty_cart():
    app = _open("cart")
    app.multiselect[0].set_value(["Touring Tire"]).run()
    assert not app.exception
    assert app.metric[0].value == "Touring Tire Tube"
    assert len({metric.value for metric in app.metric} - {"Touring Tire"}) == 3
    app.multiselect[0].set_value([]).run()
    assert not app.exception and app.info


@pytest.mark.parametrize("task", ["repurchase", "stockout", "cart"])
def test_evidence_lists_every_model(task):
    table = _open(task).dataframe[-1].value
    assert len(table) >= 5 and table["mean"].is_monotonic_decreasing
