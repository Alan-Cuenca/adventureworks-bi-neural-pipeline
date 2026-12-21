import numpy as np
import pandas as pd
import pytest

from src.evaluation.ranking import paired_hit_difference, ranking_report, ranks
from src.features.cart import build_examples, model_lines
from src.models.cart_models import also_bought, item_ids, popularity
from src.pipelines.cart import TEST_STARTS, periods, quarter_days


@pytest.fixture
def customers():
    return pd.DataFrame({
        "CustomerKey": [1, 2], "BirthDate": pd.to_datetime(["1980-01-01"] * 2), "YearlyIncome": [50000.0] * 2,
        "TotalChildren": [0] * 2, "NumberChildrenAtHome": [0] * 2, "NumberCarsOwned": [1] * 2, "Gender": ["F"] * 2,
        "MaritalStatus": ["S"] * 2, "Education": ["Bachelors"] * 2, "Occupation": ["Clerical"] * 2,
        "HouseOwnerFlag": [1] * 2, "CommuteDistance": ["0-1 Miles"] * 2, "Country": ["France"] * 2,
    })


@pytest.fixture
def lines():
    products = pd.DataFrame({"ProductKey": [1, 2, 3, 4, 5], "ModelName": ["Bike", "Bottle", "Cage", "Cap", "Cap"],
                             "Category": ["Bikes", "Accessories", "Accessories", "Clothing", "Clothing"]})
    sales = pd.DataFrame([("A", 1, "2013-01-05", 1), ("B", 1, "2013-02-01", 2), ("B", 1, "2013-02-01", 3),
                          ("C", 1, "2013-02-01", 4), ("D", 2, "2013-02-03", 1), ("D", 2, "2013-02-03", 2),
                          ("D", 2, "2013-02-03", 4), ("D", 2, "2013-02-03", 5)],
                         columns=["SalesOrderNumber", "CustomerKey", "OrderDate", "ProductKey"])
    return model_lines(sales.assign(OrderDate=pd.to_datetime(sales["OrderDate"])), products)


def _names(examples, row):
    return {name for name, flag in zip(examples.items, row) if flag}


def test_each_add_on_is_hidden_once_and_never_shown(lines, customers):
    examples = build_examples(lines, customers, "2013-01-01", "2013-12-31")
    answers = [(order, examples.add_ons[target]) for order, target in
               zip(examples.table["SalesOrderNumber"], examples.target)]
    # Order A and C have one item. The bike in D is never an answer; its two caps are one model.
    assert sorted(answers) == [("B", "Bottle"), ("B", "Cage"), ("D", "Bottle"), ("D", "Cap")]
    assert examples.allowed[np.arange(len(examples.target)), examples.target].all()
    carts = {answer: _names(examples, cart) for answer, cart in zip(answers, examples.cart)}
    assert carts[("D", "Cap")] == {"Bike", "Bottle"} and carts[("B", "Cage")] == {"Bottle"}


def test_history_holds_earlier_days_only(lines, customers):
    examples = build_examples(lines, customers, "2013-01-01", "2013-12-31")
    order_b = (examples.table["SalesOrderNumber"] == "B").to_numpy()
    assert all(_names(examples, row) == {"Bike"} for row in examples.history[order_b])  # not order C, same day
    assert examples.history[~order_b].sum() == 0


def test_later_orders_cannot_change_an_example(lines, customers):
    before = build_examples(lines, customers, "2013-01-01", "2013-02-03")
    extra = lines[lines["SalesOrderNumber"] == "B"].assign(SalesOrderNumber="Z", OrderDate=pd.Timestamp("2013-03-01"))
    after = build_examples(pd.concat([lines, extra]), customers, "2013-01-01", "2013-02-03")
    pd.testing.assert_frame_equal(before.table, after.table)
    np.testing.assert_array_equal(before.cart, after.cart)
    np.testing.assert_array_equal(before.history, after.history)


def test_rules_count_each_training_order_once(lines, customers):
    examples = build_examples(lines, customers, "2013-01-01", "2013-12-31")
    np.testing.assert_allclose(popularity(examples), np.array([2 + 1, 1 + 1, 1 + 1]) / (4 + 3))
    scores = also_bought(examples, examples, smoothing=0.0)
    row = [_names(examples, cart) for cart in examples.cart].index({"Bottle"})
    # Bottle is in orders B and D: one of the two also has a cage, one a cap.
    assert scores[row, examples.add_ons.index("Cage")] == 0.5 and scores[row, examples.add_ons.index("Cap")] == 0.5


def test_ids_mark_an_empty_history():
    assert item_ids(np.array([[0, 0, 0], [1, 0, 1]]), 3).tolist() == [[1, 0, 0], [2, 4, 0]]


def test_rank_skips_the_cart_and_ties_count_against():
    scores, target = np.array([[9.0, 2.0, 1.0], [1.0, 1.0, 1.0]]), np.array([1, 0])
    allowed = np.array([[False, True, True], [True, True, True]])
    assert ranks(scores, target, allowed).tolist() == [1, 3]
    assert ranking_report([1, 3]) == {"rows": 2, "hit_1": 0.5, "hit_3": 1.0, "mrr": pytest.approx(2 / 3)}
    with pytest.raises(ValueError):
        ranks(scores, np.array([0, 0]), allowed)


def test_paired_difference_keeps_its_sign():
    result = paired_hit_difference([1] * 50, [1] * 25 + [9] * 25, groups=np.arange(50), resamples=200)
    assert result["difference"] == 0.5 and 0 < result["ci95"][0] < 0.5 < result["ci95"][1]


def test_training_orders_come_before_validation_and_test():
    for position, start in enumerate(TEST_STARTS):
        (_, fit_end), (valid_start, valid_end), (_, train_end) = periods(start)
        assert fit_end < valid_start <= valid_end == train_end < start
        first, last = quarter_days(position)
        assert first == start and (position + 1 == len(TEST_STARTS) or last < TEST_STARTS[position + 1])
