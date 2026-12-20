import pandas as pd
import pytest

from src.features.repurchase import FEATURES, build_snapshot, build_snapshots


def _line(order, customer, day, product=1, amount=100.0, category="Bikes"):
    return {"SalesOrderNumber": order, "CustomerKey": customer, "OrderDate": pd.Timestamp(day), "ProductKey": product,
            "SalesAmount": amount, "Category": category,}


@pytest.fixture
def customers():
    return pd.DataFrame({
        "CustomerKey": [1, 2, 3], "BirthDate": pd.to_datetime(["1980-01-01"] * 3), "YearlyIncome": [50000.0] * 3,
        "TotalChildren": [0] * 3, "NumberChildrenAtHome": [0] * 3, "NumberCarsOwned": [1] * 3, "Gender": ["F"] * 3,
        "MaritalStatus": ["S"] * 3, "Education": ["Bachelors"] * 3, "Occupation": ["Clerical"] * 3,
        "HouseOwnerFlag": [1] * 3, "CommuteDistance": ["0-1 Miles"] * 3, "Country": ["France"] * 3,
    })


@pytest.fixture
def lines():
    return pd.DataFrame([
        _line("A", 1, "2013-01-01", amount=1000.0),
        _line("B", 1, "2013-03-01", product=2, amount=50.0, category="Accessories"),
        _line("C", 1, "2013-04-15", product=3, amount=20.0, category="Clothing"),   # in the label window
        _line("D", 2, "2013-02-01", amount=500.0),
        _line("E", 3, "2013-04-10", amount=300.0),                                   # first order after cutoff
    ])


def test_features_use_only_orders_before_the_cutoff(lines, customers):
    snapshot = build_snapshot(lines, customers, "2013-04-01", horizon_days=30).set_index("CustomerKey")
    assert list(snapshot.index) == [1, 2]  # customer 3 had not ordered yet
    one = snapshot.loc[1]
    assert one["orders"] == 2 and one["spend"] == 1050.0 and one["distinct_products"] == 2
    assert one["recency_days"] == 31 and one["tenure_days"] == 90 and one["mean_gap_days"] == 59
    assert one["share_clothing"] == 0 and one["share_accessories"] == pytest.approx(50 / 1050)
    assert one["last_order_value"] == 50.0
    # [cutoff - 90 days, cutoff) mirrors the label window: 2013-01-01 is exactly 90 days back, so it counts
    assert one["orders_90d"] == 2 and one["spend_90d"] == 1050.0


def test_label_is_an_order_inside_the_window(lines, customers):
    labels = build_snapshot(lines, customers, "2013-04-01", horizon_days=30).set_index("CustomerKey")["label"]
    assert labels.to_dict() == {1: 1, 2: 0}
    short = build_snapshot(lines, customers, "2013-04-01", horizon_days=14).set_index("CustomerKey")["label"]
    assert short.to_dict() == {1: 0, 2: 0}  # the 2013-04-15 order is outside a 14-day window


def test_future_orders_cannot_change_the_features(lines, customers):
    before = build_snapshot(lines, customers, "2013-04-01", horizon_days=30)[["CustomerKey", *FEATURES]]
    extra = pd.DataFrame([_line("F", 2, "2013-04-20", amount=9999.0), _line("G", 1, "2013-12-01", amount=1.0)])
    after = build_snapshot(pd.concat([lines, extra]), customers, "2013-04-01", horizon_days=30)
    pd.testing.assert_frame_equal(before, after[["CustomerKey", *FEATURES]])
    assert after.set_index("CustomerKey").loc[2, "label"] == 1


def test_a_window_past_the_data_is_refused(lines, customers):
    with pytest.raises(ValueError, match="goes past the last order"):
        build_snapshots(lines, customers, ["2013-04-01"], horizon_days=90)


def test_single_order_customer_has_no_gap(lines, customers):
    snapshot = build_snapshot(lines, customers, "2013-04-01", horizon_days=30).set_index("CustomerKey")
    assert pd.isna(snapshot.loc[2, "mean_gap_days"])
