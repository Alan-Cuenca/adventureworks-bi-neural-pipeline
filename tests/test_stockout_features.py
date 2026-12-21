import numpy as np
import pandas as pd
import pytest

from src.features.stockout import FEATURES, HORIZON, WINDOW, build_examples, daily_panel


def _inventory(days=60, products=(1, 2)):
    dates = pd.date_range("2013-01-01", periods=days)
    rows = []
    for product in products:
        balance = 10
        for day, date in enumerate(dates):
            out = 3 if day % 5 == 0 else 1
            units_in = 4 if day % 5 == 1 else 1
            balance += units_in - out
            rows.append({"ProductKey": product, "MovementDate": date, "UnitCost": 1.0, "UnitsIn": units_in,
                         "UnitsOut": out, "UnitsBalance": balance})
    return pd.DataFrame(rows)


@pytest.fixture
def parts():
    inventory = _inventory()
    online = inventory.rename(columns={"MovementDate": "OrderDate", "UnitsOut": "OrderQuantity"})[
        ["ProductKey", "OrderDate", "OrderQuantity"]]
    reseller = online.iloc[:0]
    products = pd.DataFrame({"ProductKey": [1, 2], "Category": ["Bikes", "Clothing"], "ListPrice": [100.0, 10.0],
                             "SafetyStockLevel": [4, 4], "ReorderPoint": [3, 3]})
    return inventory, online, reseller, products


def _examples(inventory, online, reseller, products):
    return build_examples(daily_panel(inventory, online, reseller), products, "2013-01-01", "2013-12-31")


def test_sequences_end_on_the_example_day(parts):
    inventory, online, reseller, products = parts
    table, sequences = _examples(*parts)
    assert sequences.shape == (len(table), WINDOW, 7)
    first = table.iloc[0]
    assert first["day"] == pd.Timestamp("2013-01-01") + pd.Timedelta(days=WINDOW - 1)
    balance = inventory.query("ProductKey == @first.ProductKey and MovementDate == @first.day")["UnitsBalance"].item()
    assert sequences[0, -1, 2] == pytest.approx(np.log1p(balance))


def test_label_looks_at_the_next_seven_days(parts):
    inventory, online, reseller, products = parts
    day = pd.Timestamp("2013-02-05")
    dip = (inventory["ProductKey"] == 1) & (inventory["MovementDate"] == day + pd.Timedelta(days=HORIZON))
    inventory.loc[dip, "UnitsBalance"] = 0
    table, _ = _examples(inventory, online, reseller, products)
    labels = table[table["ProductKey"] == 1].set_index("day")["label"]
    assert labels[day] == 1 and labels[day - pd.Timedelta(days=1)] == 0
    assert labels[day + pd.Timedelta(days=1)] == 1


def test_future_days_cannot_change_the_inputs(parts):
    inventory, online, reseller, products = parts
    before, sequences_before = _examples(inventory, online, reseller, products)
    changed = inventory.copy()
    later = changed["MovementDate"] > pd.Timestamp("2013-02-10")
    changed.loc[later, ["UnitsOut", "UnitsBalance"]] = [500, -400]
    after, sequences_after = _examples(changed, online, reseller, products)
    keep = before["day"] <= pd.Timestamp("2013-02-10")
    keep_after = after["day"] <= pd.Timestamp("2013-02-10")
    pd.testing.assert_frame_equal(before.loc[keep, ["ProductKey", "day", *FEATURES]].reset_index(drop=True),
                                  after.loc[keep_after, ["ProductKey", "day", *FEATURES]].reset_index(drop=True))
    np.testing.assert_array_equal(sequences_before[keep.to_numpy()], sequences_after[keep_after.to_numpy()])


def test_days_out_of_stock_or_without_a_full_label_window_are_left_out(parts):
    inventory, online, reseller, products = parts
    inventory.loc[(inventory["ProductKey"] == 2) & (inventory["MovementDate"] == "2013-02-01"), "UnitsBalance"] = -1
    table, _ = _examples(inventory, online, reseller, products)
    assert pd.Timestamp("2013-02-01") not in set(table.loc[table["ProductKey"] == 2, "day"])
    assert table["day"].max() == inventory["MovementDate"].max() - pd.Timedelta(days=HORIZON)
