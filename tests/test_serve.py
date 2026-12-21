"""The published networks must load, score every row and agree with what they were trained for."""
import numpy as np
import pandas as pd
import pytest

from src.config import SAMPLE_EXTRACTS_DIR
from src.models import serve


def _tables(*names):
    return serve.read_tables(names, SAMPLE_EXTRACTS_DIR)


def test_every_customer_gets_a_chance():
    tables = _tables("internet_sales", "products", "customers")
    ranking = serve.rank_customers(tables)
    assert ranking["CustomerKey"].is_unique and len(ranking) == tables["internet_sales"]["CustomerKey"].nunique()
    assert ranking["probability"].between(0, 1).all() and ranking["probability"].nunique() > 100
    assert ranking["probability"].is_monotonic_decreasing


def test_gender_marital_status_and_age_do_not_reach_the_repurchase_network():
    tables = _tables("internet_sales", "products", "customers")
    before = serve.rank_customers(tables)
    changed = tables["customers"].assign(Gender="M", MaritalStatus="S", BirthDate=pd.Timestamp("1950-01-01"))
    assert before.equals(serve.rank_customers({**tables, "customers": changed}))
    assert not {"gender", "marital_status", "age_years"} & set(serve.load("repurchase").metadata["features"])


def test_products_at_risk_have_stock_and_a_28_day_history():
    ranking, history = serve.rank_products(
        _tables("inventory_daily", "internet_sales", "reseller_sales", "products"))
    assert len(ranking) and (ranking["balance"] > 0).all()
    assert ranking["probability"].between(0, 1).all()
    shown = history[history["ProductKey"].isin(ranking["ProductKey"])]
    assert (shown.groupby("ProductKey").size() == 28).all()
    last = shown[shown["MovementDate"] == serve.LAST_SALE].set_index("ProductKey")["balance"]
    assert (last.loc[ranking["ProductKey"]].to_numpy() == ranking["balance"].to_numpy()).all()


def test_suggestions_make_sense_and_never_repeat_the_cart():
    assert serve.suggest(["Touring Tire"])["product"][0] == "Touring Tire Tube"
    assert serve.suggest(["Mountain Bottle Cage"])["product"][0] == "Water Bottle"
    everything = serve.suggest(["Water Bottle", "Sport-100"], count=100)
    assert not {"Water Bottle", "Sport-100"} & set(everything["product"])
    assert np.isclose(everything["probability"].sum(), 1)
    assert not everything["product"].str.contains("Mountain-|Road-|Touring-").any()


def test_cart_order_does_not_matter():
    first, second = (serve.suggest(cart) for cart in (["Road-750", "Water Bottle"], ["Water Bottle", "Road-750"]))
    assert first.equals(second)


@pytest.mark.parametrize("cart", [[], ["Something else"]])
def test_unusable_carts_are_explained(cart):
    with pytest.raises(ValueError, match="empty|Unknown"):
        serve.suggest(cart)


@pytest.mark.parametrize("task", ["repurchase", "stockout", "cart"])
def test_the_served_network_is_the_one_validation_chose(task):
    import json

    from src.config import PROJECT_ROOT

    report = json.loads((PROJECT_ROOT / "outputs" / task / "report.json").read_text(encoding="utf-8"))
    metadata = serve.load(task).metadata
    assert report["data_source"] == "full"
    assert metadata.get("variant", metadata.get("model")) == report["chosen_network"]
