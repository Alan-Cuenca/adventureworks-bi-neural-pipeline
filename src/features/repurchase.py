"""Customer snapshots for the repurchase task.

A snapshot describes every customer who has ordered before a cutoff date, using only orders
placed before that date, and labels whether the customer orders again within the horizon.
Nothing on or after the cutoff can reach the features: `build_snapshot` filters the orders
first, and tests/test_repurchase_features.py checks it.
"""
import numpy as np
import pandas as pd

HORIZON_DAYS = 90
CATEGORIES = ("Bikes", "Accessories", "Clothing")

NUMERIC = (
    "recency_days", "tenure_days", "orders", "orders_90d", "orders_180d", "spend", "spend_90d",
    "mean_order_value", "last_order_value", "distinct_products", "mean_gap_days",
    "share_bikes", "share_accessories", "share_clothing",
    "yearly_income", "total_children", "children_at_home", "cars_owned",
)
CATEGORICAL = ("education", "occupation", "house_owner", "commute_distance", "country")
FEATURES = (*NUMERIC, *CATEGORICAL)
# In every snapshot so src.evaluation.groups can compare groups, but never an input: the backtest
# is no better with them.
SENSITIVE = ("gender", "marital_status", "age_years")


def order_lines(sales: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Online order lines with the product category, the only product field the features need."""
    lines = sales.merge(products[["ProductKey", "Category"]], on="ProductKey", how="left", validate="many_to_one")
    if lines["Category"].isna().any():
        raise ValueError("Some order lines refer to products without a category")
    return lines


def _history(lines: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    orders = (
        lines.groupby("SalesOrderNumber")
        .agg(CustomerKey=("CustomerKey", "first"), OrderDate=("OrderDate", "first"), value=("SalesAmount", "sum"))
        .sort_values(["CustomerKey", "OrderDate", "SalesOrderNumber"])
    )
    by_customer = orders.groupby("CustomerKey")
    # Days before the cutoff. "Last 90 days" is [cutoff - 90 days, cutoff), the mirror of the label window.
    days_ago = (cutoff - orders["OrderDate"]).dt.days
    history = pd.DataFrame({
        "recency_days": days_ago.groupby(orders["CustomerKey"]).min(),
        "tenure_days": days_ago.groupby(orders["CustomerKey"]).max(),
        "orders": by_customer.size(),
        "orders_90d": (days_ago <= 90).groupby(orders["CustomerKey"]).sum(),
        "orders_180d": (days_ago <= 180).groupby(orders["CustomerKey"]).sum(),
        "spend": by_customer["value"].sum(),
        "spend_90d": orders["value"].where(days_ago <= 90, 0).groupby(orders["CustomerKey"]).sum(),
        "mean_order_value": by_customer["value"].mean(),
        "last_order_value": by_customer["value"].last(),
    })
    # The mean of the gaps between consecutive orders telescopes to (first - last) / (orders - 1).
    history["mean_gap_days"] = ((history["tenure_days"] - history["recency_days"]) / (history["orders"] - 1)).where(
        history["orders"] > 1)
    by_line = lines.groupby("CustomerKey")
    history["distinct_products"] = by_line["ProductKey"].nunique()
    spend_by_category = lines.pivot_table(index="CustomerKey", columns="Category", values="SalesAmount",
                                          aggfunc="sum", fill_value=0)
    for category in CATEGORIES:
        share = spend_by_category.get(category, 0) / history["spend"]
        history[f"share_{category.lower()}"] = share.reindex(history.index).fillna(0)
    return history


def _profile(customers: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    profile = customers.set_index("CustomerKey")
    return pd.DataFrame({
        "age_years": (cutoff - profile["BirthDate"]).dt.days / 365.25,
        "yearly_income": profile["YearlyIncome"],
        "total_children": profile["TotalChildren"],
        "children_at_home": profile["NumberChildrenAtHome"],
        "cars_owned": profile["NumberCarsOwned"],
        "gender": profile["Gender"],
        "marital_status": profile["MaritalStatus"],
        "education": profile["Education"],
        "occupation": profile["Occupation"],
        "house_owner": profile["HouseOwnerFlag"].astype(str),
        "commute_distance": profile["CommuteDistance"],
        "country": profile["Country"],
    })


def build_snapshot(lines: pd.DataFrame, customers: pd.DataFrame, cutoff, horizon_days: int = HORIZON_DAYS) -> pd.DataFrame:
    """One row per customer with an order before `cutoff`; `label` = ordered in [cutoff, cutoff + horizon)."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=horizon_days)
    past = lines[lines["OrderDate"] < cutoff]
    if past.empty:
        return pd.DataFrame(columns=["CustomerKey", "cutoff", *FEATURES, *SENSITIVE, "label"])
    future = lines.loc[(lines["OrderDate"] >= cutoff) & (lines["OrderDate"] < end), "CustomerKey"]

    snapshot = _history(past, cutoff).join(_profile(customers, cutoff), how="left")
    if snapshot["gender"].isna().any():
        raise ValueError("Some customers with orders are missing from the customer table")
    snapshot["label"] = snapshot.index.isin(set(future)).astype(int)
    snapshot.insert(0, "cutoff", cutoff)
    return snapshot.reset_index()[["CustomerKey", "cutoff", *FEATURES, *SENSITIVE, "label"]]


def build_snapshots(lines, customers, cutoffs, horizon_days: int = HORIZON_DAYS) -> pd.DataFrame:
    last_order = lines["OrderDate"].max()
    for cutoff in cutoffs:
        if pd.Timestamp(cutoff) + pd.Timedelta(days=horizon_days) > last_order + pd.Timedelta(days=1):
            raise ValueError(f"The {horizon_days}-day window after {pd.Timestamp(cutoff):%Y-%m-%d} "
                             f"goes past the last order ({last_order:%Y-%m-%d})")
    frames = [build_snapshot(lines, customers, cutoff, horizon_days) for cutoff in cutoffs]
    return pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)


def numeric_matrix_sanity(snapshot: pd.DataFrame) -> None:
    """Fail loudly if a feature came out impossible (negative counts, shares outside 0-1)."""
    if (snapshot[["recency_days", "tenure_days", "orders"]] < 0).any().any():
        raise ValueError("Negative recency, tenure or order count")
    shares = snapshot[[f"share_{c.lower()}" for c in CATEGORIES]]
    if not np.all((shares >= -1e-9) & (shares <= 1 + 1e-9)):
        raise ValueError("A spend share is outside 0-1")
