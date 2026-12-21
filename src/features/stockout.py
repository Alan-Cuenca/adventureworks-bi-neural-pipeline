"""Product-day examples for the stockout task.

On day t, for a product that sold something in the previous 28 days and ends the day with stock
on hand, will its balance reach zero or below on any of the next 7 days?

Everything an example sees comes from days up to and including t: the 28-day sequence of daily
movements for the network, summaries of the same window for the other models, and fixed product
attributes. tests/test_stockout_features.py checks that changing days after t changes the label
but nothing else.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOW = 28
HORIZON = 7

STEP_FEATURES = ("units_in", "units_out", "balance", "online_units", "reseller_units", "stocked_out",
                 "days_to_month_end")
NUMERIC = (
    "balance", "out_mean_7", "out_mean_28", "out_max_28", "out_std_28", "in_mean_28", "reseller_share_28",
    "stockout_days_28", "days_since_stockout", "cover_days", "days_to_month_end", "month_end_ahead",
    "list_price", "safety_stock", "reorder_point",
)
CATEGORICAL = ("category",)
FEATURES = (*NUMERIC, *CATEGORICAL)


def signed_log(values):
    return np.sign(values) * np.log1p(np.abs(values))


def daily_panel(inventory: pd.DataFrame, online: pd.DataFrame, reseller: pd.DataFrame) -> pd.DataFrame:
    """One row per product and day: the inventory movements plus units sold by channel."""
    sold = [
        sales.groupby(["ProductKey", "OrderDate"])["OrderQuantity"].sum().rename(name)
        .reset_index().rename(columns={"OrderDate": "MovementDate"})
        for sales, name in ((online, "online_units"), (reseller, "reseller_units"))
    ]
    panel = inventory.merge(sold[0], how="left").merge(sold[1], how="left")
    panel[["online_units", "reseller_units"]] = panel[["online_units", "reseller_units"]].fillna(0)
    panel = panel.sort_values(["ProductKey", "MovementDate"]).reset_index(drop=True)
    panel = panel.rename(columns={"UnitsIn": "units_in", "UnitsOut": "units_out", "UnitsBalance": "balance"})
    panel["stocked_out"] = (panel["balance"] <= 0).astype(int)
    month_end = panel["MovementDate"] + pd.offsets.MonthEnd(0)
    panel["days_to_month_end"] = (month_end - panel["MovementDate"]).dt.days
    return panel


def _window_summaries(panel: pd.DataFrame) -> pd.DataFrame:
    by_product = panel.groupby("ProductKey", sort=False)

    def rolling(column, days, how):
        return by_product[column].transform(lambda values: getattr(values.rolling(days, min_periods=1), how)())

    out_28 = rolling("units_out", WINDOW, "sum")
    summary = pd.DataFrame({
        "out_mean_7": rolling("units_out", 7, "mean"),
        "out_mean_28": rolling("units_out", WINDOW, "mean"),
        "out_max_28": rolling("units_out", WINDOW, "max"),
        "out_std_28": rolling("units_out", WINDOW, "std").fillna(0),
        "in_mean_28": rolling("units_in", WINDOW, "mean"),
        "reseller_share_28": (rolling("reseller_units", WINDOW, "sum") / out_28.where(out_28 > 0)).fillna(0),
        "stockout_days_28": rolling("stocked_out", WINDOW, "sum"),
        "sold_28": out_28,
    })
    # Days since the balance was last at or below zero, capped at the window length.
    last = panel["MovementDate"].where(panel["stocked_out"] == 1)
    last = last.groupby(panel["ProductKey"]).ffill()
    summary["days_since_stockout"] = (panel["MovementDate"] - last).dt.days.clip(upper=WINDOW).fillna(WINDOW)
    summary["cover_days"] = (panel["balance"] / (summary["out_mean_28"] + 0.1)).clip(upper=365)
    # Reseller orders arrive in the last days of the month: does the label window reach one?
    summary["month_end_ahead"] = (panel["days_to_month_end"] < HORIZON).astype(int)
    return summary


def _labels(panel: pd.DataFrame) -> pd.Series:
    """1 if the balance is at or below zero on any of the HORIZON days after the row's day."""
    ahead = panel.groupby("ProductKey", sort=False)["stocked_out"].transform(
        lambda flags: flags[::-1].rolling(HORIZON, min_periods=HORIZON).max()[::-1].shift(-1))
    return ahead


def build_examples(panel: pd.DataFrame, products: pd.DataFrame, start, end):
    """Examples for days in [start, end]. Returns the table (features, label, keys) and the sequences.

    Days whose 7-day label window is not complete in the panel get no example.
    """
    panel = panel.reset_index(drop=True)
    summary = _window_summaries(panel)
    label = _labels(panel)
    attributes = products.set_index("ProductKey")[["Category", "ListPrice", "SafetyStockLevel", "ReorderPoint"]]
    attributes = attributes.reindex(panel["ProductKey"]).reset_index(drop=True)

    position = panel.groupby("ProductKey", sort=False).cumcount()
    keep = (
        panel["MovementDate"].between(pd.Timestamp(start), pd.Timestamp(end))
        & (position >= WINDOW - 1) & (summary["sold_28"] > 0) & (panel["balance"] > 0) & label.notna()
    )
    rows = np.flatnonzero(keep.to_numpy())

    table = pd.DataFrame({
        "ProductKey": panel["ProductKey"].to_numpy()[rows],
        "day": panel["MovementDate"].to_numpy()[rows],
        "balance": panel["balance"].to_numpy()[rows],
        **{name: summary[name].to_numpy()[rows] for name in summary if name != "sold_28"},
        "days_to_month_end": panel["days_to_month_end"].to_numpy()[rows],
        "list_price": attributes["ListPrice"].fillna(0).to_numpy()[rows],
        "safety_stock": attributes["SafetyStockLevel"].to_numpy()[rows],
        "reorder_point": attributes["ReorderPoint"].to_numpy()[rows],
        "category": attributes["Category"].fillna("None").astype(object).to_numpy()[rows],
        "label": label.to_numpy()[rows].astype(int),
    })
    table = table[["ProductKey", "day", *FEATURES, "label"]]

    steps = np.column_stack([panel[name].to_numpy(dtype=np.float32) for name in STEP_FEATURES])
    steps[:, :5] = signed_log(steps[:, :5])          # counts and balance on a log scale
    steps[:, 6] = steps[:, 6] / 31                   # days to month end, 0-1
    windows = sliding_window_view(steps, WINDOW, axis=0)  # window i covers rows i .. i + WINDOW - 1
    sequences = np.ascontiguousarray(windows[rows - WINDOW + 1].transpose(0, 2, 1))
    return table, sequences
