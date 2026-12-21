"""Examples for the cart task: which add-on is missing from this online order?

Each accessory or garment in an order with at least two product models is hidden in turn, and
the rest of the order is the cart. Items are product models ("Water Bottle"), not sizes or
colors. Bikes count as cart contents but are never the answer: nobody adds one to a cart of bottles.

The cart is a set. The warehouse writes most pairs of products in the same line order every
time, so line numbers say nothing about what the customer picked first, and they are not used.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

ADD_ON_CATEGORIES = ("Accessories", "Clothing")
NUMERIC = ("age_years", "yearly_income", "total_children", "children_at_home", "cars_owned")
CATEGORICAL = ("gender", "marital_status", "education", "occupation", "house_owner", "commute_distance", "country")


@dataclass(frozen=True)
class Examples:
    """Aligned rows. `cart` and `history` are 0/1 matrices over `items`; `target` indexes `add_ons`."""

    table: pd.DataFrame
    cart: np.ndarray
    history: np.ndarray
    target: np.ndarray
    items: tuple[str, ...]
    add_ons: tuple[str, ...]

    def between(self, start, end) -> "Examples":
        rows = self.table["day"].between(pd.Timestamp(start), pd.Timestamp(end)).to_numpy()
        return Examples(self.table[rows].reset_index(drop=True), self.cart[rows], self.history[rows],
                        self.target[rows], self.items, self.add_ons)

    @property
    def add_on_columns(self) -> np.ndarray:
        """Position of each add-on among the items."""
        return np.array([self.items.index(name) for name in self.add_ons])

    @property
    def allowed(self) -> np.ndarray:
        """Add-ons that can still be suggested: the ones not in the cart."""
        return self.cart[:, self.add_on_columns] == 0


def model_lines(sales: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """One row per order and product model."""
    lines = sales.merge(products[["ProductKey", "ModelName", "Category"]], on="ProductKey", how="left",
                        validate="many_to_one")
    if lines["ModelName"].isna().any():
        raise ValueError("Some order lines refer to products without a model")
    return lines.drop_duplicates(["SalesOrderNumber", "ModelName"])


def _profiles(customers: pd.DataFrame, keys, days) -> pd.DataFrame:
    people = customers.set_index("CustomerKey").loc[keys].reset_index(drop=True)
    return pd.DataFrame({
        "age_years": (pd.Series(days).reset_index(drop=True) - people["BirthDate"]).dt.days / 365.25,
        "yearly_income": people["YearlyIncome"], "total_children": people["TotalChildren"],
        "children_at_home": people["NumberChildrenAtHome"], "cars_owned": people["NumberCarsOwned"],
        "gender": people["Gender"], "marital_status": people["MaritalStatus"], "education": people["Education"],
        "occupation": people["Occupation"], "house_owner": people["HouseOwnerFlag"].astype(str),
        "commute_distance": people["CommuteDistance"], "country": people["Country"],
    })


def build_examples(lines: pd.DataFrame, customers: pd.DataFrame, start, end) -> Examples:
    items = tuple(sorted(lines["ModelName"].unique()))
    add_ons = tuple(sorted(lines.loc[lines["Category"].isin(ADD_ON_CATEGORIES), "ModelName"].unique()))
    item_of = {name: position for position, name in enumerate(items)}
    add_on_of = {name: position for position, name in enumerate(add_ons)}

    keys, contents, histories, targets = [], [], [], []
    for customer, bought in lines.sort_values(["CustomerKey", "OrderDate", "SalesOrderNumber"]).groupby("CustomerKey"):
        earlier = np.zeros(len(items), dtype=np.float32)
        for day, same_day in bought.groupby("OrderDate"):
            for order, rows in same_day.groupby("SalesOrderNumber"):
                if len(rows) < 2 or not pd.Timestamp(start) <= day <= pd.Timestamp(end):
                    continue
                full = np.zeros(len(items), dtype=np.float32)
                full[[item_of[name] for name in rows["ModelName"]]] = 1
                for name in rows["ModelName"]:
                    if name in add_on_of:
                        cart = full.copy()
                        cart[item_of[name]] = 0
                        keys.append((order, customer, day))
                        contents.append(cart)
                        histories.append(earlier)
                        targets.append(add_on_of[name])
            # Only orders from earlier days are history: two orders on one day do not see each other.
            earlier = earlier.copy()
            earlier[[item_of[name] for name in same_day["ModelName"]]] = 1

    table = pd.DataFrame(keys, columns=["SalesOrderNumber", "CustomerKey", "day"])
    table = pd.concat([table, _profiles(customers, table["CustomerKey"], table["day"])], axis=1)
    return Examples(table, np.array(contents), np.array(histories), np.array(targets), items, add_ons)
