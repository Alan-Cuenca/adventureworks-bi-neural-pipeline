"""Streamlit app: three questions a shop asks, answered by the published networks."""
import json

import altair as alt
import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT
from src.models import serve

QUESTIONS = {"repurchase": "Who will order again?", "stockout": "What will run out?", "cart": "What goes with this cart?"}
SERVED, OTHER = "Served network", "Other models"
# Per task: the metric that is compared, what it means, and the names of the models in the reports.
BACKTESTS = {
    "repurchase": {
        "metric": "roc_auc", "title": "ROC AUC (0.5 is chance)", "domain": [0.5, 1],
        "names": {"network_plain": "Neural network", "network": "Neural network, binned inputs",
                  "boosting": "Gradient boosting", "logistic": "Logistic regression", "recency": "Days since last order"},
        "tests": "three dates, looking 90 days ahead",
        "reading": "The network has the best mean, but not the best top of the list: in the 10% with the highest score, "
                   "gradient boosting and days since last order find more than 3 times the average share of buyers, and "
                   "the network 2.7. Gradient boosting also wins the last date.",
    },
    "stockout": {
        "metric": "roc_auc", "title": "ROC AUC (0.5 is chance)", "domain": [0.5, 1],
        "names": {"lstm": "LSTM network", "mlp": "Dense network", "boosting": "Gradient boosting",
                  "logistic": "Logistic regression", "cover": "Days of cover (a rule)"},
        "tests": "three quarters",
        "reading": "The LSTM beats the usual rule, and ties gradient boosting, which trains about 130 times faster.",
    },
    "cart": {
        "metric": "hit_3", "title": "Hit rate with 3 suggestions", "domain": [0, 1],
        "names": {"network_cart": "Embeddings, cart only", "network": "Embeddings, cart + customer",
                  "boosting": "Gradient boosting", "logistic": "Logistic regression",
                  "also_bought": "Also bought together", "popularity": "Best sellers"},
        "tests": "three quarters",
        "reading": "The network is well ahead of \"also bought together\". Gradient boosting is slightly better still.",
    },
}

st.set_page_config(page_title="AdventureWorks neural predictions", page_icon="📊", layout="wide")
SERIES = ["#338ced", "#8c8c88"] if st.context.theme.type == "dark" else ["#257de0", "#8c8c88"]


@st.cache_resource(show_spinner="Loading the network…")
def network(task: str) -> serve.Served:
    return serve.load(task)


@st.cache_data(show_spinner="Scoring every customer…")
def customer_ranking() -> pd.DataFrame:
    return serve.rank_customers(serve.read_tables(("internet_sales", "products", "customers")))


@st.cache_data(show_spinner="Reading stock and sales…")
def product_ranking() -> tuple[pd.DataFrame, pd.DataFrame]:
    return serve.rank_products(serve.read_tables(("inventory_daily", "internet_sales", "reseller_sales", "products")))


@st.cache_data
def backtest(task: str) -> tuple[dict, pd.DataFrame]:
    folder = PROJECT_ROOT / "outputs" / task
    return json.loads((folder / "report.json").read_text(encoding="utf-8")), pd.read_csv(folder / "backtest.csv")


def with_chances(table: pd.DataFrame) -> pd.DataFrame:
    """Whole percentages between 1 and 99: no model is certain, and decimals would promise too much."""
    return table.assign(probability=(table["probability"] * 100).round().clip(1, 99))


def chance_column(label: str):
    return st.column_config.ProgressColumn(label, format="%d%%", min_value=0, max_value=100,
                                           help="Shown between 1% and 99%: no model is certain")


def repurchase_view() -> None:
    ranking = customer_ranking()
    left, right = st.columns(2)
    countries = left.multiselect("Countries", sorted(ranking["country"].unique()), placeholder="All countries")
    if countries:
        ranking = ranking[ranking["country"].isin(countries)]
    share = right.slider("Share of customers to contact", 1, 100, 10, format="%d%%")
    chosen = ranking.head(max(1, round(len(ranking) * share / 100)))
    first, second = st.columns(2)
    first.metric("Customers to contact", f"{len(chosen):,}")
    second.metric("Mean chance of ordering again", f"{chosen['probability'].mean():.0%}",
                  help=f"Mean over all the selected countries: {ranking['probability'].mean():.0%}")
    st.dataframe(with_chances(chosen.head(200)), hide_index=True, column_config={
        "CustomerKey": st.column_config.NumberColumn("Customer", format="%d"),
        "probability": chance_column("Chance of ordering"),
        "recency_days": st.column_config.NumberColumn("Days since last order"),
        "orders": st.column_config.NumberColumn("Orders so far"),
        "spend": st.column_config.NumberColumn("Total spend", format="dollar"),
        "last_order_value": st.column_config.NumberColumn("Last order", format="dollar"),
        "country": st.column_config.TextColumn("Country"),
    })
    if len(chosen) > 200:
        st.caption(f"First 200 of {len(chosen):,} customers. The download has them all.")
    st.download_button("Download the list", chosen.to_csv(index=False).encode("utf-8-sig"), "customers_to_contact.csv",
                       "text/csv", type="primary")
    st.caption("Chances are for the 90 days after 2014-01-28, the last sale in the data. Use them to rank customers: in the "
               "last backtest, the top tenth had an estimated 40%, and between 50% and 64% of them ordered.")


def stockout_view() -> None:
    ranking, history = product_ranking()
    st.dataframe(with_chances(ranking), hide_index=True, height=320, column_config={
        "ProductKey": None,
        "ProductName": st.column_config.TextColumn("Product", width="medium"),
        "category": st.column_config.TextColumn("Category"),
        "probability": chance_column("Chance of running out"),
        "balance": st.column_config.NumberColumn("In stock"),
        "out_mean_28": st.column_config.NumberColumn("Units out per day", format="%.1f"),
        "cover_days": st.column_config.NumberColumn("Days of cover", format="%.1f",
                                                    help="Stock divided by the units that leave per day"),
        "stockout_days_28": st.column_config.NumberColumn("Days without stock", format="%d", help="In the last 28 days"),
    })
    names = ranking.set_index("ProductKey")["ProductName"]
    key = st.selectbox("See the stock of", names.index, format_func=names.get)
    days = history[history["ProductKey"] == key]
    st.altair_chart(
        alt.Chart(days).mark_line(interpolate="step-after", strokeWidth=2, color=SERIES[0], point=True).encode(
            x=alt.X("MovementDate:T", title=None, axis=alt.Axis(format="%b %d")),
            y=alt.Y("balance:Q", title="Units in stock", scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip("MovementDate:T", title="Day"), alt.Tooltip("balance", title="In stock"),
                     alt.Tooltip("units_in", title="Units in"), alt.Tooltip("units_out", title="Units out")],
        ).properties(height=280), width="stretch")
    st.caption("Only products in stock and sold in the last 28 days are listed. Chances are for the 7 days after 2014-01-28. "
               "They run high: in the last backtest, products given 66% on average ran out 51% of the time. The "
               "warehouse data has some balances below zero; they count as out of stock.")


@st.cache_data
def subcategories() -> dict:
    products = serve.read_tables(["products"])["products"].dropna(subset=["Subcategory"])
    return products.drop_duplicates("ModelName").set_index("ModelName")["Subcategory"].to_dict()


def cart_view() -> None:
    items, kind = network("cart").metadata["items"], subcategories()
    cart = st.multiselect("Products in the cart", items, default=["Road-750", "Water Bottle"],
                          format_func=lambda name: f"{name} ({kind[name]})", placeholder="Choose one or more products")
    if not cart:
        st.info("Add a product to see what goes with it.")
        return
    suggestions = serve.suggest(cart)
    for column, row in zip(st.columns(3), suggestions.itertuples()):
        column.metric(f"Suggestion {row.Index + 1}: {kind[row.product]}", row.product)
        column.progress(float(row.probability), text=f"Share of the prediction: {row.probability:.0%}")
    st.caption("The network learned from orders with several products which accessory or garment was missing. Bikes "
               "count as context and are never suggested. The share assumes the customer wants one more add-on.")


def backtest_view(task: str) -> None:
    settings = BACKTESTS[task]
    report, runs = backtest(task)
    metric, names, served = settings["metric"], settings["names"], report["chosen_network"]
    summary = pd.DataFrame([{"key": key, "Model": names[key], "Role": SERVED if key == served else OTHER,
                             **report["summary"][key][metric]} for key in names]).sort_values("mean", ascending=False)
    order = summary["Model"].tolist()
    dots = runs.groupby(["model", "test_cutoff"], as_index=False)[metric].mean()
    dots["Model"], dots["Role"] = dots["model"].map(names), dots["model"].eq(served).map({True: SERVED, False: OTHER})
    x = alt.X(f"{metric}:Q", title=settings["title"], scale=alt.Scale(domain=settings["domain"]),
              axis=alt.Axis(tickCount=6))
    y = alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelLimit=220))
    color = alt.Color("Role:N", title=None, legend=alt.Legend(orient="top"),
                      scale=alt.Scale(domain=[SERVED, OTHER], range=SERIES))
    points = alt.Chart(dots).mark_circle(size=90, opacity=0.45).encode(
        x=x, y=y, color=color,
        tooltip=["Model", alt.Tooltip("test_cutoff", title="Test starts"), alt.Tooltip(metric, format=".3f", title="Result")])
    means = alt.Chart(summary).mark_tick(thickness=4, size=22, opacity=1).encode(
        x=alt.X("mean:Q"), y=y, color=color, tooltip=["Model", alt.Tooltip("mean", format=".3f", title="Mean")])
    st.write(f"Each model was trained on the past and tested on {settings['tests']}. Dots are the tests, bars the mean.")
    st.altair_chart((points + means).properties(height=45 * len(order) + 60), width="stretch")
    st.markdown(settings["reading"])
    st.dataframe(summary[["Model", "mean", "min", "max"]], hide_index=True, column_config={
        name: st.column_config.NumberColumn(label, format="%.3f")
        for name, label in (("mean", "Mean"), ("min", "Worst test"), ("max", "Best test"))})
    st.caption(f"Full write-up: docs/{task}.md in the repository.")


st.title("AdventureWorks neural predictions")
st.write("Three Keras networks trained on Microsoft's fictional AdventureWorks data. A learning project, not advice.")
task = st.segmented_control("Question", list(QUESTIONS), format_func=QUESTIONS.get, default="repurchase",
                            required=True, label_visibility="collapsed")
use, evidence = st.tabs(["Predictions", "How good is it?"])
with use:
    {"repurchase": repurchase_view, "stockout": stockout_view, "cart": cart_view}[task]()
with evidence:
    backtest_view(task)
