"""Streamlit app: score one case or a CSV file with the saved networks."""
import json

import altair as alt
import pandas as pd
import streamlit as st

from src.config import PUBLISHED_MODELS_DIR
from src.models.predict import Predictor, load_predictor
from src.models.tasks import TASKS

KINDS = {"network": "Neural network", "baseline": "Logistic regression"}
MAX_ROWS = 50_000
LABELS = {
    "OrderQuantity": "Order quantity", "StandardCost": "Standard cost (USD)", "ListPrice": "List price (USD)",
    "UserType": "Channel", "Subcategoria": "Subcategory", "CategoriaPrincipal": "Category", "Edad": "Age",
    "IngresosAnuales": "Annual income (USD)", "Género": "Gender", "EstadoCivil": "Marital status",
    "NivelEducativo": "Education", "País": "Country", "Peso": "Weight", "Color": "Color",
    "AñoApertura": "Year opened", "TipoNegocio": "Business type", "Banco": "Bank",
}
INTEGERS = {"OrderQuantity", "Edad", "AñoApertura"}

st.set_page_config(page_title="AdventureWorks neural predictions", page_icon="📊", layout="wide")

SERIES = ["#338ced", "#e76624"] if st.context.theme.type == "dark" else ["#257de0", "#f47230"]
MODEL_COLORS = alt.Scale(domain=list(KINDS.values()), range=SERIES)


@st.cache_resource(show_spinner="Loading model…")
def get_predictor(name: str) -> Predictor:
    return load_predictor(name)


@st.cache_data
def get_reports() -> dict:
    return {name: json.loads((PUBLISHED_MODELS_DIR / name / "report.json").read_text(encoding="utf-8")) for name in TASKS}


def percentage(value: float) -> str:
    """No model is certain, so never show 0% or 100%."""
    return "> 99%" if value > 0.99 else "< 1%" if value < 0.01 else f"{value:.0%}"


def number_field(column: str, stats: dict):
    cast = int if column in INTEGERS else float
    return st.number_input(
        LABELS[column], min_value=cast(stats["min"]), max_value=cast(stats["max"]), value=cast(stats["median"]),
        help=f"Range in the training data: {stats['min']:,.0f} to {stats['max']:,.0f}",
    )


def single_tab(predictor: Predictor) -> None:
    inputs, task = predictor.report["inputs"], predictor.task
    category_of = inputs.get("category_of", {})
    asked = [column for column in task.features if not (category_of and column == "CategoriaPrincipal")]
    with st.form(f"single-{task.name}"):
        row, columns = {}, st.columns(3)
        for index, column in enumerate(asked):
            with columns[index % 3]:
                if column in task.numeric:
                    row[column] = number_field(column, inputs["numeric"][column])
                else:
                    row[column] = st.selectbox(LABELS[column], inputs["categorical"][column],
                                               format_func=lambda value: f"{value} ({category_of[value]})"
                                               if value in category_of else value)
        if category_of:
            row["CategoriaPrincipal"] = category_of[row["Subcategoria"]]
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        result = predictor.predict(pd.DataFrame([row])).iloc[0]
        answer = "Above the median" if result["prediction"] else "Not above the median"
        left, right = st.columns(2)
        left.metric("Prediction", answer)
        right.metric("Estimated probability of being above", percentage(result["probability"]))
        st.caption(f"The median (`{task.target}`) is {predictor.report['threshold']:,.2f}. {task.caveat}")


def batch_tab(predictor: Predictor) -> None:
    task, inputs = predictor.task, predictor.report["inputs"]
    template = pd.DataFrame([{
        **{column: inputs["numeric"][column]["median"] for column in task.numeric},
        **{column: inputs["categorical"][column][0] for column in task.categorical},
    }])
    if "category_of" in inputs:
        template["CategoriaPrincipal"] = template["Subcategoria"].map(inputs["category_of"])
    st.write("Upload a CSV with these columns. Any other column is kept in the result.")
    st.code(", ".join(task.features), language=None)
    st.download_button("Download a template", template.to_csv(index=False).encode("utf-8-sig"),
                       f"{task.name}_template.csv", "text/csv")
    upload = st.file_uploader("CSV file", type="csv", key=f"upload-{task.name}")
    if upload is None:
        return
    try:
        frame = pd.read_csv(upload, encoding="utf-8-sig", nrows=MAX_ROWS + 1)
        if len(frame) > MAX_ROWS:
            raise ValueError(f"The file has more than {MAX_ROWS:,} rows")
        scored = predictor.predict(frame)
    except ValueError as error:  # includes pandas parser, empty-file and decoding errors
        st.error(f"The file could not be scored: {error}")
        return
    st.success(f"{len(scored):,} rows scored, {scored['prediction'].mean():.0%} predicted above the median.")
    st.dataframe(scored.head(200), hide_index=True)
    st.download_button("Download results", scored.to_csv(index=False).encode("utf-8-sig"),
                       f"{task.name}_predictions.csv", "text/csv", type="primary")


def performance_tab(name: str, reports: dict) -> None:
    report = reports[name]
    st.subheader("All tasks")
    auc = pd.DataFrame([
        {"Task": TASKS[key].title, "Model": label, "AUC": item["cv_roc_auc"][kind]["mean"],
         "Std": item["cv_roc_auc"][kind]["std"]}
        for key, item in reports.items() for kind, label in KINDS.items()
    ])
    st.altair_chart(
        alt.Chart(auc).mark_circle(size=140, opacity=1).encode(
            x=alt.X("AUC:Q", scale=alt.Scale(domain=[0.5, 1]), axis=alt.Axis(tickCount=6), title="ROC AUC (0.5 = chance)"),
            y=alt.Y("Task:N", sort=[task.title for task in TASKS.values()],
                    axis=alt.Axis(labelLimit=200), title=None),
            yOffset=alt.YOffset("Model:N", sort=list(KINDS.values())),
            color=alt.Color("Model:N", scale=MODEL_COLORS, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Task", "Model", alt.Tooltip("AUC", format=".3f"), alt.Tooltip("Std", format=".3f")],
        ).properties(height=260),
        width="stretch",
    )
    with st.expander("Same numbers as a table"):
        st.dataframe(auc.style.format({"AUC": "{:.3f}", "Std": "{:.3f}"}), hide_index=True)

    st.subheader(TASKS[name].title)
    st.caption(f"Saved network, measured on {report['n_test']:,} rows it never saw.")
    for column, (label, key) in zip(st.columns(4), (("ROC AUC", "roc_auc"), ("Accuracy", "accuracy"),
                                                     ("Precision", "precision"), ("Recall", "recall"))):
        column.metric(label, f"{report['network'][key]:.2f}")
    curve = pd.concat(
        pd.DataFrame(report[kind]["roc_curve"], columns=["False positive rate", "True positive rate"]).assign(Model=label)
        for kind, label in KINDS.items()
    )
    st.altair_chart(
        alt.Chart(curve).mark_line(strokeWidth=2).encode(
            x="False positive rate:Q", y="True positive rate:Q", order="False positive rate:Q",
            color=alt.Color("Model:N", scale=MODEL_COLORS, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Model", alt.Tooltip("False positive rate", format=".2f"),
                     alt.Tooltip("True positive rate", format=".2f")],
        ).properties(width=440, height=400),
        width="content",
    )


st.title("AdventureWorks neural predictions")
st.write("Four small Keras networks trained on Microsoft's fictional AdventureWorks data. A learning project, not advice.")
name = st.selectbox("Task", list(TASKS), format_func=lambda key: TASKS[key].title)
st.markdown(f"**{TASKS[name].question}** {TASKS[name].caveat}")
single, batch, performance = st.tabs(["One case", "CSV file", "Performance"])
with single:
    single_tab(get_predictor(name))
with batch:
    batch_tab(get_predictor(name))
with performance:
    performance_tab(name, get_reports())
