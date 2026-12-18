"""The four binary classification tasks.

Each task asks whether a target is above the median of the training rows. `excluded`
lists the columns that reveal the target (or are identifiers) and why they are not used.
"""
from dataclasses import dataclass

import pandas as pd

from src.config import RAW_DIR


@dataclass(frozen=True)
class Task:
    name: str
    title: str
    question: str
    source: str
    target: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    excluded: str
    caveat: str
    group: str | None = None  # rows sharing this value never span train and test

    @property
    def features(self) -> list[str]:
        return [*self.numeric, *self.categorical]


TASKS = {
    task.name: task
    for task in (
        Task(
            name="sales",
            title="High-margin sale",
            question="Will this order line earn more than the median net margin?",
            source="dataset_interacciones.csv",
            target="Margen_Neto",
            numeric=("OrderQuantity", "StandardCost", "ListPrice"),
            categorical=("UserType", "Subcategoria", "CategoriaPrincipal"),
            group="ProductKey",
            excluded="UserKey and ProductKey are identifiers, not features.",
            caveat="Margin is largely determined by price and cost, so a high score is expected.",
        ),
        Task(
            name="customers",
            title="High-value customer",
            question="Will this customer spend more than the median customer?",
            source="dataset_clientes_final.csv",
            target="Valor_Vida_Cliente",
            numeric=("Edad", "IngresosAnuales"),
            categorical=("Género", "EstadoCivil", "NivelEducativo", "País"),
            excluded="Total_Ventas equals the target; the other sales columns are built from it.",
            caveat="Uses demographics only, which carry a moderate signal.",
        ),
        Task(
            name="inventory",
            title="Fast-moving product",
            question="Will this product turn over faster than the median product?",
            source="dataset_productos_inventario.csv",
            target="Rotacion_Stock",
            numeric=("Peso", "StandardCost", "ListPrice"),
            categorical=("Color", "Subcategoria", "CategoriaPrincipal"),
            group="NombreCompleto",
            excluded="Stock levels and unit movements are the inputs of the turnover formula.",
            caveat="Only 397 products, and the category explains most of the result.",
        ),
        Task(
            name="resellers",
            title="High-yield reseller",
            question="Will this reseller's purchases be high relative to its annual revenue?",
            source="dataset_resellers_analisis.csv",
            target="Rentabilidad_Relativa",
            numeric=("AñoApertura",),
            categorical=("TipoNegocio", "Banco", "País"),
            excluded="Sales volume and annual revenue are the inputs of the target formula.",
            caveat="Only 701 resellers and weak predictors: barely better than chance.",
        ),
    )
}


def prepare_features(frame: pd.DataFrame, task: Task) -> pd.DataFrame:
    """Select and type the feature columns; raises ValueError on an unusable input."""
    missing = [column for column in task.features if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    features = frame[task.features].copy()
    for column in task.numeric:
        try:
            features[column] = pd.to_numeric(features[column]).astype(float)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Column {column} must be numeric") from error
    for column in task.categorical:
        features[column] = features[column].astype(object).where(features[column].notna(), "Unknown")
    return features


def load_training_frame(task: Task) -> pd.DataFrame:
    frame = pd.read_csv(RAW_DIR / task.source, encoding="utf-8")
    if task.name == "sales":
        products = pd.read_csv(RAW_DIR / "dataset_productos_inventario.csv", encoding="utf-8")
        catalogue = ["ProductKey", "StandardCost", "ListPrice", "Subcategoria", "CategoriaPrincipal"]
        frame = frame.merge(products[catalogue], on="ProductKey", how="inner", validate="many_to_one")
    return frame.dropna(subset=[task.target]).reset_index(drop=True)
