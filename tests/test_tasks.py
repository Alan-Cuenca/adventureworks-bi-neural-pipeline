import pandas as pd
import pytest

from src.models.tasks import TASKS, load_training_frame, prepare_features


@pytest.mark.parametrize("task", TASKS.values(), ids=list(TASKS))
def test_training_data_has_the_declared_target_and_features(task):
    frame = load_training_frame(task)
    assert frame[task.target].notna().all()
    assert (frame[task.target] > frame[task.target].median()).nunique() == 2
    assert list(prepare_features(frame, task).columns) == task.features


@pytest.mark.parametrize(
    ("name", "leaks"),
    [
        ("sales", {"Margen_Neto"}),
        ("customers", {"Valor_Vida_Cliente", "Total_Ventas", "Ticket_Promedio", "Total_Profit"}),
        ("inventory", {"Rotacion_Stock", "Promedio_Stock", "Total_UnitsOut", "Stock_Movimiento"}),
        ("resellers", {"Rentabilidad_Relativa", "Venta_Neta", "Volumen_Ventas", "IngresoAnualEmpresa"}),
    ],
)
def test_features_do_not_reveal_the_target(name, leaks):
    assert not leaks & set(TASKS[name].features)


def test_missing_and_non_numeric_columns_are_rejected():
    task = TASKS["customers"]
    frame = load_training_frame(task).head(3)
    with pytest.raises(ValueError, match="Edad"):
        prepare_features(frame.drop(columns="Edad"), task)
    with pytest.raises(ValueError, match="Edad must be numeric"):
        prepare_features(frame.assign(Edad="old"), task)


def test_missing_categories_become_unknown():
    task = TASKS["inventory"]
    frame = load_training_frame(task).head(2).assign(Color=pd.NA)
    assert prepare_features(frame, task)["Color"].tolist() == ["Unknown", "Unknown"]
