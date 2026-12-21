import numpy as np
import pandas as pd

from src.evaluation.groups import PROFILE, group_table, hide
from src.features.repurchase import FEATURES, SENSITIVE


def test_hidden_columns_are_the_same_for_everybody_and_the_rest_are_untouched():
    table = pd.DataFrame({name: ["a", "b"] if name in {"gender", "marital_status"} else [1.0, 2.0]
                          for name in (*SENSITIVE, "orders")})
    hidden = hide(table, SENSITIVE)
    assert (hidden[list(SENSITIVE)].nunique() == 1).all()
    assert hidden["orders"].equals(table["orders"]) and table["gender"].nunique() == 2
    assert not set(SENSITIVE) & set(PROFILE) and set(PROFILE) <= set(FEATURES)


def test_group_table_counts_contacts_and_buyers_reached():
    test = pd.DataFrame({"gender": ["F"] * 5 + ["M"] * 5, "marital_status": ["S"] * 10, "country": ["X"] * 10,
                         "age_years": [30.0] * 10, "label": [1, 0, 0, 0, 1, 1, 0, 0, 0, 0]})
    table = group_table(test, np.array([.9, .8, .1, .1, .1, .2, .1, .1, .1, .1]), share=0.2)["gender"]
    assert table["F"]["contacted"] == 0.4 and table["F"]["buyers_reached"] == 0.5
    assert table["M"]["contacted"] == 0 and table["M"]["ordered"] == 0.2
