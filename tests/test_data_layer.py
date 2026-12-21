import shutil

import pandas as pd
import pytest

from src.config import SAMPLE_EXTRACTS_DIR, SQL_DIR
from src.data.extract import read_extract, update_manifest, write_extract
from src.data.schema import DATASETS
from src.data.validate import validate


def test_every_dataset_has_a_query_and_every_query_a_dataset():
    assert {path.stem for path in SQL_DIR.glob("*.sql")} == set(DATASETS)


def test_sample_passes_every_check():
    assert validate(SAMPLE_EXTRACTS_DIR) == []


def test_writing_is_deterministic(tmp_path):
    frame = pd.DataFrame({"Key": [1, 2], "Value": [0.5, None], "Day": pd.to_datetime(["2013-01-01", "2013-01-02"])})
    first = write_extract(frame, tmp_path / "a.csv.gz")
    assert write_extract(frame, tmp_path / "b.csv.gz") == first
    assert write_extract(frame.assign(Value=[0.5, 1.0]), tmp_path / "c.csv.gz") != first


def test_na_is_a_value_not_a_missing_cell():
    products = read_extract(DATASETS["products"], SAMPLE_EXTRACTS_DIR)
    assert "NA" in set(products["Color"])


@pytest.fixture
def extracts(tmp_path):
    shutil.copytree(SAMPLE_EXTRACTS_DIR, tmp_path, dirs_exist_ok=True)
    return tmp_path


def _rewrite(directory, name, change):
    """Apply a change to one extract and record it in the manifest, as a re-extraction would."""
    dataset = DATASETS[name]
    frame = change(read_extract(dataset, directory))
    sha256 = write_extract(frame, directory / dataset.file_name)
    update_manifest(directory, {name: {"file": dataset.file_name, "rows": len(frame), "sha256": sha256}})


def _checks(directory):
    return {(problem.dataset, problem.check) for problem in validate(directory)}


def test_edited_file_fails_the_checksum(extracts):
    path = extracts / DATASETS["resellers"].file_name
    path.write_bytes(path.read_bytes() + b"\0")
    assert ("resellers", "checksum") in _checks(extracts)


def test_duplicate_key(extracts):
    _rewrite(extracts, "products", lambda frame: pd.concat([frame, frame.head(1)]))
    assert ("products", "unique key") in _checks(extracts)


def test_sale_of_an_unknown_product(extracts):
    _rewrite(extracts, "internet_sales", lambda frame: frame.assign(ProductKey=frame["ProductKey"].where(frame.index > 0, 999_999)))
    assert ("internet_sales", "ProductKey exists in products") in _checks(extracts)


def test_weight_left_in_grams(extracts):
    _rewrite(extracts, "products", lambda frame: frame.assign(WeightKg=frame["WeightKg"].fillna(0) * 1000))
    assert ("products", "weight 0-25 kg") in _checks(extracts)


def test_inventory_that_does_not_add_up(extracts):
    def change(frame):
        frame.loc[frame.index[100], "UnitsBalance"] += 5
        return frame

    _rewrite(extracts, "inventory_daily", change)
    assert ("inventory_daily", "balance = previous + in - out") in _checks(extracts)


def test_missing_sale_breaks_the_stock_reconciliation(extracts):
    _rewrite(extracts, "reseller_sales", lambda frame: frame.iloc[1:])
    assert _checks(extracts) == {("inventory_daily", "units out = units sold, per product and month")}


def test_missing_day_of_inventory(extracts):
    _rewrite(extracts, "inventory_daily", lambda frame: frame.drop(frame.index[50]))
    assert ("inventory_daily", "one row per day") in _checks(extracts)
