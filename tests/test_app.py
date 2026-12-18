import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src.models.tasks import TASKS


@pytest.mark.parametrize("name", TASKS)
def test_app_predicts_one_case(name):
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    app.selectbox[0].set_value(name).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value in {"Above the median", "Not above the median"}


def _upload(content: bytes):
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    app.selectbox[0].set_value("customers").run()
    app.file_uploader[0].upload("rows.csv", content, "text/csv").run()
    assert not app.exception
    return app


def test_app_scores_a_csv():
    content = (PROJECT_ROOT / "data" / "sample" / "dataset_clientes_final.csv").read_bytes()
    assert "600 rows scored" in _upload(content).success[0].value


@pytest.mark.parametrize("content", [b"", b"Edad\n5\n", b"\xff\xfe\x00bad"])
def test_app_explains_an_unusable_csv(content):
    assert "could not be scored" in _upload(content).error[0].value
