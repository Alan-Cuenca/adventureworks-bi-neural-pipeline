import pytest

from src.data.extract_interacciones import build_connection_string

DRIVER = "ODBC Driver 18 for SQL Server"


def test_host_is_required():
    with pytest.raises(RuntimeError, match="SQLSERVER_HOST"):
        build_connection_string(DRIVER, {})


def test_windows_authentication_is_the_default():
    text = build_connection_string(DRIVER, {"SQLSERVER_HOST": "db"})
    assert "Trusted_Connection=yes" in text
    assert "PWD" not in text and "TrustServerCertificate" not in text


def test_values_cannot_add_attributes():
    env = {"SQLSERVER_HOST": "db", "SQLSERVER_USER": "reader", "SQLSERVER_PASSWORD": "a;b}c"}
    assert "PWD={a;b}}c};" in build_connection_string(DRIVER, env)
