"""Optional step: refresh data/raw/dataset_interacciones.csv from AdventureWorksDW2022.

The connection comes from environment variables (see .env.example). The rest of the
pipeline runs from the CSV files in the repository and never needs this script.
"""
import os
import sys

import pandas as pd

from src.config import FULL_RAW_DIR

DRIVERS = ("ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server", "SQL Server")

QUERY = """
SELECT CustomerKey AS UserKey, 'B2C' AS UserType, ProductKey, OrderQuantity,
       (SalesAmount - TotalProductCost) AS Margen_Neto
FROM FactInternetSales
UNION ALL
SELECT ResellerKey AS UserKey, 'B2B' AS UserType, ProductKey, OrderQuantity,
       (SalesAmount - TotalProductCost) AS Margen_Neto
FROM FactResellerSales;
"""


def _quote(value: str) -> str:
    """Wrap an ODBC value in braces so characters such as ; cannot add attributes."""
    return "{" + value.replace("}", "}}") + "}"


def build_connection_string(driver: str, env=os.environ) -> str:
    server = env.get("SQLSERVER_HOST")
    if not server:
        raise RuntimeError("SQLSERVER_HOST is not set. Copy .env.example to .env and fill it in.")
    parts = [
        f"DRIVER={{{driver}}}",
        f"SERVER={_quote(server)}",
        f"DATABASE={_quote(env.get('SQLSERVER_DATABASE') or 'AdventureWorksDW2022')}",
    ]
    user = env.get("SQLSERVER_USER")
    if user:
        parts += [f"UID={_quote(user)}", f"PWD={_quote(env.get('SQLSERVER_PASSWORD', ''))}"]
    else:
        parts.append("Trusted_Connection=yes")
    if env.get("SQLSERVER_TRUST_CERTIFICATE", "no").lower() == "yes":
        parts.append("TrustServerCertificate=yes")
    return ";".join(parts) + ";"


def main() -> None:
    try:
        import pyodbc
    except ImportError:
        sys.exit("pyodbc is missing: pip install -r requirements-extract.txt")

    driver = next((name for name in DRIVERS if name in pyodbc.drivers()), None)
    if driver is None:
        sys.exit("No SQL Server ODBC driver found.")
    try:
        connection_string = build_connection_string(driver)
    except RuntimeError as error:
        sys.exit(str(error))

    connection = pyodbc.connect(connection_string, timeout=10)
    try:
        cursor = connection.cursor().execute(QUERY)
        columns = [column[0] for column in cursor.description]
        frame = pd.DataFrame.from_records(cursor.fetchall(), columns=columns)
    finally:
        connection.close()

    output = FULL_RAW_DIR / "dataset_interacciones.csv"
    frame.to_csv(output, index=False, encoding="utf-8")
    print(f"{len(frame)} interactions written to {output}")


if __name__ == "__main__":
    main()
