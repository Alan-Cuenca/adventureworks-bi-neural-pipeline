"""Optional step: refresh data/raw/dataset_interacciones.csv from AdventureWorksDW2022.

The connection comes from environment variables (see .env.example). The rest of the
pipeline runs from the CSV files in the repository and never needs this script.
"""
import pandas as pd

from src.config import FULL_RAW_DIR
from src.data.connection import connect

QUERY = """
SELECT CustomerKey AS UserKey, 'B2C' AS UserType, ProductKey, OrderQuantity,
       (SalesAmount - TotalProductCost) AS Margen_Neto
FROM FactInternetSales
UNION ALL
SELECT ResellerKey AS UserKey, 'B2B' AS UserType, ProductKey, OrderQuantity,
       (SalesAmount - TotalProductCost) AS Margen_Neto
FROM FactResellerSales;
"""


def main() -> None:
    connection = connect()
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
