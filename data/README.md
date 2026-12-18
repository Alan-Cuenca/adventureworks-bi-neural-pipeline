# Data

Everything here comes from **AdventureWorksDW2022**, the sample data warehouse Microsoft publishes in
[sql-server-samples](https://github.com/microsoft/sql-server-samples) under the MIT license. The company, its
customers and its resellers are fictional: the names in these files are not real people.

| Folder | In git | Contents |
| --- | :---: | --- |
| `raw/` | yes | The four CSV extracts the pipeline reads |
| `sample/` | yes | A small version of the same files, for quick runs and CI |
| `processed/` | no | Scaled and one-hot encoded tables, written by `python main.py` |

| File | Rows | One row per |
| --- | ---: | --- |
| `dataset_interacciones.csv` | 121,253 | order line (B2C and B2B) |
| `dataset_clientes_final.csv` | 18,484 | B2C customer |
| `dataset_resellers_analisis.csv` | 701 | B2B reseller |
| `dataset_productos_inventario.csv` | 397 | product |

Column names are in Spanish, as in the original project.

## Regenerating

- **Sample**: `python -m scripts.make_sample` (fixed seed).
- **Processed tables**: `python main.py`.
- **Interactions**: restore AdventureWorksDW2022 on SQL Server, `pip install -r requirements-extract.txt`, copy
  `.env.example` to `.env`, fill it in and run `python main.py --extract`.
- **Customers, resellers and products**: these were exported by hand with SQL queries that were not kept, so the
  repository has no script to rebuild them.
