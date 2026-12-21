# Data

Everything here comes from **AdventureWorksDW2022**, the sample data warehouse Microsoft publishes in
[sql-server-samples](https://github.com/microsoft/sql-server-samples) under the MIT license. The company, its
customers and its resellers are fictional.

## Extracts (version 2)

`data/extracts/` holds one gzipped CSV per query in [`sql/`](../sql), at the table's original grain.
`manifest.json` records the row count and SHA-256 of each file, and the extractor writes identical bytes for
identical data, so any change to the data shows up in git and in the checksums.

| File | Rows | One row per |
| --- | ---: | --- |
| `products` | 606 | product version (504 product codes) |
| `customers` | 18,484 | B2C customer |
| `resellers` | 701 | B2B reseller |
| `internet_sales` | 60,398 | online order line, 2010-12-29 to 2014-01-28 |
| `reseller_sales` | 60,855 | reseller order line, 2010-12-29 to 2013-11-29 |
| `inventory_daily` | 776,286 | product and day, 2010-12-28 to 2014-06-30 |
| `sales_quota` | 163 | salesperson and quota date |

What to know before using them:

- **Amounts are in US dollars.** `CurrencyKey` only says where the customer is: unit prices equal the list
  price in every currency.
- **Weight is in kilograms.** The warehouse mixes grams and pounds; the query converts both.
- **`NA` is a value**, not a missing cell (for example, a color that does not apply). Read the files with
  `src.data.extract.read_extract`, which treats only empty cells as missing.
- **Left out on purpose:** names, e-mails, phones and addresses (the pipeline needs none of them); ship and due
  dates (every order ships 7 days after it is placed); and warehouse columns that summarise a whole history,
  such as a reseller's last order year, because they would leak the future into a model trained at an earlier
  date.
- **Known quirks of the source:** the Q2 2011 sales quota is filed on 2011-07-01 and labelled quarter 3, so the
  quota key is the quota date; 211 products have no list price because they were never sold; the online
  catalogue grows from about 30 to 102 products in 2013, and the data stops at the end of January 2014.

`python -m src.data.validate` checks the files before anything uses them: checksums, columns, unique keys,
references between tables, amounts (quantity × price × (1 − discount)), plausible weights, one inventory row
per product and day, balances that add up, and inventory outflows equal to units sold in every product and
month. CI runs it on every push.

### Regenerating

1. Restore `AdventureWorksDW2022.bak` from the
   [sql-server-samples releases](https://github.com/microsoft/sql-server-samples/releases/tag/adventureworks) on any
   SQL Server 2022 or later. SQL Server Express LocalDB is enough on Windows.
2. `pip install -r requirements-extract.txt`, copy `.env.example` to `.env` and set the connection (for LocalDB:
   `SQLSERVER_HOST=(localdb)\MSSQLLocalDB` and `SQLSERVER_TRUST_CERTIFICATE=yes`).
3. `python -m src.data.extract`, then `python -m src.data.validate`.

### Sample

`data/sample/extracts/` (about 220 KB) is built with `python -m scripts.make_extract_sample` from two slices: 5 sold
products per category, at least 2 of which ran out of stock, with every sale and inventory day of those products; and
the whole online history of 600 random customers, whose other products come without inventory. It passes the same
checks. It is meant for tests, not for results.

## Version 1 files

The first version of the project reads the files below. They will be removed once version 2 replaces it. The
names in them are fictional, not real people.

| Folder | In git | Contents |
| --- | :---: | --- |
| `raw/` | yes | The four CSV extracts version 1 reads |
| `sample/*.csv` | yes | A small version of the same files, for quick runs and CI |
| `processed/` | no | Scaled and one-hot encoded tables, written by `python main.py` |

| File | Rows | One row per |
| --- | ---: | --- |
| `dataset_interacciones.csv` | 121,253 | order line (B2C and B2B) |
| `dataset_clientes_final.csv` | 18,484 | B2C customer |
| `dataset_resellers_analisis.csv` | 701 | B2B reseller |
| `dataset_productos_inventario.csv` | 397 | product |

Column names are in Spanish, as in the original project.

### Regenerating the version 1 files

- **Sample**: `python -m scripts.make_sample` (fixed seed).
- **Processed tables**: `python main.py`.
- **Interactions**: restore AdventureWorksDW2022 on SQL Server, `pip install -r requirements-extract.txt`, copy
  `.env.example` to `.env`, fill it in and run `python main.py --extract`.
- **Customers, resellers and products**: these were exported by hand with SQL queries that were not kept, so the
  repository has no script to rebuild them.
