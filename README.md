# AdventureWorks BI neural pipeline

A business-intelligence pipeline over Microsoft's fictional **AdventureWorks** warehouse. It prepares B2C and B2B
sales, customer, reseller and product data, explores it with t-SNE, and trains four small **Keras** networks, each
checked against a logistic regression. A **Streamlit** app serves the saved models.

[![CI](https://github.com/Alan-Cuenca/adventureworks-bi-neural-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Alan-Cuenca/adventureworks-bi-neural-pipeline/actions)

| | |
| :---: | :---: |
| <img src="docs/screenshots/one-case.jpg" alt="The app predicting whether a customer will spend more than the median" width="440"><br>**One case**: fill in a form, get a probability | <img src="docs/screenshots/performance.jpg" alt="The performance tab comparing the networks with logistic regression" width="440"><br>**Performance**: every model against its baseline |

## Version 2, in progress

Version 1 below is being rebuilt on data extracted straight from the warehouse, with tasks that have a real
business question and a time-based evaluation. Done so far:

- **Data layer**: versioned SQL queries, a reproducible extractor and validation checks. See
  [`data/README.md`](data/README.md).
- **Repurchase**: will an online customer order again within 90 days? A Keras network against four baselines
  in a three-cutoff backtest with time-based validation. It has the best mean ROC AUC (0.795, against 0.774 for
  gradient boosting and 0.768 for logistic regression), but boosting wins the last cutoff and PR AUC. See
  [`docs/repurchase.md`](docs/repurchase.md).
- **Stockout**: will a product in stock run out within 7 days? An LSTM over 28 days of inventory movements,
  backtested on three quarters. It reaches 0.964 ROC AUC against 0.931 for the days-of-cover rule, and ties
  gradient boosting (0.967) and a dense network on window summaries (0.962). See [`docs/stockout.md`](docs/stockout.md).
- **Cart**: which accessory or garment goes with this order? A network with item embeddings names a hidden add-on with
  three suggestions 81% of the time, against 69% for "also bought together". Gradient boosting reaches 82%. See
  [`docs/cart.md`](docs/cart.md).

## Run it

Python 3.12. No database needed: the data and the trained models are in the repository.

```bash
git clone https://github.com/Alan-Cuenca/adventureworks-bi-neural-pipeline.git
cd adventureworks-bi-neural-pipeline
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py               # the app
python main.py --sample            # the whole pipeline on a small sample, about a minute
python main.py                     # the whole pipeline on all the data, a few minutes
```

Score a file from the command line with `python -m src.models.predict customers my_customers.csv -o scored.csv`.
Run the tests with `pip install -r requirements-dev.txt` and `pytest`.

## What it predicts

Each network answers a yes/no question: is this value **above the median**?

| Task | Target | Features | Network AUC | Logistic AUC |
| --- | --- | --- | ---: | ---: |
| High-margin sale | net margin of an order line | quantity, cost, price, channel, category | **0.976** ± 0.013 | 0.937 ± 0.049 |
| High-value customer | total customer spend | age, income, education, country and other demographics | **0.716** ± 0.003 | 0.631 ± 0.007 |
| Fast-moving product | stock turnover | weight, cost, price, color, category | 0.981 ± 0.017 | **0.986** ± 0.012 |
| High-yield reseller | sales relative to the reseller's revenue | year opened, business type, bank, country | 0.616 ± 0.019 | 0.594 ± 0.023 |

ROC AUC, mean and standard deviation over 5 folds; 0.5 is chance.

<p align="center"><img src="outputs/figures/model_auc.png" alt="ROC AUC of each network and its logistic regression baseline" width="760"></p>

How to read it:

- **Customers** is the one task where the network clearly earns its place.
- **Sales** scores high because margin is mostly price minus cost. It is close to arithmetic, not foresight.
- **Products** needs no network: the product category alone reaches about 0.98.
- **Resellers** is weak. These columns say little about the target, and the gap to the baseline is within the noise.

<p align="center"><img src="outputs/figures/model_roc.png" alt="ROC curves for the four tasks" width="900"></p>

## Pipeline

```mermaid
flowchart LR
    DB[(SQL Server)] -. optional .-> RAW[data/raw]
    RAW --> PRE[Preprocessing<br/>scaling, one-hot, pair plots]
    RAW --> TSNE[t-SNE maps]
    RAW --> TRAIN[Training<br/>5-fold cross-validation]
    TRAIN --> MODELS[outputs/models]
    MODELS --> FIG[Evaluation figures]
    MODELS --> APP[Streamlit app and CLI]
```

| Path | What it does |
| --- | --- |
| `main.py` | Runs every step in order |
| `src/data/` | Optional SQL Server extraction and the exploratory preprocessing |
| `src/models/tasks.py` | The four tasks: target, features, and the columns left out and why |
| `src/models/train_models.py` | Cross-validation, training and reports |
| `src/models/predict.py` | Scoring, shared by the app and the command line |
| `src/visualization/` | t-SNE and evaluation figures |

The networks have two hidden layers (64 and 32 units) with dropout and early stopping. The median, the scaling and
the encoding are fitted on the training rows only. Versions of the same product never appear in both training and
test data, so the scores reflect products the model has not seen.

<p align="center"><img src="outputs/figures/productos_tsne.png" alt="t-SNE map of the products, colored by category" width="560"></p>

The t-SNE map above groups products by cost, price, margin and turnover. The rest are in
[`outputs/figures`](outputs/figures).

## What changed from the first version

This began as a university project. Preparing it for publication turned up a serious bug: when the expected target
column was missing, training silently used **the last column** of the table instead. Three of the four networks had
learned something unrelated to their label, such as the product category or the reseller's bank, and the fourth
always answered "yes". Tuning for recall alone had hidden it, since every model scored a perfect 1.0.

The targets are now declared explicitly, columns that give the answer away are excluded, and each model is compared
with a simple baseline. The scores in this README come from the retrained models. The original code is still in the
first commits.

## Limitations

- AdventureWorks is fictional sample data. Nothing here says anything about a real business.
- "Above the median" is a simple target chosen for learning, not a business threshold.
- The margin, spend and turnover come from the same period as the features, so this classifies existing records. It
  does not forecast the future.
- The customer model uses gender, marital status and age. That would need a fairness and legal review before any
  real use.
- Products (397) and resellers (701) are small datasets for a neural network.
- Three of the four source files cannot be regenerated from code (see [`data/README.md`](data/README.md)).
- Code comments and column names from the original project are in Spanish.

## License

[MIT](LICENSE). The AdventureWorks data belongs to Microsoft and is also distributed under the MIT license.
