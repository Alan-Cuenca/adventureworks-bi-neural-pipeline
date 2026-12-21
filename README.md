# AdventureWorks BI neural pipeline

Three questions a shop asks, answered with **Keras** networks on Microsoft's fictional **AdventureWorks** warehouse:
who will order again, what will run out of stock, and what goes with this cart. Each network is tested on later dates than
the ones it learned from, and compared with simpler models that sometimes win. A **Streamlit** app serves the results.

[![CI](https://github.com/Alan-Cuenca/adventureworks-bi-neural-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Alan-Cuenca/adventureworks-bi-neural-pipeline/actions)

| | |
| :---: | :---: |
| <img src="docs/screenshots/customers.jpg" alt="The app listing the customers most likely to order again" width="440"><br>**Predictions**: whom to contact, what to restock, what to suggest | <img src="docs/screenshots/evidence.jpg" alt="The app comparing the cart network with five other models" width="440"><br>**How good is it?**: every model on the same tests |

## Results

Mean over three test periods. The rule is what a shop could do without machine learning.

| Question | Network | Measure | Network | Rule | Gradient boosting |
| --- | --- | --- | ---: | ---: | ---: |
| [Who will order again within 90 days?](docs/repurchase.md) | Dense layers | ROC AUC | **0.809** | 0.720 (days since last order) | 0.782 |
| [What will run out within 7 days?](docs/stockout.md) | LSTM over 28 days | ROC AUC | 0.964 | 0.931 (days of cover) | **0.967** |
| [What goes with this cart?](docs/cart.md) | Item embeddings | Hit rate, 3 suggestions | 0.809 | 0.693 (also bought together) | **0.819** |

How to read it:

- **Every network beats its rule on average.** In the cart the gain is 12 points of hit rate.
- **No network is clearly the best tool.** Gradient boosting ties the LSTM at a fraction of the training time and is slightly
  ahead in the cart. In repurchase the network has the best mean, but boosting wins the last test date.
- **The mean is not the whole story.** For a short list of customers to contact, the top 10%, days since last order does
  better than the network: 3.2 times the average share of buyers, against 2.7.

These are small tables with a few dozen columns, where trees usually do well. The networks are here because the project is about
building and judging them properly.

<p align="center"><img src="outputs/cart/figures/hits.png" alt="Hit rate of four models as more suggestions are shown" width="640"></p>

## Run it

Python 3.12. No database needed: the data and the trained models are in the repository.

```bash
git clone https://github.com/Alan-Cuenca/adventureworks-bi-neural-pipeline.git
cd adventureworks-bi-neural-pipeline
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py               # the app
python main.py --sample            # every task on a small sample, a few minutes
python main.py                     # every task on all the data, about an hour on a laptop CPU
```

Predictions from the command line:

```bash
python -m src.models.serve repurchase -o customers.csv
python -m src.models.serve stockout -o products.csv
python -m src.models.serve cart "Road-750" "Water Bottle"
```

Run the tests with `pip install -r requirements-dev.txt` and `pytest`.

## How it works

```mermaid
flowchart LR
    DB[(SQL Server)] -. optional .-> SQL[sql/ queries] -.-> EX[data/extracts<br/>checksums]
    EX --> VAL[Validation]
    VAL --> FEAT[Features known<br/>on each date]
    FEAT --> BT[Backtest on<br/>three later periods]
    BT --> REP[Reports and figures]
    FEAT --> FINAL[Final network]
    FINAL --> APP[Streamlit app and CLI]
    REP --> APP
```

| Path | What it does |
| --- | --- |
| `sql/`, `src/data/` | Versioned queries, reproducible extraction and data checks ([details](data/README.md)) |
| `src/features/` | What was known about a customer, a product or a cart on a given date |
| `src/models/` | The networks and the models they are compared with. `serve.py` makes the predictions |
| `src/pipelines/` | One backtest per task, and the final model |
| `src/evaluation/` | Metrics, bootstrap intervals and the personal-data check |
| `tests/` | Among others, that nothing from the future reaches the inputs |

The rules every task follows:

- **The past predicts the future.** Training, validation and test are consecutive periods, and a row is used only once its
  outcome was known.
- **Validation decides.** It sets the number of epochs and picks the network to serve. Test results never do.
- **Networks run with three seeds,** and differences come with bootstrap intervals that resample whole customers or products.

The [model card](docs/model_card.md) covers intended use, personal data and results by group.

## Limitations

- AdventureWorks is fictional sample data. Nothing here says anything about a real business.
- The data ends in January 2014. The served networks are trained on nearly all of it, so there is nothing later to test them on.
- In the repurchase and cart tasks, the training procedure was corrected after the first test results had been seen. Each
  write-up says what changed.
- The repurchase network uses customer data such as income and country, though not gender, marital status or age. It reaches
  buyers less often in some countries: see the [model card](docs/model_card.md).

## The first version

This began as a university project with four "above the median?" classifiers. An audit found that they mostly described existing
records instead of predicting anything, and that three of the four source files could not be rebuilt. This version starts again
from the warehouse. The old one is still under the [`v1`](https://github.com/Alan-Cuenca/adventureworks-bi-neural-pipeline/tree/v1)
tag.

## License

[MIT](LICENSE). The AdventureWorks data belongs to Microsoft and is also distributed under the MIT license.
