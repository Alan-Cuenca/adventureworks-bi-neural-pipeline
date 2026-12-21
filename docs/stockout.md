# Stockout: will a product in stock run out within 7 days?

The second task of version 2. Code: [`src/features/stockout.py`](../src/features/stockout.py),
[`src/models/stockout_models.py`](../src/models/stockout_models.py), [`src/pipelines/stockout.py`](../src/pipelines/stockout.py).
Results: [`outputs/stockout/report.json`](../outputs/stockout/report.json).

```bash
python -m src.pipelines.stockout              # about 40 minutes on a laptop CPU, almost all of it the LSTM
python -m src.visualization.stockout_figures
```

## The question and the data

One example per product and day t, for products that sold something in the 28 days up to t and end day t with
stock on hand. The label is 1 if the balance reaches zero or below on any of the next 7 days. From March 2011 to
January 2014 that gives 107,144 examples from 350 products, 6.3% positive (7% to 9% in 2013). Examples stop
on 2014-01-21, seven days before the last sale: later windows would be empty by construction.

What the warehouse inventory looks like, checked before modelling:

- **Outflows are sales.** Units out equal the units sold online and to resellers, product by product and day by
  day (the validator checks it monthly).
- **Replenishment reacts, it does not anticipate.** On days with an inflow, it equals the previous day's outflow
  53% of the time and the next day's 8% of the time, the same as any other day. Inventory therefore does not
  leak future sales.
- **Stockouts cluster at month end,** when reseller orders arrive (days 28 to 30 hold a quarter of them), but most
  stockout days, 78%, have only online sales.

Every example sees days up to t and nothing later. Tests check that changing later days changes the label but
neither the summaries nor the sequence.

## Inputs

- **The 28-day sequence**, for the LSTM: units in, units out, end-of-day balance, online units, reseller units
  (all on a signed log scale), whether the day ended out of stock, and days left in the month.
- **Window summaries**, for every model: balance, mean units out over 7 and 28 days, their maximum and spread,
  mean units in, the reseller share of units, stockout days in the window, days since the last one, days of cover
  (balance over mean daily units out), days left in the month and whether the next 7 days reach month end, plus
  the product's list price, safety stock level, reorder point and category.

## How it is evaluated

A backtest on three test quarters starting on 2013-04-01, 2013-07-01 and 2013-10-01 (the last runs to 2014-01-21).
For a quarter starting on T:

1. **Training** uses days whose 7-day outcome ended before T.
2. **Validation** is the last 91 of those days. The first fit uses only days whose outcome ended before
   validation starts, and early stopping on validation picks the number of epochs or trees.
3. **Refit** on every training day with that number, then score the quarter.

Networks run with three seeds. The bootstrap resamples whole products, because days of the same product are not
independent.

| Model | What it is |
| --- | --- |
| Days of cover | The textbook rule: less cover, more risk. No training |
| Logistic regression | On the window summaries |
| Gradient boosting | On the window summaries |
| Dense network on summaries | Keras: 32 and 32 ReLU units, 20% dropout |
| LSTM over the 28 days | Keras: an LSTM with 32 units over the daily sequence, joined with the same summaries through a 32-unit layer, then 32 units and 20% dropout |

The served network is the one with the better mean validation ROC AUC: the LSTM (0.924 against 0.888).

## Results

Mean over the three test quarters, range in brackets. Base rate 8%.

| Model | Validation ROC AUC | Test ROC AUC | PR AUC | Brier | Lift in top 10% |
| --- | --- | --- | --- | --- | --- |
| Days of cover | 0.918 | 0.931 (0.920-0.937) | 0.504 | n/a | 6.07 |
| Logistic regression | 0.792 | 0.952 (0.948-0.956) | 0.670 | 0.044 | 7.00 |
| Dense network on summaries | 0.888 | 0.962 (0.957-0.969) | 0.717 | **0.039** | 7.15 |
| **LSTM over the 28 days (served)** | **0.924** | 0.964 (0.960-0.970) | 0.728 | **0.039** | 7.31 |
| Gradient boosting | 0.872 | **0.967** (0.962-0.970) | **0.736** | 0.042 | **7.37** |

The days-of-cover rule gives a ranking, not a probability, so its Brier score is left out.

On the last quarter (15,573 product-days, 350 products at most), bootstrap of the LSTM's ROC AUC minus each other
model's, resampling products, 1,000 times, seed 0:

| LSTM minus | Difference | 95% interval |
| --- | --- | --- |
| Days of cover | +0.026 | +0.012 to +0.044 |
| Logistic regression | +0.013 | +0.007 to +0.019 |
| Dense network on summaries | +0.002 | -0.000 to +0.005 |
| Gradient boosting | -0.002 | -0.005 to +0.001 |

Training time for the whole backtest: about 30 minutes for the LSTM, 8 for the dense network, 14 seconds for
boosting.

![ROC AUC and PR AUC of each model on the three test quarters](../outputs/stockout/figures/backtest.png)

![Share of coming stockouts caught by reviewing product-days in score order](../outputs/stockout/figures/gains.png)

## What this says

- **Stockouts here are very predictable.** The textbook rule alone reaches 0.93 ROC AUC. Every learned model
  goes past it on every quarter, and in the last quarter the top 20% of the LSTM's list holds 94% of the coming
  stockouts.
- **The LSTM ties gradient boosting and the dense network.** Both differences are inside the bootstrap interval.
  Reading the raw 28-day sequence adds almost nothing to well-chosen summaries of the same window: stockout days
  in the window, recent sales and balance already carry the signal.
- **The cost is not the same.** The LSTM needs about 130 times the training time of boosting for the same
  ranking. It is served because the task is about neural networks and validation picked it over the dense
  network, not because it is the best tool for this table.
- **Validation is hard on the first quarter.** It falls in early 2013, when the online catalogue grows from about
  30 to 100 products, while the first fit has only 2011 and 2012. Logistic regression scores 0.47 there and the
  LSTM stops after one epoch. After refitting with that quarter included, every model still does well on the
  test quarter. From the second quarter on, validation and test agree within about 0.015 for every model.

## Limitations

- One fictional company. Its inventory is a simulation that replenishes after each sale; a real warehouse with
  lead times, purchase orders and supplier delays would be harder, and the cover rule would matter more.
- Days of the same product overlap in their windows and labels, so the 107,144 examples are far from independent.
  The product-level bootstrap accounts for that on the last quarter only.
- The served model ([`outputs/models/stockout`](../outputs/models/stockout)) is the LSTM trained on every day from
  March 2011 to January 2014, after validation on the last 91 days picked 10 epochs. Nothing after January 2014
  exists to test it on.
