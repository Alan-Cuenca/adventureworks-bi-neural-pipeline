# Repurchase: will an online customer order again within 90 days?

The first task of version 2, built on the extracts in [`data/extracts`](../data). Code:
[`src/features/repurchase.py`](../src/features/repurchase.py), [`src/models/repurchase_models.py`](../src/models/repurchase_models.py),
[`src/pipelines/repurchase.py`](../src/pipelines/repurchase.py). Results: [`outputs/repurchase/report.json`](../outputs/repurchase/report.json).

```bash
python -m src.pipelines.repurchase              # about 10 minutes on a laptop CPU
python -m src.visualization.repurchase_figures
```

## The question and the data

At a cutoff date, every customer who has ordered online before it gets one row. Its features use only
orders placed before the cutoff: recency, tenure, order counts and spend overall and in the last 90 and 180
days, average order value, products bought, gaps between orders, the share of spend on bikes, accessories and
clothing, and the customer's demographics. The label is 1 if the customer places an order in the 90 days that
start at the cutoff. Tests check that adding future orders can change the label but never the features.

Snapshots are taken on the first of each month from January to October 2013: 97,501 rows, 17% to 21% positive.
Earlier cutoffs are left out on purpose. Until the online store adds accessories and clothing on 2012-12-28 it
sells only bikes, and almost nobody orders twice within 90 days (0.3% at the October 2012 cutoff). That is a
different business, not more of the same data.

Demographics are a single snapshot from the warehouse and are treated as known at every cutoff.

## How it is evaluated

A backtest on three test cutoffs: 2013-08-01, 2013-09-01 and 2013-10-01. For each, the models train only on
snapshots whose 90-day outcome was already known on the test date (cutoff + 90 days ≤ test cutoff), so nothing
on or after the test date reaches training. Early stopping uses 20% of the training customers, held out whole.
The networks and the trees run with three seeds.

| Model | What it is |
| --- | --- |
| Days since last order | One feature, no training. Its direction is read from the training rows |
| Logistic regression | Same inputs as the network |
| Gradient boosting | Histogram gradient boosting, the usual strongest model on tabular data |
| Same network, no bins | The network with scaled numeric inputs only (ablation) |
| Neural network | Keras MLP, 64 and 32 ReLU units with 20% dropout, Adam, early stopping on validation AUC. Numeric features also enter as 32 quantile bins, one-hot |

## Results

Mean over the three test cutoffs (range in brackets). Base rate 18%.

| Model | ROC AUC | PR AUC | Brier | Lift in top 10% |
| --- | --- | --- | --- | --- |
| Days since last order | 0.720 (0.715-0.724) | 0.412 | 0.133 | 3.20 |
| Logistic regression | 0.767 (0.722-0.808) | 0.384 | 0.132 | 2.40 |
| Same network, no bins | 0.798 (0.754-0.833) | 0.429 | 0.132 | 2.70 |
| Neural network | 0.795 (0.744-0.838) | 0.449 | 0.143 | 2.83 |
| **Gradient boosting** | **0.824 (0.776-0.857)** | **0.534** | **0.124** | **3.38** |

On the last cutoff (14,569 customers), paired bootstrap of the network's ROC AUC minus each other model's,
1,000 resamples of customers:

| Network minus | Difference | 95% interval |
| --- | --- | --- |
| Days since last order | +0.104 | +0.089 to +0.118 |
| Logistic regression | +0.017 | +0.009 to +0.025 |
| Same network, no bins | -0.012 | -0.020 to -0.004 |
| Gradient boosting | -0.036 | -0.043 to -0.029 |

![ROC AUC and PR AUC of each model on the three test cutoffs](../outputs/repurchase/figures/backtest.png)

![Share of repurchasers reached by contacting customers in score order](../outputs/repurchase/figures/gains.png)

## What this says

- **The network learns something real.** It beats the one-feature rule and the logistic regression on every
  cutoff, by margins outside the bootstrap interval.
- **It is not the best model for this table.** Gradient boosting is ahead on every metric and every cutoff.
  With 26 hand-built features and 80,000 rows, that is the expected result for tabular data. The network stays
  in the project because the task asks for one, not because it wins here.
- **The rule of thumb is backwards.** Customers who last ordered one to two years earlier come back far more
  often than recent ones (80% against 10% at the last cutoff): bike buyers return for the accessories
  launched in 2013. A rule that assumes "recent buyers buy again" would score 0.28 here. Ranked the right way,
  days since last order alone has the highest lift in the top 10% on the last cutoff (3.97). That is a pattern
  of this fictional dataset, not a general truth.
- **The bins did not survive the test.** They were added after a validation experiment on the first origin's
  training customers, where they lifted the network from 0.80 to 0.88 ROC AUC. On the test cutoffs ROC AUC did
  not move (0.795 against 0.798), PR AUC and top-decile lift improved a little, and calibration got worse
  (Brier 0.143 against 0.132). They are kept because the choice was made before looking at the test results,
  and changing it now would tune on the test set.
- **Why validation misled:** the held-out customers come from the same months as training, but the test is
  later, and the pattern drifts. Customers who last ordered one to two years earlier repurchase at 28% in the
  training months and at 80% by October 2013. A validation set built from the latest training cutoff instead
  of random customers would measure that drift, and is the next change to make.

## Limitations

- One fictional company, three test cutoffs, all in the second half of 2013. The intervals cover customer
  sampling on one cutoff, not a change of period.
- The network's probabilities are worse calibrated than the other models'. Use it to rank customers, not as
  a probability, or calibrate it on later data first.
- The served model ([`outputs/models/repurchase`](../outputs/models/repurchase)) is the network trained on every
  snapshot from January to October 2013. It has not been evaluated on data after that, because there is none
  with a complete 90-day window.
