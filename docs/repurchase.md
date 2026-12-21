# Repurchase: will an online customer order again within 90 days?

Built on the extracts in [`data/extracts`](../data). Code:
[`src/features/repurchase.py`](../src/features/repurchase.py), [`src/models/repurchase_models.py`](../src/models/repurchase_models.py),
[`src/pipelines/repurchase.py`](../src/pipelines/repurchase.py). Results: [`outputs/repurchase/report.json`](../outputs/repurchase/report.json).

```bash
python -m src.pipelines.repurchase              # about 15 minutes on a laptop CPU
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

A backtest on three test cutoffs: 2013-08-01, 2013-09-01 and 2013-10-01. For each test cutoff T:

1. **Training cutoffs** are those whose 90-day outcome was already known on T (cutoff + 90 days ≤ T), so
   nothing on or after T reaches training.
2. **Validation follows the same rule one step earlier.** The last training cutoff V is the validation set, and
   the first fit uses only cutoffs whose outcome was known on V. That fit picks the number of epochs (network)
   or trees (boosting) by early stopping on V.
3. **Refit** on every training cutoff with that number, then score the customers as they stood on T.

The networks run with three seeds. Encoders are fitted only on the rows each stage trains on.

| Model | What it is |
| --- | --- |
| Days since last order | One feature. Its direction is read from the training rows |
| Logistic regression | Same inputs as the binned network |
| Gradient boosting | Histogram gradient boosting, the usual strongest model on tabular data |
| Neural network | Keras MLP: 64 and 32 ReLU units with 20% dropout, Adam, scaled numeric features and one-hot categories |
| Same network, binned inputs | The network with every numeric feature also cut into 32 quantile bins |

The served network is the variant with the better mean **validation** ROC AUC: the plain one (0.707 against
0.706, a tie that the test results below confirm was the right side to fall on).

## Results

Mean over the three test cutoffs, range in brackets. Base rate 18%.

| Model | Validation ROC AUC | Test ROC AUC | PR AUC | Brier | Lift in top 10% |
| --- | --- | --- | --- | --- | --- |
| Days since last order | 0.685 | 0.720 (0.715-0.724) | 0.412 | 0.133 | 3.20 |
| Logistic regression | 0.669 | 0.768 (0.718-0.815) | 0.387 | 0.131 | 2.44 |
| Gradient boosting | 0.660 | 0.774 (0.678-0.881) | **0.488** | 0.128 | 3.20 |
| Same network, binned inputs | 0.706 | 0.782 (0.753-0.806) | 0.421 | 0.131 | 2.78 |
| **Neural network (served)** | **0.707** | **0.795 (0.768-0.816)** | 0.423 | **0.127** | 2.68 |

Test ROC AUC by cutoff:

| Model | 2013-08-01 | 2013-09-01 | 2013-10-01 |
| --- | --- | --- | --- |
| Days since last order | 0.715 | 0.724 | 0.720 |
| Logistic regression | 0.718 | 0.772 | 0.815 |
| Gradient boosting | 0.678 | 0.763 | **0.881** |
| Same network, binned inputs | 0.753 | 0.787 | 0.806 |
| Neural network (served) | **0.768** | **0.800** | 0.816 |

On the last cutoff (14,569 customers), paired bootstrap of the served network's ROC AUC minus each other model's,
1,000 resamples of customers, seed 0:

| Served network minus | Difference | 95% interval |
| --- | --- | --- |
| Days since last order | +0.103 | +0.089 to +0.116 |
| Same network, binned inputs | +0.021 | +0.015 to +0.028 |
| Logistic regression | +0.008 | +0.000 to +0.017 |
| Gradient boosting | -0.058 | -0.063 to -0.051 |

![ROC AUC and PR AUC of each model on the three test cutoffs](../outputs/repurchase/figures/backtest.png)

![Share of repurchasers reached by contacting customers in score order](../outputs/repurchase/figures/gains.png)

## What this says

- **No model wins everywhere.** The network has the best mean ROC AUC and the steadiest results (0.768 to
  0.816), and it beats gradient boosting on the first two cutoffs. Boosting swings from 0.678 to 0.881: it is
  the best model on the last cutoff, where it has the most history, and the best on PR AUC overall. Which one to
  use depends on how much history there is and whether the top of the list or the whole ranking matters.
- **The network beats the simple baselines.** It is ahead of the one-feature rule on every cutoff. Against
  logistic regression it leads on all three, but on the last cutoff the margin (+0.008) is at the edge of the
  bootstrap interval.
- **The pattern drifts, and validation now sees it.** Validation ROC AUC (0.66 to 0.71) is lower than
  the test results (0.72 to 0.80), but no longer flatters the models. With random held-out customers instead (the first round, below) it read 0.88 to 0.91 and pointed the
  wrong way. Under drift, early stopping keeps models small: the networks stop after 1 to 55 epochs and boosting
  after 4 to 52 trees, because what fits the earlier months fits the later ones less well.
- **Binned inputs do not help.** With honest validation they tie the plain network on validation and lose to it
  on the test cutoffs (0.782 against 0.795).
- **The rule of thumb is backwards.** Customers who last ordered one to two years earlier come back far more
  often than recent ones (80% against 10% at the last cutoff): bike buyers return for the accessories launched
  in 2013. "Recent buyers buy again" would score about 0.28 here. Ranked the right way, days since last order
  alone has one of the highest top-decile lifts. That is a pattern of this fictional dataset, not a general truth.

## First round: random validation customers

The first version held out 20% of the training customers, from the same months as training, for early stopping
and model choice. Those customers could not show the drift. They lifted the binned network from 0.80 to 0.88
validation ROC AUC, and boosting reached 0.91. On the test cutoffs the binned network then scored 0.795 and
boosting 0.824, ahead on every cutoff with longer training. The validation design was changed after those test
results were seen, so the three test cutoffs are no longer untouched. The change applies the same time rule to
every model, and the variant choice is made by validation alone. A fully clean check needs data after January
2014, which the warehouse does not have.

## Personal data

`python -m src.evaluation.groups` repeats the served network's backtest with inputs hidden
([`groups.json`](../outputs/repurchase/groups.json)). Mean test ROC AUC:

| Inputs | Test ROC AUC |
| --- | --- |
| Every input (served) | 0.795 |
| Without gender, marital status and age | 0.799 |
| Orders only, no profile | 0.741 |

The network does not need gender, marital status or age. The rest of the profile does help. The
[model card](model_card.md) compares who is reached by group.

## Limitations

- One fictional company and three test cutoffs, all in the second half of 2013. The intervals cover customer
  sampling on one cutoff, not a change of period.
- With early stopping this short, the results depend on the validation month. On the first cutoff, validation
  covers May 2013 and the first fit has only the January snapshot.
- The served model ([`outputs/models/repurchase`](../outputs/models/repurchase)) is the plain network trained on
  every snapshot from January to October 2013, after validation on the October 2013 cutoff picked 12 epochs. It
  has not been evaluated on later data, because none has a complete 90-day window.
