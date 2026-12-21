# Model card

The three networks in [`outputs/models`](../outputs/models), which the app and `src.models.serve` use.

| | Repurchase | Stockout | Cart |
| --- | --- | --- | --- |
| Predicts | An online customer orders again within 90 days | A product in stock reaches zero within 7 days | The add-on missing from an order |
| Network | Dense, 64 and 32 units | LSTM, 32 units, plus window summaries | 16-number item embeddings, averaged, 64 units |
| Inputs | Order history and customer profile | 28 days of movements, price and stock levels | Products in the cart |
| Trained on | 97,501 customer snapshots, January to October 2013 | 107,144 product-days, March 2011 to January 2014 | 40,415 hidden add-ons, December 2012 to December 2013 |
| Test result | ROC AUC 0.795 (0.768 to 0.816) | ROC AUC 0.964 (0.960 to 0.970) | Hit rate 0.809 with 3 suggestions (0.803 to 0.820) |
| Personal data | Yes | No | No |
| Write-up | [repurchase.md](repurchase.md) | [stockout.md](stockout.md) | [cart.md](cart.md) |

Test results are means over three later periods, with their range. They belong to networks trained the same way on less data: the
served ones are trained on all of it, so they have no test of their own.

## Intended use

Learning, and showing how to evaluate models on data with dates. All the data is fictional, so the networks know nothing about
real customers or products. They should not be used to decide anything about real people.

## How far to trust the chances

They are for ranking, not for reading as exact chances. On the last test period, for the tenth of rows with the highest score:

| | Mean estimate | What happened |
| --- | ---: | ---: |
| Repurchase | 44% | 51% |
| Stockout | 66% | 51% |

The cart network shares out 100% among the add-ons, on the assumption that one is missing. It does not say whether the customer
wants anything else. The app shows the first two between 1% and 99%.

## Personal data and groups

Only the repurchase network uses personal data: age, gender, marital status, income, children, cars, education, occupation, home
ownership, commute and country. `python -m src.evaluation.groups` checks two things
([`groups.json`](../outputs/repurchase/groups.json)).

**Does it need them?** Not the most sensitive ones. Mean test ROC AUC is 0.795 with every input, 0.799 without gender, marital
status and age, and 0.741 with orders only. Those three columns should go before any reuse.

**Does it treat groups alike?** On the last test date, if the 20% of customers with the highest score were contacted:

| Group | Customers | Ordered | Contacted | Buyers reached |
| --- | ---: | ---: | ---: | ---: |
| Women | 7,236 | 18% | 20% | 53% |
| Men | 7,333 | 17% | 20% | 54% |
| Married | 7,896 | 18% | 21% | 53% |
| Single | 6,673 | 18% | 18% | 53% |
| Under 45 | 8,596 | 18% | 21% | 53% |
| 45 to 59 | 4,336 | 18% | 20% | 52% |
| 60 or more | 1,637 | 15% | 16% | 55% |
| Australia | 3,238 | 31% | 41% | 61% |
| Canada | 1,306 | 27% | 39% | 59% |
| France | 1,379 | 13% | 14% | 53% |
| Germany | 1,355 | 16% | 19% | 65% |
| United Kingdom | 1,548 | 23% | 23% | 49% |
| United States | 5,743 | 8% | 4% | 29% |

By gender, marital status and age, buyers are reached about equally often. By country they are not: a buyer in the United States
is reached about half as often as the rest, because few customers there order again and the network learns the country. Ranking
each country separately, as the app's filter does, avoids that.

This is one date and one threshold in fictional data. It is an example of the check, not proof of fairness.

## Known limits

- **Drift.** Repurchase behaviour changes during 2013, after accessories go on sale. Models age quickly here.
- **Truncated end.** January 2014 has no bike sales, and nothing comes after it. The app's predictions start there and cannot be
  checked.
- **Simulated stock.** The warehouse replenishes after each sale. Real supply has delays that this data does not show.
- **Known catalogue only.** The cart network covers 40 product models and cannot suggest a new one. The stockout network was
  trained only on products sold in the previous 28 days, and the app lists only those.

## Files

`model.keras`, `encoder.joblib` and `metadata.json` in each folder. The encoder needs the scikit-learn version in
[`requirements.txt`](../requirements.txt). Joblib files run code when loaded: open only the ones from this repository.
