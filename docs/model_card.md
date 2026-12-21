# Model card

The three networks in [`outputs/models`](../outputs/models), which the app and `src.models.serve` use.

| | Repurchase | Stockout | Cart |
| --- | --- | --- | --- |
| Predicts | An online customer orders again within 90 days | A product in stock reaches zero within 7 days | The add-on missing from an order |
| Network | Dense, 64 and 32 units | LSTM, 32 units, plus window summaries | 16-number item embeddings, averaged, 64 units |
| Inputs | Order history and customer profile | 28 days of movements, price and stock levels | Products in the cart |
| Trained on | 97,501 customer snapshots, January to October 2013 | 107,144 product-days, March 2011 to January 2014 | 40,415 hidden add-ons, December 2012 to December 2013 |
| Test result | ROC AUC 0.809 (0.783 to 0.834) | ROC AUC 0.964 (0.960 to 0.970) | Hit rate 0.809 with 3 suggestions (0.803 to 0.820) |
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
| Repurchase | 40% | 64% |
| Stockout | 66% | 51% |

The repurchase figure is for the first of three seeds. With the other two, 51% and 50% of the top tenth ordered: the very top of
the list is less stable than the ranking as a whole.

The cart network shares out 100% among the add-ons, on the assumption that one is missing. It does not say whether the customer
wants anything else. The app shows the first two between 1% and 99%.

## Personal data and groups

Only the repurchase network uses personal data: income, children, cars, education, occupation, home
ownership, commute and country. `python -m src.evaluation.groups` checks two things
([`groups.json`](../outputs/repurchase/groups.json)).

**Does it need them?** Partly. Mean test ROC AUC is 0.809 as served and 0.735 with orders only. Gender, marital status and age
were inputs at first. They were removed because the network does no better with them (0.804). They are only used below, to
compare groups.

**Does it treat groups alike?** On the last test date, if the 20% of customers with the highest score were contacted:

| Group | Customers | Ordered | Contacted | Buyers reached |
| --- | ---: | ---: | ---: | ---: |
| Women | 7,236 | 18% | 20% | 54% |
| Men | 7,333 | 17% | 20% | 57% |
| Married | 7,896 | 18% | 21% | 56% |
| Single | 6,673 | 18% | 19% | 55% |
| Under 45 | 8,596 | 18% | 20% | 55% |
| 45 to 59 | 4,336 | 18% | 21% | 56% |
| 60 or more | 1,637 | 15% | 16% | 59% |
| Australia | 3,238 | 31% | 39% | 63% |
| Canada | 1,306 | 27% | 46% | 64% |
| France | 1,379 | 13% | 13% | 55% |
| Germany | 1,355 | 16% | 18% | 70% |
| United Kingdom | 1,548 | 23% | 25% | 49% |
| United States | 5,743 | 8% | 4% | 32% |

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
