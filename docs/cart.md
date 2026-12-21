# Cart: which add-on goes with this order?

The third task of version 2. Code: [`src/features/cart.py`](../src/features/cart.py),
[`src/models/cart_models.py`](../src/models/cart_models.py), [`src/pipelines/cart.py`](../src/pipelines/cart.py).
Results: [`outputs/cart/report.json`](../outputs/cart/report.json).

```bash
python -m src.pipelines.cart --jobs 2         # about 7 minutes on a laptop CPU, two test quarters at a time
python -m src.visualization.cart_figures
```

## The question and the data

Since accessories and clothing went on sale online on 2012-12-28, four out of five online orders hold more than one
product. Each accessory or garment in those orders is hidden in turn, and the models have to name it from the rest of
the order. That gives 40,415 examples from 17,338 orders, with 27 add-ons to choose from.

Choices made before training anything:

- **Items are product models**, such as "Water Bottle" or "Sport-100", not sizes or colors.
- **Bikes are context, never the answer.** They tell a lot about what goes with them, but nobody adds one to a cart
  of bottles.
- **The cart is a set.** In 69% of the common pairs of add-ons, the warehouse writes both products in the same line order
  more than 95% of the time. Line numbers come from the system, not from the customer, so they are not used.
- **The data ends on 2013-12-31.** January 2014 has no bike sales.
- **Past purchases are those from earlier days only.** Tests check that same-day and later orders never reach an example.

## How it is evaluated

A backtest on three test quarters, starting on 2013-04-01, 2013-07-01 and 2013-10-01. For each one, the models learn from
the orders before it. The last 28 days before the quarter are for validation: a first fit on the earlier orders sets the
number of epochs or trees, and the model is refitted on every order before the quarter. Networks run with three seeds.
Add-ons already in the cart are never suggested, by any model.

| Model | What it is |
| --- | --- |
| Best sellers | The add-ons sold most often |
| Also bought together | For each cart item, the share of orders with it that also hold the candidate, averaged over the cart |
| Logistic regression | Multinomial, on cart, past purchases and customer profile |
| Gradient boosting | On the same inputs |
| Embeddings, cart only | Keras: a 16-number vector per item, averaged over the cart, then 64 ReLU units and 20% dropout |
| Embeddings, cart + customer | The same vectors also averaged over past purchases, joined with the profile |

The served network is the one with the better mean validation reciprocal rank: cart only (0.688 against 0.686).

## Results

Mean over the three test quarters, range in brackets. "Hit rate" is how often the hidden add-on is among the suggestions.

| Model | Hit rate, 1 suggestion | Hit rate, 3 suggestions | Mean reciprocal rank |
| --- | --- | --- | --- |
| Best sellers | 0.176 | 0.354 (0.333-0.366) | 0.326 |
| Also bought together | 0.434 | 0.693 (0.685-0.697) | 0.598 |
| Logistic regression | 0.542 | 0.797 (0.779-0.818) | 0.689 |
| **Embeddings, cart only (served)** | 0.541 | 0.809 (0.803-0.820) | 0.694 |
| Embeddings, cart + customer | 0.548 | 0.814 (0.793-0.842) | 0.699 |
| Gradient boosting | **0.564** | **0.819** (0.796-0.846) | **0.709** |

On the last quarter (12,048 examples), the served network's hit rate with 3 suggestions minus each other model's.
Bootstrap of 1,000 resamples of whole customers, seed 0:

| Served network minus | Difference | 95% interval |
| --- | --- | --- |
| Best sellers | +0.456 | +0.448 to +0.465 |
| Also bought together | +0.126 | +0.118 to +0.134 |
| Logistic regression | +0.004 | -0.002 to +0.010 |
| Embeddings, cart + customer | -0.022 | -0.027 to -0.017 |
| Gradient boosting | -0.024 | -0.030 to -0.019 |

![Hit rate and reciprocal rank of each model on the three test quarters](../outputs/cart/figures/backtest.png)

![Hit rate as more suggestions are shown](../outputs/cart/figures/hits.png)

What the served network suggests:

| Cart | First suggestions |
| --- | --- |
| Touring Tire | Touring Tire Tube |
| Mountain Bottle Cage | Water Bottle |
| Road-750 bike, Water Bottle | Road Bottle Cage |
| Mountain-200 bike | Sport-100 helmet, Patch kit, Fender Set - Mountain |

## What this says

- **The network is well past the rule shops use.** With three suggestions it names the hidden add-on 81% of the time,
  against 69% for "also bought together". The rule averages over the cart one item at a time; the learned models can read
  the cart as a whole.
- **It is not the best model.** Gradient boosting is ahead on the mean and on the last two quarters, and logistic
  regression ties the network on the last one. With 40 items and 27 answers, a table of zeros and ones is enough:
  embeddings pay off with catalogues too large for that.
- **Validation chose the smaller network, and the test quarters prefer the larger one.** Cart only wins validation because
  of the first quarter, which has the fewest orders. On the last quarter both validation and test favor cart + customer, by
  2 points of hit rate. The rule was fixed beforehand and is kept: changing it now would be choosing on the test data. The
  smaller network also needs no personal data. With more history, the choice should be made again.
- **The customer matters most when the cart says little.** With one item in the cart, adding past purchases and profile
  lifts the hit rate from 0.680 to 0.745 on the last quarter. With two or more, the difference is under 1 point.

## One correction along the way

In a first run, the cart-only network reached the limit of 200 epochs in 5 of its 9 fits, so it stopped before it had
finished learning. The learning rate went from 0.001 to 0.003, chosen on validation rows of the first two quarters, and the
limit to 500. No fit reaches it now. The results moved by less than 0.003 on every mean, and the test results of the first
run had already been seen.

## Limitations

- Hiding an item from a finished order is not the same as watching a cart fill up. The rest of the order may include
  things added later.
- A hit means the customer bought the add-on without any suggestion. Whether suggesting it sells more can only be measured
  with an experiment.
- Orders with one product are left out: there is nothing to hide. The models say nothing about whether a customer wants an
  add-on at all.
- One fictional company with 27 add-ons, and three quarters of the same year.
