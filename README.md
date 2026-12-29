# My ordering policy for the VN2 Inventory Planning Challenge

I built a weekly ordering policy for 599 products in the stores of a retail chain. It forecasts demand
with LightGBM, simulates the shelf until each order arrives, and orders the quantity that balances lost
sales against leftover stock.

In the official simulator, my policy costs **3,630 €**. That is **13% less than a simple reordering rule**
(4,174 €), which orders up to three weeks of average sales.

## The problem

VN2 is an inventory planning challenge organised by Nicolas Vandeput (SupChains). The rules are simple, but
the decision is not:

- I place one order per week for six weeks. Each order reaches the shelf after two weeks.
- Every unit left at the end of a week costs 0.20 €.
- Every lost sale costs 1 €, and there are no backorders.
- The score is the total cost of weeks 3 to 8.

About 43% of the weekly sales in the history are zero, so a single forecast number is not enough. I need
to know how uncertain each product is.

## Results

| Policy | Cost of weeks 3 to 8 |
|---|---|
| **My policy** | **3,630.2 €** |
| Simple rule | 4,174.4 € |

My policy, week by week:

| Week | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| Holding cost (€) | 292.8 | 347.2 | 326.0 | 335.0 | 397.8 | 492.4 |
| Shortage cost (€) | 320.0 | 380.0 | 307.0 | 216.0 | 117.0 | 99.0 |

With two other random seeds I got 3,656.2 € and 3,670.4 €.

## How my policy works

1. **Forecast.** I train three LightGBM models on all products together and average them. I use recent
   sales, last year's season, group trends and the calendar. I treat weeks without stock as missing,
   because their sales do not show the real demand. I retrain before every order.
2. **Uncertainty.** I turn each forecast into a negative binomial distribution. Its spread depends on the
   sales level and on how irregular the product was in the last year.
3. **Simulation.** For each product I simulate 2,000 demand scenarios over the two weeks before the order
   arrives, including lost sales.
4. **Order.** I order enough to cover the arrival week in about 76% of the scenarios.

### Why 76% and not 83%?

The textbook newsvendor formula gives 1 / (1 + 0.2) = 83%. It looks at one week only. In my backtests,
leftover stock often stayed on the shelf and cost money again in later weeks, so a lower target was
cheaper. I raise it to 79% and 83% for the last two orders, because fewer scored weeks follow them.

## How I tested it

I chose every setting using only sales up to 8 April 2024, the last week before the first order. I simulated
the VN2 rules on 27 overlapping eight-week windows of that history, with an approximate starting stock.

| | Mean cost of a window |
|---|---|
| My policy | 4,153 € |
| Simple rule, 3 weeks of stock | 5,113 € |
| Simple rule, 3.5 weeks of stock | 5,221 € |
| Simple rule, 4 weeks of stock | 5,678 € |

My policy was cheaper in all 27 windows. I then froze it and ran it on the six rounds in the simulator.

## What to keep in mind

- **Six weeks is a short test.** The 27 windows of history are the stronger evidence.
- **My backtest is slightly optimistic,** because I chose my settings on the same 27 windows.

## Run it

```
pip install -r requirements.txt
python run_policy.py  # simulates the six rounds and prints the costs
python backtest.py    # my backtest on the history
```

Each command takes about three to seven minutes on four cores. I used Python 3.13, LightGBM 4.7, NumPy 2.5,
pandas 3.0 and SciPy 1.18. Other versions may change the score slightly.

## Files

| File | What it is | Author |
|---|---|---|
| `vn2_policy.py` | My policy: features, forecasts and orders | me |
| `run_policy.py` | Runs my policy on the six rounds in the simulator | me |
| `simple_rule.py` | The simple rule I compare with | me |
| `backtest.py` | My backtest and the tuning of the target | me |
| `orders/` | My six order files, in the VN2 format | me |
| `Data/` | Sales, stock flags, product hierarchy and first state | SupChains |
| `vn2_simulate.py` | The official simulator, unchanged | SupChains |

## Credits and licences

The data and the official simulator come from [SupChains/VN2](https://github.com/SupChains/VN2). I include
them unchanged so that this repository runs on its own. The data is under
[CC BY 4.0](third_party/LICENSE-VN2-DATA) and the simulator is under the
[MIT licence](third_party/LICENSE-VN2-CODE). My own code is under the [MIT licence](LICENSE).

> Vandeput, N. (2025). VN2 Inventory Planning Challenge. Organized by Nicolas Vandeput (SupChains).
> Sponsored by Flieber, Daybreak and SupChains. https://supchains.com/vn2-inventory-competition/
