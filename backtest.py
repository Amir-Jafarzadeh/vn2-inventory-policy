"""How I tested and tuned my policy, using only the sales known before round 1.

I simulate the VN2 rules on the past: six weekly orders, a two-week lead time, and the
cost of weeks 3 to 8. I start a new window every two weeks, which gives 27 overlapping windows.

    python backtest.py

I never open the sales files of weeks 1 to 8 here.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import nbinom

import vn2_policy as mine
from simple_rule import simple_rule

FIRST = 96                        # the first week I forecast from
REFIT = 8                         # I retrain every 8 weeks here (before every order in run_policy.py)
STARTS = range(FIRST, 149, 2)     # the start of each window
SCENARIOS = 500
HOLDING, SHORTAGE = 0.2, 1.0

INDEX = ["Store", "Product"]
sales = pd.read_csv("Data/Week 0 - 2024-04-08 - Sales.csv").set_index(INDEX)
in_stock = pd.read_csv("Data/Week 0 - In Stock.csv").set_index(INDEX)[sales.columns]  # I cut the later flags
master = pd.read_csv("Data/Week 0 - Master.csv").set_index(INDEX)
S, K = sales.values.astype(float), in_stock.values.astype(bool)
DEMAND = np.where(K, S, np.nan)
DATES = pd.to_datetime(sales.columns)
GROUPS = mine.encode_groups(master)
WEEKS = S.shape[1]


def forecast_block(job):
    """I train on the weeks up to `start`, then forecast from the next 8 weeks."""
    start, h = job
    base = {**mine.BASE, "num_threads": 1}
    models = mine.fit_models(mine.training_table(S, K, DATES, GROUPS, start, h), start, base)
    return {(t, h): mine.predict_mean(models, *mine.make_features(S, K, DATES, GROUPS, t, h))
            for t in range(start, min(start + REFIT, WEEKS))}


def fit_dispersion(means, spreads, h):
    """I fit the spread of demand by maximum likelihood on the forecasts above."""
    origins = range(FIRST, WEEKS - h)
    y = np.concatenate([S[:, t + h] for t in origins])
    mean = np.concatenate([means[t, h] for t in origins])
    spread = np.concatenate([spreads[t] for t in origins])

    def loss(coefficients):
        r = mine.negative_binomial_size(mean, spread, coefficients)
        return -np.mean(gammaln(y + r) - gammaln(r) + r * np.log(r / (r + mean)) + y * np.log(mean / (r + mean)))

    return minimize(loss, [0, 0.5, -0.5], method="Nelder-Mead").x


def play_window(start, choose_order):
    """I play one eight-week window and return the cost of weeks 3 to 8."""
    # I do not know the real stock of the past, so I start from a stock close to the real first state.
    usual = np.nan_to_num(mine.row_mean(DEMAND[:, start - 12:start + 1]))
    on_hand, transit_1, transit_2 = np.round(1.3 * usual), np.zeros(len(S)), np.round(usual)
    cost = 0.0
    for week in range(8):
        t = start + week
        order = choose_order(t, week, on_hand, transit_1, transit_2) if week < 6 else np.zeros(len(S))
        shelf, demand = on_hand + transit_1, S[:, t + 1]
        sold = np.minimum(shelf, demand)
        on_hand, transit_1, transit_2 = shelf - sold, transit_2, order
        if week >= 2:
            cost += HOLDING * on_hand.sum() + SHORTAGE * (demand - sold).sum()
    return cost


def simple_order(cover):
    """The simple rule, on the same windows, so that I compare like with like."""
    def choose(t, week, on_hand, transit_1, transit_2):
        state = pd.DataFrame({"End Inventory": on_hand, "In Transit W+1": transit_1,
                              "In Transit W+2": transit_2}, index=sales.index)
        order = simple_rule(sales.iloc[:, :t + 1], in_stock.iloc[:, :t + 1], master, state, cover)
        return order.values.astype(float)
    return choose


def main():
    jobs = [(start, h) for start in range(FIRST, WEEKS, REFIT) for h in (1, 2, 3)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        means = {key: value for block in pool.map(forecast_block, jobs) for key, value in block.items()}

    spreads = {t: mine.variability(DEMAND[:, :t + 1]) for t in range(FIRST, WEEKS)}
    coefficients = [fit_dispersion(means, spreads, h) for h in (1, 2, 3)]
    print("Dispersion coefficients:", [tuple(float(x) for x in np.round(c, 3)) for c in coefficients])

    # I draw the demand scenarios once, so every target below faces the same ones.
    rng = np.random.default_rng(0)
    scenarios = {}
    for t in range(FIRST, max(STARTS) + 6):
        scenarios[t] = []
        for h in (1, 2, 3):
            size = mine.negative_binomial_size(means[t, h], spreads[t], coefficients[h - 1])
            draws = rng.random((len(S), SCENARIOS))
            scenarios[t].append(nbinom.ppf(draws, size[:, None], (size / (size + means[t, h]))[:, None]))

    def costs(targets):
        return np.array([play_window(start, lambda t, week, a, b, c: mine.order_quantity(
            a, b, c, scenarios[t], targets[week])) for start in STARTS])

    print("\nMean cost of a window, by target for orders 1 to 6:")
    for targets in ([0.70] * 6, [0.76] * 6, [0.833] * 6,
                    [0.74] * 4 + [0.78, 0.833], mine.TARGET, [0.78] * 4 + [0.80, 0.833], [0.80] * 5 + [0.833]):
        note = "   <- my choice" if targets == mine.TARGET else ""
        print(f"  {targets}: {costs(targets).mean():,.0f} EUR{note}")

    my_costs = costs(mine.TARGET)
    print(f"\nMy policy: {my_costs.mean():,.0f} EUR")
    for cover in (3, 3.5, 4):
        simple = np.array([play_window(start, simple_order(cover)) for start in STARTS])
        print(f"Simple rule, {cover} weeks of stock: {simple.mean():,.0f} EUR. "
              f"My policy is cheaper in {(my_costs < simple).sum()} of {len(simple)} windows.")


if __name__ == "__main__":
    main()
