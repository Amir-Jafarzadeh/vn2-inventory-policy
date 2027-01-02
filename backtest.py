"""How I tested and tuned my policy, using only the sales known before round 1.

I simulate the VN2 rules on the past: six weekly orders, a two-week lead time, and the
cost of weeks 3 to 8. I start a new window every two weeks, which gives 27 overlapping windows.

The file has five parts:
1. I load the history.
2. I forecast each past week, using only the sales known at that time.
3. I fit how much the real demand varies around my forecasts.
4. I simulate the shelf, week by week, in each window.
5. I compare several targets, then compare my policy with a simple rule.

To run it (it takes a few minutes):
    python backtest.py

I never open the sales files of weeks 1 to 8 here.
"""
# I use this to train several forecasts at the same time.
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import nbinom

# I import my real policy instead of copying it, so I test the same code that places my orders.
import vn2_policy as mine
from simple_rule import simple_rule

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Weeks are column numbers in the sales table: 0 is the first week and 156 is the last one I know.
FIRST = 96                        # the first week I forecast from; the weeks before it are for training
REFIT = 8                         # I retrain every 8 weeks here (before every order in run_policy.py)
STARTS = range(FIRST, 149, 2)     # the start of each window
                                  # the last window starts in week 148 and ends in week 156
SCENARIOS = 500                   # demand scenarios per product; fewer than in my policy, to save time
HOLDING, SHORTAGE = 0.2, 1.0      # EUR per unit left at the end of a week, EUR per lost sale


# ---------------------------------------------------------------------------
# 1. I load the history
# ---------------------------------------------------------------------------

# One row is one product in one store, so I need both columns to identify it.
INDEX = ["Store", "Product"]

sales = pd.read_csv("Data/Week 0 - 2024-04-08 - Sales.csv").set_index(INDEX)
# This file also holds the flags of later weeks. I keep only the weeks of my sales table.
in_stock = pd.read_csv("Data/Week 0 - In Stock.csv").set_index(INDEX)[sales.columns]
# The product hierarchy, which I use to share seasonality between similar products.
master = pd.read_csv("Data/Week 0 - Master.csv").set_index(INDEX)

# I work with plain arrays (products x weeks), because they are much faster than tables.
# S holds the sales and K is True when the product was in stock.
S, K = sales.values.astype(float), in_stock.values.astype(bool)
# When a product was out of stock its sales do not show the demand, so I mark the week as missing.
DEMAND = np.where(K, S, np.nan)
DATES = pd.to_datetime(sales.columns)
GROUPS = mine.encode_groups(master)
WEEKS = S.shape[1]                # 157 weeks of history


# ---------------------------------------------------------------------------
# 2. I forecast each past week
# ---------------------------------------------------------------------------

def forecast_block(job):
    """I train on the weeks up to `start`, then forecast from the next 8 weeks.

    job: the last training week, and the horizon h (1, 2 or 3 weeks ahead).
    I return the mean demand of every product, stored under the key (week I forecast from, horizon)."""
    start, h = job
    # I run four of these jobs at once, so I give each one a single thread.
    base = {**mine.BASE, "num_threads": 1}
    # I stop the training table at `start`, so the models never see the weeks they will forecast.
    models = mine.fit_models(mine.training_table(S, K, DATES, GROUPS, start, h), start, base)
    # The models stay the same for 8 weeks, but the features of each week t use all sales up to t.
    return {(t, h): mine.predict_mean(models, *mine.make_features(S, K, DATES, GROUPS, t, h))
            for t in range(start, min(start + REFIT, WEEKS))}


# ---------------------------------------------------------------------------
# 3. I fit how much demand varies
# ---------------------------------------------------------------------------

def fit_dispersion(means, spreads, h):
    """I fit the spread of demand by maximum likelihood on the forecasts above.

    A mean is not enough to choose an order: I also need to know how far demand can go above it.
    I fit one set of three numbers per horizon, and I copied the results into DISPERSION in
    vn2_policy.py. I fit them on the same weeks that I test on, which helps my policy a little. With
    only three numbers for about 35,000 observations, I expect the effect to be small."""
    # I stop h weeks before the end, because I need the real sales to compare with each forecast.
    origins = range(FIRST, WEEKS - h)
    # I put all products and weeks in one long list: what was sold, what I forecast, how irregular it was.
    y = np.concatenate([S[:, t + h] for t in origins])
    mean = np.concatenate([means[t, h] for t in origins])
    spread = np.concatenate([spreads[t] for t in origins])

    def loss(coefficients):
        # This is the negative log-likelihood of a negative binomial distribution. It is low when the
        # sales I observed are likely under my forecast. I leave out the terms that do not change.
        r = mine.negative_binomial_size(mean, spread, coefficients)
        return -np.mean(gammaln(y + r) - gammaln(r) + r * np.log(r / (r + mean)) + y * np.log(mean / (r + mean)))

    # Nelder-Mead needs no derivatives and works well with three numbers. The list is my first guess.
    return minimize(loss, [0, 0.5, -0.5], method="Nelder-Mead").x


# ---------------------------------------------------------------------------
# 4. I simulate the shelf
# ---------------------------------------------------------------------------

def play_window(start, choose_order):
    """I play one eight-week window and return the cost of weeks 3 to 8.

    choose_order: the function that decides the order. I pass it as an argument, so that my policy and
    the simple rule face exactly the same start, the same demand and the same costs."""
    # I do not know the real stock of the past, so I start from a stock close to the real first state.
    # That is 1.3 weeks of average sales on the shelf, nothing arriving next week, and one week of
    # sales arriving the week after.
    usual = np.nan_to_num(mine.row_mean(DEMAND[:, start - 12:start + 1]))
    on_hand, transit_1, transit_2 = np.round(1.3 * usual), np.zeros(len(S)), np.round(usual)
    cost = 0.0
    for week in range(8):
        # t is the last week I know when I place the order. The week I then play is t + 1.
        t = start + week
        # I place six orders. A seventh or eighth order would arrive after the window ends.
        order = choose_order(t, week, on_hand, transit_1, transit_2) if week < 6 else np.zeros(len(S))
        # The week starts: the delivery that was one week away is now on the shelf.
        shelf, demand = on_hand + transit_1, S[:, t + 1]
        # I can only sell what is on the shelf. The rest of the demand is lost, not postponed.
        sold = np.minimum(shelf, demand)
        # The week ends: I keep what is left, the other delivery moves one week closer, and my new
        # order joins the queue. This is what creates the two-week lead time.
        on_hand, transit_1, transit_2 = shelf - sold, transit_2, order
        # My first order only arrives in the third week, so no policy can change the first two weeks.
        # I do not count them, as in the VN2 score.
        if week >= 2:
            cost += HOLDING * on_hand.sum() + SHORTAGE * (demand - sold).sum()
    return cost


def simple_order(cover):
    """The simple rule, on the same windows, so that I compare like with like.

    cover: how many weeks of average sales the rule orders up to."""
    def choose(t, week, on_hand, transit_1, transit_2):
        # The rule expects the same table as the official simulator, so I rebuild it here.
        state = pd.DataFrame({"End Inventory": on_hand, "In Transit W+1": transit_1,
                              "In Transit W+2": transit_2}, index=sales.index)
        # I only show it the weeks up to t, the same information that my policy has.
        order = simple_rule(sales.iloc[:, :t + 1], in_stock.iloc[:, :t + 1], master, state, cover)
        return order.values.astype(float)
    return choose


# ---------------------------------------------------------------------------
# 5. I compare the targets and the rules
# ---------------------------------------------------------------------------

def main():
    # One job per training date and horizon. I run four at a time and collect all forecasts in one dict.
    jobs = [(start, h) for start in range(FIRST, WEEKS, REFIT) for h in (1, 2, 3)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        means = {key: value for block in pool.map(forecast_block, jobs) for key, value in block.items()}

    # How irregular each product was in the year before each week, and the fit that uses it.
    spreads = {t: mine.variability(DEMAND[:, :t + 1]) for t in range(FIRST, WEEKS)}
    coefficients = [fit_dispersion(means, spreads, h) for h in (1, 2, 3)]
    print("Dispersion coefficients:", [tuple(float(x) for x in np.round(c, 3)) for c in coefficients])

    # I draw the demand scenarios once, so every target below faces the same ones.
    # Otherwise a target could look better only because its random draws were lucky. The fixed seed
    # gives me the same result each time I run this file.
    rng = np.random.default_rng(0)
    scenarios = {}
    for t in range(FIRST, max(STARTS) + 6):
        scenarios[t] = []
        for h in (1, 2, 3):
            size = mine.negative_binomial_size(means[t, h], spreads[t], coefficients[h - 1])
            # I draw random numbers between 0 and 1, then read the demand at that point of the
            # distribution. For example, 0.9 gives a demand that is only exceeded about 10% of the time.
            draws = rng.random((len(S), SCENARIOS))
            scenarios[t].append(nbinom.ppf(draws, size[:, None], (size / (size + means[t, h]))[:, None]))

    def costs(targets):
        """The cost of my policy in each of the 27 windows, for one list of six targets."""
        return np.array([play_window(start, lambda t, week, a, b, c: mine.order_quantity(
            a, b, c, scenarios[t], targets[week])) for start in STARTS])

    # A target is the probability of covering the arrival week. I try constant targets first: a low one,
    # a middle one and the textbook 0.833. Then I try lists that rise for the last orders, because
    # leftover stock has fewer weeks left to cost money. The costs around my choice are very close, so
    # I know that the result does not depend on one exact number.
    print("\nMean cost of a window, by target for orders 1 to 6:")
    for targets in ([0.70] * 6, [0.76] * 6, [0.833] * 6,
                    [0.74] * 4 + [0.78, 0.833], mine.TARGET, [0.78] * 4 + [0.80, 0.833], [0.80] * 5 + [0.833]):
        note = "   <- my choice" if targets == mine.TARGET else ""
        print(f"  {targets}: {costs(targets).mean():,.0f} EUR{note}")

    # Last, I compare my policy with the simple rule. I try three stock levels for the rule, so that I do
    # not beat it only because I picked a bad one.
    my_costs = costs(mine.TARGET)
    print(f"\nMy policy: {my_costs.mean():,.0f} EUR")
    for cover in (3, 3.5, 4):
        simple = np.array([play_window(start, simple_order(cover)) for start in STARTS])
        print(f"Simple rule, {cover} weeks of stock: {simple.mean():,.0f} EUR. "
              f"My policy is cheaper in {(my_costs < simple).sum()} of {len(simple)} windows.")


if __name__ == "__main__":
    main()
