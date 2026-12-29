"""My ordering policy for the VN2 Inventory Planning Challenge.

I built this policy to answer one question every week: how many units of each product should I
order now, knowing that they reach the shelf two weeks later?

My approach has four steps:
1. I forecast the mean demand of the next three weeks with LightGBM. The order arrives in the third.
2. I turn each mean into a full probability distribution, because the cost depends on the uncertainty.
3. I simulate the shelf until the order arrives, lost sales included.
4. I order the quantile of the arrival week's need that gave the lowest cost in my backtests.

To run it on the six rounds:
    python run_policy.py
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import nbinom

# ---------------------------------------------------------------------------
# Settings. I chose all of them on sales up to 2024-04-08, before round 1.
# ---------------------------------------------------------------------------

# This is the probability of covering the arrival week that I aim for, for orders 1 to 6.
# The textbook newsvendor answer is 1 / (1 + 0.2) = 0.833. I aim lower because leftover stock keeps
# costing money in the following weeks. My last order has no scored week after it, so I use 0.833.
TARGET = [0.76, 0.76, 0.76, 0.76, 0.79, 0.833]

# I use these numbers for the spread of demand: size = exp(a + b * log(mean) + c * log(variability)).
# There is one (a, b, c) per forecast horizon, and backtest.py shows how I fitted them.
DISPERSION = [(0.973, 0.768, -0.994), (0.929, 0.738, -0.983), (0.907, 0.749, -1.006)]

PATHS = 2000          # how many demand scenarios I simulate per product
HISTORY = 157         # weeks of sales known before round 1; I use it to work out the current round
HALF_LIFE = 78        # a training row that is 78 weeks old counts half as much as a new one
FIRST_ORIGIN = 26     # I start training here, so that every row has half a year of history behind it
MIN_AGE = 8           # I skip products until 8 weeks after their first sale

# These are the LightGBM settings that my three models share. The fixed seed makes my runs repeatable.
BASE = dict(learning_rate=0.03, min_data_in_leaf=60, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5,
            verbose=-1, seed=1, num_threads=4, deterministic=True, force_row_wise=True)

# I average three models, because the average was slightly cheaper in my backtests than any single one.
# Each line holds the parameters of a model and its number of trees.
MODELS = [
    (dict(objective="poisson", num_leaves=15, feature_fraction=0.5), 300),
    (dict(objective="poisson", num_leaves=31, feature_fraction=0.3), 600),
    (dict(objective="tweedie", tweedie_variance_power=1.3, num_leaves=31, feature_fraction=0.5), 600),
]

# I use these product levels to share seasonality between similar products.
SEASON_GROUPS = ("Product", "ProductGroup", "Division", "Department", "DepartmentGroup")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def row_mean(a):
    """I average each row and ignore the missing weeks, without a warning for empty rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(a, axis=1)


def group_sum(values, codes):
    """I sum the rows of each group, then give every row the total of its group."""
    total = np.zeros((codes.max() + 1,) + values.shape[1:])
    np.add.at(total, codes, values)
    return total[codes]


def encode_groups(master):
    """I turn the hierarchy columns into integer codes, one array per column."""
    columns = ["ProductGroup", "Division", "Department", "DepartmentGroup", "StoreFormat", "Format"]
    groups = {c: master[c].astype("category").cat.codes.values for c in columns}
    groups["Store"] = pd.factorize(master.index.get_level_values("Store"))[0]
    groups["Product"] = pd.factorize(master.index.get_level_values("Product"))[0]
    return groups


def recent_level(demand, t):
    """My estimate of the current weekly level: the 26-week mean, pulled a little towards the
    52-week mean. I express most features relative to it, so one model can learn from slow and
    fast sellers together."""
    half_year = demand[:, max(0, t - 25):t + 1]
    full_year = demand[:, max(0, t - 51):t + 1]
    n = np.isfinite(half_year).sum(axis=1)
    short, long = np.nan_to_num(row_mean(half_year)), np.nan_to_num(row_mean(full_year))
    return np.maximum((short * n + long * 4) / (n + 4), 0.1)


def variability(demand):
    """Variance over mean in the last year. I add 1 to both so that slow sellers stay stable."""
    last_year = demand[:, -52:]
    mean = row_mean(last_year)
    variance = row_mean((last_year - mean[:, None]) ** 2)
    return (np.nan_to_num(variance) + 1) / (np.nan_to_num(mean) + 1)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def make_features(sales, in_stock, dates, groups, t, h):
    """I describe every product at the end of week t, to forecast week t + h.
    I only read columns up to t here, so no future sales can leak into a forecast."""
    n = len(sales)
    # When a product was out of stock I treat the week as missing: its sales do not show the demand.
    demand = np.where(in_stock, sales, np.nan)
    known = np.nan_to_num(demand)
    level = recent_level(demand, t)
    half_year = demand[:, max(0, t - 25):t + 1]
    last_13 = demand[:, t - 12:t + 1]
    f = {"log_level": np.log(level)}

    # Recent sales, relative to the level.
    for lag in range(6):
        f[f"lag_{lag}"] = demand[:, t - lag] / level
    for weeks in (2, 4, 8, 13, 52):
        f[f"mean_{weeks}"] = row_mean(demand[:, max(0, t - weeks + 1):t + 1]) / level

    # How irregular the product is.
    spread = row_mean((half_year - row_mean(half_year)[:, None]) ** 2)
    f["std_26"] = np.nan_to_num(np.sqrt(spread)) / level
    f["zero_share_13"] = row_mean(np.where(np.isnan(last_13), np.nan, last_13 == 0))
    f["max_26"] = np.nan_to_num(half_year).max(axis=1) / level

    # Age, time since the last sale, and recent stockouts.
    sold = known[:, :t + 1] > 0
    f["weeks_since_sale"] = np.where(sold.any(axis=1), np.argmax(sold[:, ::-1], axis=1), 99)
    f["age"] = np.where(sold.any(axis=1), t - np.argmax(sold, axis=1), 0)
    f["out_of_stock_now"] = (~in_stock[:, t]).astype(float)
    f["out_of_stock_13"] = (~in_stock[:, t - 12:t + 1]).mean(axis=1)

    # Seasonality: I compare the same week one and two years ago with the months around it, first
    # for the product itself, then for its groups, which are less noisy.
    for years, offset in ((1, 52), (2, 104)):
        c = t + h - offset                       # the column of the same week, years ago
        available = c >= 1
        low, high = max(0, c - 20), min(t, c + 20)
        if years == 1:
            usual = np.maximum(np.nan_to_num(row_mean(demand[:, low:high + 1])), 0.1) if available else None
            for shift in (-1, 0, 1):             # the week before and after too, as events move
                f[f"last_year_{shift}"] = demand[:, c + shift] / usual if available else np.full(n, np.nan)
        for name in SEASON_GROUPS:
            if available:
                same_weeks = group_sum(known[:, c - 1:c + 2], groups[name])
                usual_group = group_sum(known[:, low:high + 1], groups[name]).mean(axis=1) + 0.5
            f[f"season_{years}_{name}"] = same_weeks[:, 1] / usual_group if available else np.full(n, np.nan)
            if years == 1:
                f[f"season_3w_{name}"] = same_weeks.mean(axis=1) / usual_group if available else np.full(n, np.nan)
        total = known[:, c].sum() / known[:, low:high + 1].sum(axis=0).mean() if available else np.nan
        f[f"season_{years}_all"] = np.full(n, total)

    # Momentum: are the last 3 weeks of the group above its half-year mean?
    for name in ("Product", "Store", "ProductGroup", "Department"):
        recent = group_sum(known[:, max(0, t - 25):t + 1], groups[name])
        f[f"momentum_{name}"] = recent[:, -3:].mean(axis=1) / (recent.mean(axis=1) + 0.3)

    # The calendar of the week I forecast, and where the product belongs.
    target_week = dates[t] + pd.Timedelta(weeks=h)
    f["week_of_year"] = np.full(n, target_week.dayofyear / 7.0)
    f["month"] = np.full(n, target_week.month)
    for name in ("Department", "DepartmentGroup", "StoreFormat", "Format"):
        f[name] = groups[name].astype(float)
    return pd.DataFrame(f).astype("float32"), level


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------

def training_table(sales, in_stock, dates, groups, last, h):
    """I build one training row per product and past week, and never use a week after `last`."""
    features, targets, levels, weeks = [], [], [], []
    for t in range(FIRST_ORIGIN, last - h + 1):
        x, level = make_features(sales, in_stock, dates, groups, t, h)
        # I only learn from weeks with stock, and from products that are not brand new.
        keep = in_stock[:, t + h] & (x["age"].values >= MIN_AGE)
        features.append(x[keep])
        targets.append(sales[keep, t + h])
        levels.append(level[keep])
        weeks.append(np.full(keep.sum(), t))
    return pd.concat(features, ignore_index=True), *map(np.concatenate, (targets, levels, weeks))


def fit_models(table, last, base=BASE):
    """I train my three models on the table."""
    x, y, level, week = table
    weight = 0.5 ** ((last - week) / HALF_LIFE)
    models = []
    for params, trees in MODELS:
        # I start each model from the log of the recent level, so the trees only learn a correction.
        data = lgb.Dataset(x, y, weight=weight, init_score=np.log(level))
        models.append(lgb.train({**base, **params}, data, trees))
    return models


def predict_mean(models, x, level):
    """I average the three forecasts and put the recent level back in."""
    forecasts = [np.exp(m.predict(x, raw_score=True)) * level for m in models]
    return np.maximum(np.mean(forecasts, axis=0), 0.02)


def negative_binomial_size(mean, spread, coefficients):
    """The size parameter of my demand distribution. A smaller size means a longer tail."""
    a, b, c = coefficients
    return np.exp(np.clip(a + b * np.log(mean) + c * np.log(spread), -5, 6))


# ---------------------------------------------------------------------------
# Order
# ---------------------------------------------------------------------------

def order_quantity(on_hand, transit_1, transit_2, scenarios, target):
    """I play every demand scenario until the order arrives, then choose the quantity.

    scenarios: three arrays (products x scenarios), the demand of the next three weeks."""
    left = np.maximum(on_hand[:, None] + transit_1[:, None] - scenarios[0], 0)   # end of the first week
    left = np.maximum(left + transit_2[:, None] - scenarios[1], 0)               # end of the second week
    # What I still need in the arrival week, once I have used the stock that is left.
    need = scenarios[2] - left
    return np.maximum(np.quantile(need, target, axis=1, method="inverted_cdf"), 0)


def policy(sales, in_stock, master, state):
    """The function that run_policy.py calls before each round. It returns my 599 orders."""
    s = sales.values.astype(float)
    k = in_stock.values.astype(bool)
    dates = pd.to_datetime(sales.columns)
    groups = encode_groups(master)
    last = s.shape[1] - 1                   # the last week I know
    round_index = s.shape[1] - HISTORY      # 0 for the first order, 5 for the last
    spread = variability(np.where(k, s, np.nan))
    rng = np.random.default_rng(round_index)

    scenarios = []
    for h in (1, 2, 3):
        # I retrain every round, so that each forecast uses the newest sales.
        models = fit_models(training_table(s, k, dates, groups, last, h), last)
        mean = predict_mean(models, *make_features(s, k, dates, groups, last, h))
        size = negative_binomial_size(mean, spread, DISPERSION[h - 1])
        draws = rng.random((len(s), PATHS))
        scenarios.append(nbinom.ppf(draws, size[:, None], (size / (size + mean))[:, None]))

    on_hand, transit_1, transit_2 = (state[c].values.astype(float)
                                     for c in ("End Inventory", "In Transit W+1", "In Transit W+2"))
    orders = order_quantity(on_hand, transit_1, transit_2, scenarios, TARGET[round_index])
    return pd.Series(orders.astype(int), index=sales.index)
