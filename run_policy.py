"""I run my policy on the six ordering rounds of VN2, and a simple rule for comparison.

    python run_policy.py

Before each round I only give a policy what was known at that time: the sales and the stock flags up
to the week before, and its own stock. The costs come from the official simulator, vn2_simulate.py.
"""
from pathlib import Path

import pandas as pd

import vn2_policy
from simple_rule import simple_rule
from vn2_simulate import (ROUNDS, WEEKS, check_order, load, play_week, print_costs, read_table, sales_file,
                          summarize, week_date)


def play_rounds(policy, data):
    """I play the eight weeks and return the six orders and the cost of each week."""
    states, orders = [data["initial"]], []
    for week in range(1, WEEKS + 1):
        if week <= ROUNDS:
            sales = read_table(sales_file(week - 1))     # the sales file published before this round
            in_stock = data["in_stock"][sales.columns]   # I cut the flags of the later weeks
            order = policy(sales, in_stock, data["master"], states[-1])
            order = check_order(order, data["sales"].index, f"Order {week}")
            orders.append(order)
        else:
            # An order placed now would arrive after week 8, so I order nothing.
            order = pd.Series(0, index=data["sales"].index)
        states.append(play_week(states[-1], data["sales"][week_date(week)], order))
    return orders, summarize(states)


def main():
    data = load()
    print("Simple rule")
    print_costs(play_rounds(simple_rule, data)[1])

    print("\nMy policy (this takes a few minutes, because I retrain before every order)")
    orders, weekly = play_rounds(vn2_policy.policy, data)
    print_costs(weekly)

    # I save my six orders in the VN2 format.
    folder = Path("orders")
    folder.mkdir(exist_ok=True)
    for week, order in enumerate(orders, start=1):
        order.to_frame().to_csv(folder / f"Week {week} - {week_date(week)} - Order.csv")


if __name__ == "__main__":
    main()
