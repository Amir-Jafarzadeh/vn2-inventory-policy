"""The simple rule I compare my policy with: a moving average and a fixed number of weeks of stock."""

AVERAGE = 13   # weeks of sales in the moving average
COVER = 3      # weeks of stock I order up to; backtest.py compares 3, 3.5 and 4


def simple_rule(sales, in_stock, master, state, cover=COVER):
    """I order up to `cover` weeks of average sales, and ignore the weeks without stock."""
    average = sales.where(in_stock).iloc[:, -AVERAGE:].mean(axis=1).fillna(0)
    position = state[["End Inventory", "In Transit W+1", "In Transit W+2"]].sum(axis=1)
    return (average * cover - position).clip(lower=0).round().astype(int)
