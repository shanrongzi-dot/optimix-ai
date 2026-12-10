"""Media budget optimization with LightweightMMM."""

import numpy as np
from lightweight_mmm import optimize_media


def optimize_budget(
    model,
    prepared_data,
    budget,
    prices,
    n_time_periods=None,
):
    """Find the optimal channel budget allocation.

    Args:
        model: fitted LightweightMMM instance.
        prepared_data: dictionary returned by data.prepare_data().
        budget: total budget across the optimization horizon.
        prices: price per media unit, one value per media channel.
        n_time_periods: number of future periods; defaults to test horizon.
    """
    if n_time_periods is None:
        n_time_periods = prepared_data["extra_test"].shape[0]

    prices = np.asarray(prices, dtype=float)
    n_channels = prepared_data["media_train"].shape[1]
    if prices.shape != (n_channels,):
        raise ValueError(f"prices must contain exactly {n_channels} values.")

    solution = optimize_media.find_optimal_budgets(
        n_time_periods=n_time_periods,
        media_mix_model=model,
        budget=budget,
        extra_features=prepared_data["extra_test"],
        prices=prices,
    )

    print("Optimal budget allocation per channel:", solution)
    return solution
