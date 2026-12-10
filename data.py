"""Load MMM input data from CSV and prepare chronological train/test arrays.

Expected data shapes:
    media_data:     (n_time_periods, n_media_channels)
    extra_features: (n_time_periods, n_extra_features)
    target:         (n_time_periods,)
    costs:          (n_media_channels,)
"""

from pathlib import Path

import pandas as pd
import jax.numpy as jnp
from lightweight_mmm import preprocessing


DATA_DIR = Path("data")
DATA_FILE = "mmm_data.csv"
COST_FILE = "media_costs.csv"


def load_data(data_dir=DATA_DIR):
    """Load CSV files and return arrays in LightweightMMM's expected shapes."""
    data_dir = Path(data_dir)
    frame = pd.read_csv(data_dir / DATA_FILE)
    costs_frame = pd.read_csv(data_dir / "media_costs.csv")

    media_cols = [c for c in frame.columns if c.startswith("channel_")]
    extra_cols = [c for c in frame.columns if c.startswith("extra_")]

    media_data = frame[media_cols].to_numpy(dtype=float)
    extra_features = frame[extra_cols].to_numpy(dtype=float)
    target = frame["target"].to_numpy(dtype=float)
    costs = costs_frame["cost"].to_numpy(dtype=float)

    if media_data.shape[1] != len(costs):
        raise ValueError("The number of media columns must match the number of costs.")

    return media_data, extra_features, target, costs


def prepare_data(media_data, extra_features, target, costs, test_fraction=0.10):
    """Chronologically split data and fit scalers on training data only."""
    media_data = jnp.asarray(media_data)
    extra_features = jnp.asarray(extra_features)
    target = jnp.asarray(target)
    costs = jnp.asarray(costs)

    n_periods = media_data.shape[0]
    split_point = n_periods - int(n_periods * test_fraction)

    if split_point <= 0 or split_point >= n_periods:
        raise ValueError("test_fraction must leave non-empty train and test sets.")

    media_train_raw = media_data[:split_point, :]
    extra_train_raw = extra_features[:split_point, :]
    target_train_raw = target[:split_point]

    media_test = media_data[split_point:, :]
    extra_test_raw = extra_features[split_point:, :]
    target_test_raw = target[split_point:]

    media_scaler = preprocessing.CustomScaler(divide_operation=jnp.mean)
    extra_scaler = preprocessing.CustomScaler(divide_operation=jnp.mean)
    target_scaler = preprocessing.CustomScaler(divide_operation=jnp.mean)
    cost_scaler = preprocessing.CustomScaler(divide_operation=jnp.mean)

    media_train = media_scaler.fit_transform(media_train_raw)
    extra_train = extra_scaler.fit_transform(extra_train_raw)
    target_train = target_scaler.fit_transform(target_train_raw)
    scaled_costs = cost_scaler.fit_transform(costs)

    # Transform test features using scalers fitted on training data.
    extra_test = extra_scaler.transform(extra_test_raw)

    return {
        "media_train": media_train,
        "extra_train": extra_train,
        "target_train": target_train,
        "media_test": media_test,
        "extra_test": extra_test,
        "target_test": target_test_raw,
        "target_test_scaled": target_scaler.transform(target_test_raw),
        "scaled_costs": scaled_costs,
        "media_scaler": media_scaler,
        "extra_scaler": extra_scaler,
        "target_scaler": target_scaler,
        "cost_scaler": cost_scaler,
        "split_point": split_point,
        "n_periods": n_periods,
    }
