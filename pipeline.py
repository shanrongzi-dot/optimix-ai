"""MMM training pipeline orchestrated with Prefect.

Wraps the existing four steps (load -> train -> evaluate -> optimize)
as Prefect tasks. The model logic itself lives in data.py, model.py,
evaluation.py, and optimization.py and is unchanged.
"""

import mlflow
from prefect import flow, task

from data import load_data, prepare_data
from model import train_model
from evaluation import predict_and_evaluate
from optimization import optimize_budget


@task
def load():
    """Load CSV inputs and prepare train/test data."""
    media_data, extra_features, target, costs = load_data()
    prepared_data = prepare_data(media_data, extra_features, target, costs)
    return prepared_data


@task
def train(prepared_data):
    """Fit the LightweightMMM model (logs params to MLflow)."""
    mmm = train_model(prepared_data)
    return mmm


@task
def evaluate(mmm, prepared_data):
    """Predict on the test period and log R²/MAPE to MLflow."""
    results = predict_and_evaluate(mmm, prepared_data)
    return results


@task
def optimize(mmm, prepared_data):
    """Find the optimal budget allocation across channels."""
    optimal_budget = optimize_budget(
        model=mmm,
        prepared_data=prepared_data,
        budget=5.28,
        prices=[0.1, 0.11, 0.12],
    )
    return optimal_budget


@flow
def mmm_pipeline():
    prepared_data = load()
    # Keep train + evaluate inside one MLflow run, same as test-mmm.py,
    # so params and metrics land in the same Run.
    with mlflow.start_run():
        mmm = train(prepared_data)
        evaluate(mmm, prepared_data)
    optimize(mmm, prepared_data)


if __name__ == "__main__":
    mmm_pipeline()
