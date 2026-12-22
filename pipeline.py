"""MMM training pipeline orchestrated with Prefect.

Chain: validate -> load -> train -> evaluate -> register -> optimize.
The model logic itself lives in data.py, model.py, evaluation.py, and
optimization.py and is unchanged. Registration creates a new Registry
version but does NOT switch the champion alias: promotion stays manual,
after a human reviews the evaluation metrics.
"""

import os

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from prefect import flow, task

from data import load_data, prepare_data
from model import save_model, train_model
from evaluation import predict_and_evaluate
from optimization import optimize_budget

mlflow.set_tracking_uri("sqlite:///mlflow.db")

EXPECTED_COLUMNS = [
    "week",
    "channel_1",
    "channel_2",
    "channel_3",
    "extra_1",
    "extra_2",
    "target",
]
SPEND_COLUMNS = ["channel_1", "channel_2", "channel_3"]


@task
def validate_data(csv_path=None):
    """Fail fast on bad input data, before any training happens.

    Checks: expected columns present, no missing values, spend not
    negative. A channel that spent 0 for the whole window is only a
    warning (it may legitimately be paused), not a failure.
    """
    csv_path = csv_path or os.environ.get("MMM_DATA_CSV", "data/mmm_data.csv")
    df = pd.read_csv(csv_path)

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in {csv_path}: {missing_cols}")

    if df[EXPECTED_COLUMNS].isna().any().any():
        bad = df[EXPECTED_COLUMNS].columns[df[EXPECTED_COLUMNS].isna().any()].tolist()
        raise ValueError(f"Missing values in columns: {bad}")

    for col in SPEND_COLUMNS:
        if (df[col] < 0).any():
            raise ValueError(f"Negative spend in {col}: min={df[col].min()}")
        if (df[col] == 0).all():
            print(f"WARNING: {col} spent 0 for the whole window (paused?)")

    print(f"Data validation passed: {len(df)} rows from {csv_path}")
    return csv_path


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
def register(mmm):
    """Save the model and register a new Registry version.

    Does not move the champion alias: a human promotes after review.
    Must run inside an active MLflow run.
    """
    save_model(mmm, "mmm_model.pkl")
    mlflow.log_artifact("mmm_model.pkl", artifact_path="model")
    run_id = mlflow.active_run().info.run_id

    client = MlflowClient()
    try:
        client.create_registered_model("optimix-mmm")
    except Exception:
        pass

    result = client.create_model_version(
        name="optimix-mmm",
        source=f"runs:/{run_id}/model",
        run_id=run_id,
    )
    print(f"Registered optimix-mmm version {result.version} from run {run_id}")
    return result.version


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
    validate_data()
    prepared_data = load()
    # Keep train + evaluate + register inside one MLflow run, same as
    # test-mmm.py, so params, metrics and the model artifact land in
    # the same Run.
    with mlflow.start_run():
        mmm = train(prepared_data)
        evaluate(mmm, prepared_data)
        register(mmm)
    optimize(mmm, prepared_data)


if __name__ == "__main__":
    mmm_pipeline()
