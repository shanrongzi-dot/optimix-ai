"""Model prediction and evaluation metrics: R-squared and MAPE."""

import mlflow
import numpy as np


def r2_score(y_true, y_pred):
    """Conventional out-of-sample R² based on point predictions."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if np.isclose(ss_tot, 0):
        return float("nan")
    return float(1 - ss_res / ss_tot)


def mape(y_true, y_pred):
    """Mean absolute percentage error, expressed as a percentage.

    Actual observations equal to zero are excluded because percentage error
    is undefined for those observations.
    """
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    nonzero = y_true != 0
    if not np.any(nonzero):
        return float("nan")
    return float(
        np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
    )


def predict_and_evaluate(model, prepared_data):
    """Predict held-out periods and print R²/MAPE in original KPI units.

    LightweightMMM's predict() receives target_scaler so predictions are
    returned on the original target scale. The held-out target is inverse-
    transformed with the same training-fitted scaler.
    """
    prediction_samples = model.predict(
        media=prepared_data["media_test"],
        extra_features=prepared_data["extra_test"],
        target_scaler=prepared_data["target_scaler"],
    )
    prediction_samples = np.asarray(prediction_samples)
    y_pred = np.mean(prediction_samples, axis=0)

    y_true = np.asarray(
        prepared_data["target_scaler"].inverse_transform(
            prepared_data["target_test_scaled"]
        )
    )

    results = {
        "prediction_samples": prediction_samples,
        "y_true": y_true,
        "y_pred": y_pred,
        "r2": r2_score(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }

    mlflow.log_metric("test_r2", results["r2"])
    mlflow.log_metric("test_mape", results["mape"])

    print(f"Test R²:  {results['r2']:.4f}")
    print(f"Test MAPE: {results['mape']:.2f}%")
    return results


def print_model_summary(model):
    """Print LightweightMMM posterior parameter/convergence summary."""
    model.print_summary()
