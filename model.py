"""LightweightMMM compatibility setup, model construction, training, and saving."""

import numpy as np
import pandas as pd
import matplotlib
import jax.numpy as jnp
import numpyro
import arviz
import mlflow

# Compatibility shims retained from the source notebook.
if not hasattr(matplotlib.RcParams, "_get"):
    matplotlib.RcParams._get = lambda self, key: dict.__getitem__(self, key)

if not hasattr(arviz, "r2_score"):
    def _r2_score(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        if y_pred.ndim == 1:
            var_y_est = np.var(y_pred)
            var_e = np.var(y_true - y_pred)
        else:
            var_y_est = np.var(y_pred, axis=1)
            var_e = np.var(y_true - y_pred, axis=1)
        r2 = var_y_est / (var_y_est + var_e)
        return pd.Series([np.mean(r2), np.std(r2)], index=["r2", "r2_std"])
    arviz.r2_score = _r2_score

if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack

# LightweightMMM 0.1.9 compatibility with newer JAX versions.
if not getattr(jnp.where, "_lmmm_patched", False):
    _original_where = jnp.where

    def _where_compat(condition=None, x=None, y=None, *args, **kwargs):
        if args:
            return _original_where(condition, x, y, *args, **kwargs)
        if x is None and y is None and not kwargs:
            return _original_where(condition)
        return _original_where(condition, x, y, **kwargs)

    _where_compat._lmmm_patched = True
    jnp.where = _where_compat

if not getattr(jnp.reshape, "_lmmm_patched", False):
    _original_reshape = jnp.reshape

    def _reshape_compat(a=None, *args, **kwargs):
        newshape = kwargs.pop("newshape", None)
        if newshape is not None:
            return _original_reshape(a, newshape, *args, **kwargs)
        return _original_reshape(a, *args, **kwargs)

    _reshape_compat._lmmm_patched = True
    jnp.reshape = _reshape_compat

from lightweight_mmm.lightweight_mmm import LightweightMMM
from lightweight_mmm import utils


def train_model(
    prepared_data,
    number_warmup=1000,
    number_samples=1000,
    number_chains=2,
    model_name="adstock",
):
    """Fit a LightweightMMM model using the prepared training arrays."""
    numpyro.set_host_device_count(number_chains)

    mlflow.log_param("model_name", model_name)
    mlflow.log_param("number_warmup", number_warmup)
    mlflow.log_param("number_samples", number_samples)
    mlflow.log_param("number_chains", number_chains)

    model = LightweightMMM(model_name=model_name)
    model.fit(
        media=prepared_data["media_train"],
        extra_features=prepared_data["extra_train"],
        media_prior=prepared_data["scaled_costs"],
        target=prepared_data["target_train"],
        number_warmup=number_warmup,
        number_samples=number_samples,
        number_chains=number_chains,
    )
    return model


def save_model(model, file_path="mmm_model.pkl"):
    """Save model while temporarily detaching the MCMC object, as in the source."""
    mcmc = model._mcmc
    model._mcmc = None
    try:
        utils.save_model(model, file_path=file_path)
    finally:
        model._mcmc = mcmc
    print(f"Saved model to {file_path}")
