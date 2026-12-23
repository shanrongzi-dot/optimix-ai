"""LightweightMMM compatibility setup, model construction, training, and saving."""

import arviz
import jax.numpy as jnp
import matplotlib
import mlflow
import numpy as np
import numpyro
import pandas as pd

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

# LightweightMMM imports tensorflow.io.gfile (in its utils module) only
# to open the model pickle file. TensorFlow itself is not used for any
# modelling here, and it is huge, so when it is not installed (e.g. in
# the slim serving container) register a minimal stand-in whose GFile
# is just the built-in open(). In environments where TensorFlow is
# installed, the real library is used unchanged.
import sys as _sys
import types as _types

try:
    import tensorflow  # noqa: F401
except ImportError:
    _tf = _types.ModuleType("tensorflow")
    _tf_io = _types.ModuleType("tensorflow.io")
    _gfile = _types.ModuleType("tensorflow.io.gfile")
    _gfile.GFile = open
    _tf_io.gfile = _gfile
    _tf.io = _tf_io
    _sys.modules.setdefault("tensorflow", _tf)
    _sys.modules.setdefault("tensorflow.io", _tf_io)
    _sys.modules.setdefault("tensorflow.io.gfile", _gfile)

from lightweight_mmm.lightweight_mmm import LightweightMMM

# NOTE: lightweight_mmm.utils is imported lazily inside save_model().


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
    from lightweight_mmm import utils

    mcmc = model._mcmc
    model._mcmc = None
    try:
        utils.save_model(model, file_path=file_path)
    finally:
        model._mcmc = mcmc
    print(f"Saved model to {file_path}")
