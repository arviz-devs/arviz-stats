"""Resample posterior predictive draws using PSIS-LOO importance weights."""

import numpy as np
import xarray as xr
from arviz_base import convert_to_datatree, rcParams
from scipy.special import logsumexp

from arviz_stats.loo.loo import loo
from arviz_stats.utils import validate_dims

__all__ = ["loo_resample"]


def loo_resample(
    data,
    var_names=None,
    sample_dims=None,
    log_weights=None,
    pareto_k=None,
    random_state=None,
):
    r"""Resample posterior predictive draws using PSIS-LOO importance weights.

    Draws samples with replacement from ``posterior_predictive`` with probabilities
    proportional to the PSIS-LOO importance weights so the resulting draws approximate
    the leave-one-out predictive distribution :math:`p(\tilde{y}_i \mid y_{-i})`.

    Parameters
    ----------
    data : DataTree or InferenceData
        Input data containing ``posterior_predictive`` and ``observed_data`` groups,
        plus ``log_likelihood`` (and ``posterior``) if ``log_weights`` is not provided.
    var_names : str or list of str, optional
        Names of the observed/posterior predictive variables to resample. Defaults to
        all variables in ``observed_data``.
    sample_dims : str or sequence of str, optional
        Sample dimensions to resample over. Defaults to ``rcParams["data.sample_dims"]``.
    log_weights : DataArray or Dataset, optional
        Pre-computed smoothed log weights from PSIS. If a ``DataArray``, it is used for
        ``var_names[0]``.
    pareto_k : DataArray or Dataset, optional
        Pre-computed Pareto k-hat diagnostic values, passed to :func:`loo` when
        ``log_weights`` is not provided.
    random_state : int or numpy.random.Generator, optional
        Random seed or generator for resampling. Defaults to seed ``31247``.

    Returns
    -------
    DataTree
        A ``DataTree`` with ``posterior_predictive`` (with dimensions
        ``("chain", "draw", *obs_dims)`` and a single chain of length equal to the total
        number of input samples) and ``observed_data`` restricted to ``var_names``.

    Examples
    --------
    .. ipython::

        In [1]: from arviz_base import load_arviz_data
           ...: from arviz_stats import loo_resample
           ...: dt = load_arviz_data("centered_eight")
           ...: loo_resample(dt)
    """
    data = convert_to_datatree(data)

    for group in ("posterior_predictive", "observed_data"):
        if group not in data:
            raise ValueError(f"Input data must contain the `{group}` group.")

    sample_dims = (
        rcParams["data.sample_dims"] if sample_dims is None else validate_dims(sample_dims)
    )

    if var_names is None:
        var_names = list(data.observed_data.data_vars)
    elif isinstance(var_names, str):
        var_names = [var_names]

    if isinstance(log_weights, xr.DataArray):
        log_weights = log_weights.to_dataset(name=var_names[0])

    if random_state is None:
        rng = np.random.default_rng(31247)
    elif isinstance(random_state, np.random.Generator):
        rng = random_state
    else:
        rng = np.random.default_rng(random_state)

    resampled_pp = {}
    for var_name in var_names:
        if log_weights is not None:
            lw_var = log_weights[var_name]
        else:
            lw_var = loo(data, pointwise=True, var_name=var_name, pareto_k=pareto_k).log_weights

        pp = data.posterior_predictive[var_name]
        obs_dims = [d for d in pp.dims if d not in sample_dims]
        pp_flat = pp.stack(__sample__=sample_dims).transpose("__sample__", *obs_dims)
        lw_flat = lw_var.stack(__sample__=sample_dims).transpose("__sample__", *obs_dims)

        n_draws = pp_flat.sizes["__sample__"]
        obs_shape = pp_flat.shape[1:]
        pp_2d = pp_flat.values.reshape(n_draws, -1)
        lw_2d = lw_flat.values.reshape(n_draws, -1)
        probs = np.exp(lw_2d - logsumexp(lw_2d, axis=0))

        resamples = np.empty_like(pp_2d)
        for j in range(pp_2d.shape[1]):
            resamples[:, j] = rng.choice(pp_2d[:, j], size=n_draws, p=probs[:, j])

        resampled_da = xr.DataArray(
            resamples.reshape(1, n_draws, *obs_shape),
            dims=["chain", "draw", *obs_dims],
            coords={
                "chain": np.arange(1),
                "draw": np.arange(n_draws),
                **{d: pp.coords[d] for d in obs_dims},
            },
            name=var_name,
        )
        resampled_pp[var_name] = resampled_da

    pp_ds = xr.Dataset(resampled_pp)
    obs_ds = xr.Dataset({v: data.observed_data[v] for v in var_names})

    return xr.DataTree.from_dict(
        {
            "posterior_predictive": pp_ds,
            "observed_data": obs_ds,
        }
    )
