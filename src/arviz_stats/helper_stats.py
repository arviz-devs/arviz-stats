"""Auxiliary statistical functions."""

import warnings

import numpy as np
from arviz_base import dict_to_dataset, extract
from arviz_base.validate import validate_sample_dims
from scipy.optimize import isotonic_regression


def isotonic_fit(
    dt,
    var_names,
    group,
    ci_prob,
    data_type="binary",
    residuals=False,
    x_var=None,
    sample_dims=None,
):
    """
    Perform isotonic regression over a DataTree.

    This is helpful to create calibration plots for binary, categorical, or ordinal regression.
    Isotonic regression can also be used for continuous data, but it is less common.

    Parameters
    ----------
    dt: DataTree
        DataTree with "posterior_predictive" and "observed_data" groups
    var_names : str or list of str
        The variables to perform the isotonic regression on.
    group : str
        The group from which to get the unique values.
    ci_prob : float
        The probability for the credible interval.
    data_type : str
        Defaults to "binary", other options are "categorical" and "ordinal".
    residuals : bool, optional
        If True, compute residuals instead of CEP.
        Defaults to False.
    x_var : array-like, optional
        Variable to use for x-axis when computing residuals
    sample_dims : str or sequence of hashable, optional
        Dimensions to be considered sample dimensions.
        Defaults to the ``sample_dims`` attribute of `group` or ``rcParams["data.sample_dims"]``.
    """
    pp = extract(dt, group=group, sample_dims=sample_dims, keep_dataset=True)
    (sample_dim,) = pp.attrs["sample_dims"]
    dictio = {}

    if var_names is None:
        var_names = dt.observed_data.data_vars

    if isinstance(var_names, str):
        var_names = [var_names]

    valid_data_types = ["binary", "categorical", "ordinal"]
    if data_type not in valid_data_types:
        raise ValueError(f"Invalid data_type '{data_type}'. Must be one of {valid_data_types}.")

    for v_name in var_names:
        preds = pp[v_name]
        observed = dt.observed_data[v_name]

        if data_type == "binary":
            pred_mean = preds.mean(sample_dim)
            cep, forecasted, ci_lb, ci_ub = _isotonic_fit(
                pred_mean, observed, ci_prob, residuals, preds, x_var
            )
            dictio[v_name] = np.stack([forecasted, cep, ci_lb, ci_ub])

        elif data_type in ("categorical", "ordinal"):
            obs_vals = observed.values
            if np.issubdtype(obs_vals.dtype, np.floating):
                warnings.warn(
                    f"Kind '{data_type}' specified but data for '{v_name}' appears to be "
                    "continuous. Isotonic regression can be used continuous data, but is not "
                    "the most common use case. If that's the case set `kind=binary`.",
                    UserWarning,
                )
            elif np.unique(obs_vals).size <= 2:
                warnings.warn(
                    f"Kind '{data_type}' specified but data for '{v_name}' appears to be binary. "
                    "setting `kind=binary` may be more appropriate.",
                    UserWarning,
                )
            n_categories = int(np.max([preds.max(), observed.max()])) + 1
            prob_per_cat = [(preds == k).mean(sample_dim) for k in range(n_categories)]
            prob_per_cat = np.stack(prob_per_cat, axis=-1)
            preds_per_cat = [(preds == k).values for k in range(n_categories)]

            if data_type == "categorical":
                # for categorical data, we need to handle each category separately
                # and compare each category against the rest (one vs others)
                obs_one_hot = np.eye(n_categories)[obs_vals]

                for k in range(n_categories):
                    cep, forecasted, ci_lb, ci_ub = _isotonic_fit(
                        prob_per_cat[..., k],
                        obs_one_hot[..., k],
                        ci_prob,
                        residuals,
                        preds_per_cat[k],
                        x_var,
                    )
                    dictio[f"{v_name} {k} vs others"] = np.stack([forecasted, cep, ci_lb, ci_ub])

            else:
                # for ordinal data, we need to respect the order so we compute the
                # cumulative probabilities
                cum_probs = np.cumsum(prob_per_cat, axis=-1)
                cum_indicators = (np.expand_dims(obs_vals, -1) <= np.arange(n_categories)).astype(
                    int
                )
                preds_cumul = [
                    np.cumsum([(preds == j).values for j in range(n_categories)], axis=0)[k]
                    for k in range(n_categories)
                ]

                for k in range(n_categories - 1):
                    cep, forecasted, ci_lb, ci_ub = _isotonic_fit(
                        cum_probs[..., k],
                        cum_indicators[..., k],
                        ci_prob,
                        residuals,
                        preds_cumul[k],
                        x_var,
                    )
                    dictio[f"{v_name} cumul≤{k}"] = np.stack([forecasted, cep, ci_lb, ci_ub])

    return dict_to_dataset(dictio, sample_dims=["plot_axis", "x_values"]).assign_coords(
        {"plot_axis": ["x", "y", "y_bottom", "y_top"]}
    )


def _isotonic_fit(pred, obs, ci_prob, residuals, preds, x_var):
    """
    Perform isotonic regression on the observed data and return the fitted values.

    Parameters
    ----------
    pred : array-like
        The predictor variable (mean predictions).
    obs : array-like
        The observed variable.
    ci_prob : float
        The probability for the credible interval.
    residuals : bool
        If True, compute residuals (CEP - pred) instead of CEP.
    preds : array-like
        Full posterior predictive samples. Will be transposed if needed to shape (n_samples, n_obs).
    x_var : array-like
        Variable to use for x-axis.
    """
    pred = np.asarray(pred)
    obs = np.asarray(obs)

    sorter = np.argsort(pred)
    pred_sorted = pred[sorter]
    obs_sorted = obs[sorter]

    if x_var is not None:
        x_var = np.asarray(x_var)
        x_sorted = x_var[sorter]
    else:
        x_sorted = pred_sorted

    cep = isotonic_regression(obs_sorted, increasing=True).x

    preds_array = np.asarray(preds)
    if preds_array.shape[0] == len(pred_sorted):
        preds_array = preds_array.T
    n_draws = preds_array.shape[0]
    result = np.zeros((n_draws, len(pred_sorted)))

    for i in range(n_draws):
        preds_sorted = preds_array[i][sorter]
        result[i] = isotonic_regression(preds_sorted, increasing=True).x

    lb = (1 - ci_prob) / 2 * 100
    ub = (1 + ci_prob) / 2 * 100
    ci = np.percentile(result, [lb, ub], axis=0)

    if residuals:
        cep = cep - pred_sorted
        ci[0] = ci[0] - pred_sorted
        ci[1] = ci[1] - pred_sorted

    if x_var is not None:
        x_order = np.argsort(x_sorted)
        x_sorted = x_sorted[x_order]
        cep = cep[x_order]
        ci[0] = ci[0][x_order]
        ci[1] = ci[1][x_order]

    return cep, x_sorted, ci[0], ci[1]


def point_interval_unique(ds, ci_prob, point_estimate, sample_dims=None):
    """Compute summary statistics and credible intervals for unique value frequencies.

    For each unique value in the data, computes how often it appears across predictive
    samples, then calculates the mean/median/mode frequency and credible intervals.

    Parameters
    ----------
    ds : Dataset
        Dataset with predictive samples.
    ci_prob : float
        The probability for the credible interval.
    point_estimate : {"mean", "median", "mode"}
        The statistic to compute. Options: "mean", "median", or "mode".
    sample_dims : str or sequence of hashable, optional
        Dimensions to be considered sample dimensions.
        Defaults to ``rcParams["data.sample_dims"]``.

    Returns
    -------
    Dataset
        Dataset with coordinates for x_values and plot_axis (x, y, y_bottom, y_top)
    """
    sample_dims = validate_sample_dims(sample_dims, data=ds)
    pp = extract(ds, sample_dims=sample_dims, keep_dataset=True)
    (sample_dim,) = pp.attrs["sample_dims"]
    n_samples = pp.sizes[sample_dim]

    piu_data = {}
    for var in pp.data_vars:
        unique_values = np.unique(pp[var])

        counts_array = np.zeros((n_samples, len(unique_values)), dtype=int)
        obs_dims = [dim for dim in pp[var].dims if dim != sample_dim]
        for i, y in enumerate(unique_values):
            mask = pp[var] == y
            counts_array[:, i] = mask.sum(dim=obs_dims).transpose(sample_dim).values

        lb = (1 - ci_prob) / 2 * 100
        ci = np.percentile(counts_array, [lb, 100 - lb], axis=0)

        if point_estimate == "mean":
            summary_stat = np.mean(counts_array, axis=0)
        elif point_estimate == "median":
            summary_stat = np.median(counts_array, axis=0)
        elif point_estimate == "mode":
            summary_stat = np.array([np.bincount(col).argmax() for col in counts_array.T])
        else:
            raise ValueError(f"stat must be 'mean', 'median', or 'mode', got '{point_estimate}'")

        piu_data[var] = np.stack([unique_values, summary_stat, ci[0], ci[1]])

    return dict_to_dataset(piu_data, sample_dims=["plot_axis", "x_values"]).assign_coords(
        {"plot_axis": ["x", "y", "y_bottom", "y_top"]}
    )


def point_unique(ds):
    """
    Count the occurrences of unique values in observed data.

    Parameters
    ----------
    ds : Dataset
        Dataset with "observed_data" values.

    Returns
    -------
    Dataset
        Dataset with coordinates for x_values and plot_axis (x, y),
        where x = unique values, y = counts.
    """
    out = {}
    for var, da in ds.items():
        values = da.values
        unique_values, counts = np.unique(values, return_counts=True)

        out[var] = np.stack([unique_values, counts])

    return dict_to_dataset(out, sample_dims=["plot_axis", "x_values"]).assign_coords(
        plot_axis=["x", "y"]
    )
