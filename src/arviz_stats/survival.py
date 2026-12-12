"""Survival analysis utilities."""

import warnings

import numpy as np
from arviz_base import convert_to_dataset, dict_to_dataset, extract
from arviz_base.validate import validate_sample_dims


def kaplan_meier(
    dt,
    var_names,
):
    """Compute Kaplan-Meier survival curves for observed data.

    Parameters
    ----------
    dt: DataTree
        DataTree with "constant_data" and "observed_data" groups
    var_names : str or list of str
        The variables for which to compute the Kaplan-Meier survival curves.

    Returns
    -------
    xarray.Dataset
        Kaplan-Meier survival curves for the specified variables.
    """
    if isinstance(var_names, str):
        var_names = [var_names]
    else:
        var_names = list(var_names)

    pp = extract(
        dt,
        group="observed_data",
        var_names=var_names,
        keep_dataset=True,
        combined=False,
        sample_dims=[],
    )
    try:
        constant_data = dt["constant_data"].dataset
    except KeyError:
        warnings.warn(
            "No 'constant_data' group found in DataTree. Assuming all events are observed."
        )
        constant_data = []

    dictio = {}

    for var_name in var_names:
        var = pp[var_name].values.flatten()
        if constant_data:
            if var_name in constant_data.data_vars:
                status = constant_data[var_name].values.flatten()
            else:
                warnings.warn(
                    f"No status variable found for {var_name} in 'constant_data'. "
                    "Assuming all events are observed."
                )
                status = np.ones_like(var)
        else:
            status = np.ones_like(var)
        sorted_indices = np.argsort(var)
        sorted_times = var[sorted_indices]
        sorted_status = status[sorted_indices]

        current_prob = 1.0
        unique_times = np.unique(sorted_times)
        survival_probs = np.empty_like(unique_times, dtype=float)
        for i, t in enumerate(unique_times):
            n_events = np.sum((sorted_times == t) & (sorted_status == 1))
            n_at_risk_t = np.sum(sorted_times >= t)

            if n_at_risk_t > 0 and n_events > 0:
                current_prob *= 1 - n_events / n_at_risk_t

            survival_probs[i] = current_prob

        dictio[var_name] = np.stack([unique_times, survival_probs])

    return dict_to_dataset(
        dictio, sample_dims=["plot_axis", "km_points"], coords={"plot_axis": ["x", "y"]}
    )


def generate_survival_curves(
    dt,
    var_names,
    group="posterior_predictive",
    num_samples=None,
    extrapolation_factor=1.2,
):
    """Compute Kaplan-Meier curves for predictive samples.

    Parameters
    ----------
    dt : DataTree
        DataTree with posterior_predictive and observed_data groups
    var_names : str or list of str
        The variables to compute the survival curves for.
    group : str, default "posterior_predictive"
        Group containing the predictive samples.
    num_samples : int, optional
        Number of samples to draw from the predictive distribution.
        If None, all available samples are used.
    extrapolation_factor : float, default 1.2
        Factor by which to limit the survival curves beyond the maximum observed time.
        Set to None to show the unaffected posterior predictive draws.
    """
    if isinstance(var_names, str):
        var_names = [var_names]
    else:
        var_names = list(var_names)
    # Extract predictive data
    sample_dims = validate_sample_dims(None, data=convert_to_dataset(dt, group=group))
    pp = extract(
        dt,
        group=group,
        var_names=var_names,
        sample_dims=sample_dims,
        num_samples=num_samples,
        keep_dataset=True,
    )
    if len(sample_dims) == 1:
        # extract does not stack a single sample dimension, so it keeps its own name
        pp = pp.rename({sample_dims[0]: "sample"})
    obs_data = dt["observed_data"].dataset

    dictio = {}

    for var_name in pp.data_vars:
        # Handle extrapolation - get max observed time if needed
        max_observed_time = np.inf
        if extrapolation_factor is not None:
            if var_name in obs_data.data_vars:
                max_observed_time = obs_data[var_name].max().values

        # Find the maximum number of points across all samples first
        max_points = 0
        sample_data_list = []

        for i in range(pp.sizes["sample"]):
            times = pp[var_name].isel(sample=i)
            n_times = times.size

            # Filter times based on extrapolation factor
            if extrapolation_factor is not None:
                times = times[times <= max_observed_time * extrapolation_factor]

            # Skip if no times left after filtering
            if len(times) == 0:
                continue

            unique_times = np.unique(np.sort(times))
            max_points = max(max_points, len(unique_times))
            sample_data_list.append((n_times, times))

        # Now create aligned arrays
        n_valid_samples = len(sample_data_list)
        times_array = np.full((n_valid_samples, max_points), np.nan)
        probs_array = np.full((n_valid_samples, max_points), np.nan)

        for idx, (n_times, times) in enumerate(sample_data_list):
            # Create empirical survival function for this sample
            sorted_times = np.sort(times)
            unique_times = np.unique(sorted_times)
            # share of all times above t, counting ties and times past the limit
            n_events = np.searchsorted(sorted_times, unique_times, side="right")

            for j, t in enumerate(unique_times):
                times_array[idx, j] = t
                probs_array[idx, j] = 1 - n_events[j] / n_times

        dictio[var_name] = np.stack([times_array, probs_array], axis=0)

    return dict_to_dataset(dictio, sample_dims=["plot_axis", "sample"]).assign_coords(
        {"plot_axis": ["x", "y"]}
    )
