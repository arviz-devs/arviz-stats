# pylint: disable=too-many-lines
"""Summaries for various statistics and diagnostics."""

import numpy as np
import pandas as pd
import xarray as xr
from arviz_base import dataset_to_dataframe, extract, rcParams, references_to_dataset
from xarray_einstats import stats

from arviz_stats.base.circular_utils import circular_diff, circular_mean, circular_sd
from arviz_stats.base.stats_utils import get_decimal_places_from_se, round_num
from arviz_stats.utils import _apply_multi_input_function
from arviz_stats.validate import validate_dims

__all__ = ["summary", "ci_in_rope", "mean", "median", "mode", "std", "var", "iqr", "mad"]


def summary(
    data,
    var_names=None,
    filter_vars=None,
    group="posterior",
    coords=None,
    sample_dims=None,
    kind="all",
    fmt="wide",
    ci_prob=None,
    ci_kind=None,
    round_to="auto",
    skipna=False,
    circ_var_names=None,
):
    r"""
    Create a data frame with summary statistics and or diagnostics.

    Parameters
    ----------
    data : DataTree, DataSet or InferenceData
    var_names : list of str, optional
        Names of variables to include in summary. If None all variables are included.
    filter_vars: {None, "like", "regex"}, default None
        Used for `var_names` only.
        If ``None`` (default), interpret var_names as the real variables names.
        If "like", interpret var_names as substrings of the real variables names.
        If "regex", interpret var_names as regular expressions on the real variables names.
    group: str
        Select a group for summary. Defaults to “posterior”.
    coords : dict, optional
        Coordinates defining a subset over the selected group.
    sample_dims : str or sequence of hashable, optional
        Defaults to ``rcParams["data.sample_dims"]``
    kind: {'all', 'stats', 'diagnostics', 'all_median', 'stats_median',
    'diagnostics_median', 'mc_diagnostics'}, default 'all'
        * ``all``: `mean`, `sd`, `ci`, `ess_bulk`, `ess_tail`, `r_hat`, `mcse_mean`, `mcse_sd`.
        * ``stats``: `mean`, `sd`, and `ci`.
        * ``diagnostics``: `ess_bulk`, `ess_tail`, `r_hat`, `mcse_mean`, `mcse_sd`.
        * ``all_median``: `median`, `mad`, `ci`, `ess_median`, `ess_tail`, `r_hat`, `mcse_median`.
        * ``stats_median``: `median`, `mad`, and `ci`.
        * ``diagnostics_median``: `ess_median`, `ess_tail`, `r_hat`, `mcse_median`.
        * ``mc_diagnostics``: `mcse_mean`, `ess_mean`, and `min_ss`.
    fmt: {'wide', 'long', 'xarray'}
        Return format is either pandas.DataFrame {'wide', 'long'} or xarray.Dataset {'xarray'}.
    ci_prob : float, optional
        Probability for the credible interval. Defaults to ``rcParams["stats.ci_prob"]``.
    ci_kind : {"hdi", "eti"}, optional
        Type of credible interval. Defaults to ``rcParams["stats.ci_kind"]``.
        If `kind` is stats_median or all_median, `ci_kind` is forced to "eti".
    round_to : int or {"auto", "none"}, optional
        Rounding specification. Defaults to "auto". If integer, number of decimal places to
        round to. Use the string "None" or "none" to return raw numbers. If None use
        ``rcParams["stats.round_to"]``.
        If "auto", and `fmt` is "xarray" defaults to ``rcParams["stats.round_to"]``.
        If "auto" and `fmt` is in  {"wide", "long"}, applies the following rounding rules:

        * ESS values (ess_bulk, ess_tail, ess_mean, ess_median, min_ss) are rounded down to int
        * R-hat always shows 2 digits after the decimal
        * If a column *stat* and *mcse_stat* are both present then the mcse is shown to 2
          significant figures, and *stat* is shown with precision based on 2*mcse.
        * All other floating point numbers are shown following ``rcParams["stats.round_to"]``.
        * For all floating point numbers except R-hat, trailing zeros are removed and values are
          converted to string for consistent display.

    skipna: bool
        If true ignores nan values when computing the summary statistics. Defaults to false.
    circ_var_names : str or list of str, optional
        Names of variables that are angles in radians. For these, location statistics
        (`mean`, `median` and the credible interval bounds) are circular and wrapped to
        :math:`[-\pi, \pi)`, `sd` is the circular standard deviation, `mcse_mean` uses
        ``circular=True``, and `mad`, `r_hat` and the remaining diagnostics are computed on
        the deviations from the circular mean, as with ``circular=True`` in
        :func:`~arviz_stats.rhat` and :func:`~arviz_stats.ess`. Interval bounds that cross
        :math:`\pm\pi` have `lb` greater than `ub`.

    Returns
    -------
    SummaryDataFrame, pandas.DataFrame or xarray.Dataset
        Return type determined by `fmt` argument.

    See Also
    --------
    rhat : Compute estimate of rank normalized split R-hat for a set of traces.
    ess : Calculate the effective sample size of a set of traces.
    mcse : Calculate Markov Chain Standard Error statistic.
    plot_ess : Plot quantile, local or evolution of effective sample sizes (ESS).
    plot_mcse : Plot quantile, local or evolution of Markov Chain Standard Error (MCSE).


    Examples
    --------
    .. ipython::

        In [1]: from arviz_base import load_arviz_data
           ...: from arviz_stats import summary
           ...: data = load_arviz_data("non_centered_eight")
           ...: summary(data, var_names=["mu", "tau"])

    You can use ``filter_vars`` to select variables without having to specify all the exact
    names. Use ``filter_vars="like"`` to select based on partial naming:

    .. ipython::

        In [1]: summary(data, var_names=["the"], filter_vars="like")

    Use ``filter_vars="regex"`` to select based on regular expressions, and prefix the variables
    you want to exclude by ``~``. Here, we exclude from the summary all the variables
    starting with the letter t:

    .. ipython::

        In [1]: summary(data, var_names=["~^t"], filter_vars="regex")

    Notes
    -----
    When ``round_to="auto"``, the returned object is a ``SummaryDataFrame`` (a subclass
    of ``pandas.DataFrame``). It retains raw values under the hood but applies custom formatting
    intended for sensible DISPLAY of decimal places and significant figures.

    Formatting is only guaranteed to be preserved for basic view-altering DataFrame operations,
    like row filtering or slicing (e.g., ``df.loc[["mu", "tau"]]``) or Transposition.

    New columns can be added (e.g., ``df["new"] = ...``) without changing the formatting
    of the existing ones. Any change to the values of the formatted columns (e.g., ``df * 100``
    or ``df.loc["mu", "mean"] = 0``) or new rows make the DataFrame revert to pandas' default
    display.

    Formatting will be lost if the structure is modified via renaming, concatenating, merging,
    or if the DataFrame is converted to other objects like a ``pandas.Series``
    (e.g., ``df["r_hat"]``), NumPy arrays, or Xarray datasets.

    File export methods like ``df.to_csv()`` will write the unrounded,raw
    data to disk rather than the formatted strings.
    """
    if ci_kind not in ("hdi", "eti", None):
        raise ValueError("ci_kind must be either 'hdi' or 'eti'")

    if fmt not in ("long", "wide", "xarray"):
        raise ValueError("fmt must be one of 'long', 'wide' or 'xarray'")

    kinds = [
        "all",
        "stats",
        "diagnostics",
        "all_median",
        "stats_median",
        "diagnostics_median",
        "mc_diagnostics",
    ]
    if kind not in kinds:
        raise ValueError(
            "valid options for kind are: " + ", ".join(kinds[:-1]) + " or " + kinds[-1]
        )

    if ci_prob is None:
        ci_prob = rcParams["stats.ci_prob"]
    if ci_kind is None:
        ci_kind = rcParams["stats.ci_kind"]
    if sample_dims is None:
        sample_dims = rcParams["data.sample_dims"]
    if round_to == "auto" or round_to is None:
        round_val = rcParams["stats.round_to"]
    else:
        round_val = round_to

    dataset = extract(
        data,
        var_names=var_names,
        filter_vars=filter_vars,
        group=group,
        sample_dims=sample_dims,
        combined=False,
        keep_dataset=True,
    )
    if coords is not None:
        dataset = dataset.sel(coords)

    summary_kwargs = {
        "kind": kind,
        "sample_dims": sample_dims,
        "ci_prob": ci_prob,
        "ci_kind": ci_kind,
        "skipna": skipna,
    }
    circ_var_names = _validate_circ_var_names(circ_var_names, dataset)
    if circ_var_names:
        lin_vars = [var for var in dataset.data_vars if var not in circ_var_names]
        results = [_circular_summary_dataset(dataset[circ_var_names], **summary_kwargs)]
        if lin_vars:
            results.append(_summary_dataset(dataset[lin_vars], **summary_kwargs))
        summary_result = xr.merge(results, join="exact")[list(dataset.data_vars)]
    else:
        summary_result = _summary_dataset(dataset, **summary_kwargs)

    if fmt == "wide":
        summary_result = dataset_to_dataframe(summary_result, sample_dims=["summary"]).T
    elif fmt == "long":
        summary_result = summary_result.to_dataframe().reset_index().set_index("summary")
        summary_result.index = list(summary_result.index)

    if fmt == "xarray":
        if round_to not in ("None", "none"):
            summary_result = xr.apply_ufunc(round_num, summary_result, round_val, vectorize=True)
    else:
        if round_to == "auto":
            if fmt == "long":
                fmt_map = _build_fmt_map_long(summary_result, round_val)
            else:
                fmt_map = _build_fmt_map(summary_result, round_val)
            summary_result = SummaryDataFrame(summary_result, fmt_map=fmt_map)
        else:
            if round_to not in ("None", "none"):
                summary_result = summary_result.map(lambda x: round_num(x, round_val))

    return summary_result


def _summary_dataset(dataset, kind, sample_dims, ci_prob, ci_kind, skipna):
    """Compute the summary statistics of `dataset` along a new ``summary`` dimension."""
    ci_perc = int(ci_prob * 100)
    to_concat = []

    if kind in ["stats", "all"]:
        mean_value = dataset.azstats.mean(dim=sample_dims, skipna=skipna).expand_dims(
            summary=["mean"]
        )
        std_value = dataset.azstats.std(dim=sample_dims, skipna=skipna).expand_dims(summary=["sd"])
        ci_fun = dataset.azstats.eti if ci_kind == "eti" else dataset.azstats.hdi
        ci = (
            ci_fun(prob=ci_prob, dim=sample_dims, skipna=skipna)
            .rename({"ci_bound": "summary"})
            .assign_coords(summary=[f"{ci_kind}{ci_perc}_lb", f"{ci_kind}{ci_perc}_ub"])
        )

        to_concat.extend((mean_value, std_value, ci))

    if kind in ["diagnostics", "all"]:
        ess_bulk = dataset.azstats.ess(sample_dims=sample_dims, method="bulk").expand_dims(
            summary=["ess_bulk"]
        )
        ess_tail = dataset.azstats.ess(sample_dims=sample_dims, method="tail").expand_dims(
            summary=["ess_tail"]
        )
        rhat = dataset.azstats.rhat(sample_dims=sample_dims).expand_dims(summary=["r_hat"])
        mcse_mean = dataset.azstats.mcse(sample_dims=sample_dims, method="mean").expand_dims(
            summary=["mcse_mean"]
        )
        mcse_sd = dataset.azstats.mcse(sample_dims=sample_dims, method="sd").expand_dims(
            summary=["mcse_sd"]
        )

        to_concat.extend((ess_bulk, ess_tail, rhat, mcse_mean, mcse_sd))

    if kind in ["stats_median", "all_median"]:
        median_value = dataset.azstats.median(dim=sample_dims, skipna=skipna).expand_dims(
            summary=["median"]
        )
        mad_value = stats.median_abs_deviation(
            dataset,
            dims=validate_dims(sample_dims),
            nan_policy="omit" if skipna else "propagate",
        ).expand_dims(summary=["mad"])
        ci = (
            dataset.azstats.eti(prob=ci_prob, dim=sample_dims, skipna=skipna)
            .rename({"ci_bound": "summary"})
            .assign_coords(summary=[f"eti{ci_perc}_lb", f"eti{ci_perc}_ub"])
        )

        to_concat.extend((median_value, mad_value, ci))

    if kind in ["diagnostics_median", "all_median"]:
        ess_median = dataset.azstats.ess(sample_dims=sample_dims, method="median").expand_dims(
            summary=["ess_median"]
        )
        ess_tail = dataset.azstats.ess(sample_dims=sample_dims, method="tail").expand_dims(
            summary=["ess_tail"]
        )
        rhat = dataset.azstats.rhat(sample_dims=sample_dims).expand_dims(summary=["r_hat"])
        mcse_median = dataset.azstats.mcse(sample_dims=sample_dims, method="median").expand_dims(
            summary=["mcse_median"]
        )

        to_concat.extend((ess_median, ess_tail, rhat, mcse_median))

    if kind == "mc_diagnostics":
        mcse_mean = dataset.azstats.mcse(sample_dims=sample_dims, method="mean").expand_dims(
            summary=["mcse_mean"]
        )
        ess_mean = dataset.azstats.ess(sample_dims=sample_dims, method="mean").expand_dims(
            summary=["ess_mean"]
        )
        min_ss = dataset.azstats.pareto_min_ss(sample_dims=sample_dims).expand_dims(
            summary=["min_ss"]
        )

        to_concat.extend((mcse_mean, ess_mean, min_ss))

    return xr.concat(to_concat, dim="summary")


def _validate_circ_var_names(circ_var_names, dataset):
    """Return `circ_var_names` as a list of variables present in `dataset`."""
    if circ_var_names is None:
        return []
    if isinstance(circ_var_names, str):
        circ_var_names = [circ_var_names]
    missing = [var for var in circ_var_names if var not in dataset.data_vars]
    if missing:
        raise KeyError(f"circ_var_names not found in the summarized variables: {missing}")
    return list(circ_var_names)


def _circular_summary_dataset(dataset, kind, sample_dims, ci_prob, ci_kind, skipna):
    r"""Compute the summary of angular variables.

    Most statistics are computed on the deviations from the circular mean, which removes
    :math:`2\pi` shifts and moves the wrapping seam away from the posterior mass. Location
    statistics are shifted back and wrapped.
    """
    dims = validate_dims(sample_dims)
    center = circular_mean(dataset, dims=dims)
    result = _summary_dataset(
        circular_diff(dataset, center),
        kind=kind,
        sample_dims=sample_dims,
        ci_prob=ci_prob,
        ci_kind=ci_kind,
        skipna=skipna,
    )
    rows = list(result.summary.values)
    location = [row for row in rows if row == "median" or row.endswith(("_lb", "_ub"))]
    if location:
        shifted = circular_diff(result + center, 0)
        result = xr.where(result.summary.isin(location), shifted, result)
    replacements = {
        "mean": lambda: center,
        "sd": lambda: circular_sd(dataset, dims=dims),
        "mcse_mean": lambda: dataset.azstats.mcse(
            sample_dims=sample_dims, method="mean", circular=True
        ),
    }
    for row, compute in replacements.items():
        if row in rows:
            value = compute().expand_dims(summary=[row])
            result = xr.where(result.summary == row, value.reindex(summary=rows), result)
    return result.transpose("summary", ...)


def _format_ess(val):
    """Format an ESS-like value as an integer string, flooring decimals."""
    if pd.isna(val) or not np.isfinite(val):
        return str(val)
    return str(int(np.floor(val)))


def _format_rhat(val):
    """Format an R-hat value showing 2 digits after the decimal."""
    if pd.isna(val) or not np.isfinite(val):
        return str(val)
    return f"{val:.2f}"


def _format_se(se_val, round_val):
    """Format a Monte Carlo standard error."""
    if pd.isna(se_val) or not np.isfinite(se_val):
        return str(se_val)
    return f"{round_num(se_val, round_val):g}"


def _format_stat(stat_val, se_val, round_val):
    """Format a statistic, deriving precision from its paired standard error."""
    if pd.isna(stat_val) or not np.isfinite(stat_val):
        return str(stat_val)
    if pd.isna(se_val) or not np.isfinite(se_val):
        return f"{round_num(stat_val, round_val):g}"
    decimal_places = get_decimal_places_from_se(se_val)
    rounded = round(stat_val, decimal_places)
    if rounded == 0:
        return "0"
    stat_mag = int(np.floor(np.log10(abs(rounded))))
    sig_digits = max(1, stat_mag + decimal_places + 1)
    return f"{rounded:.{sig_digits}g}"


def _format_float(val, round_val):
    """Format a plain floating point value."""
    if pd.isna(val) or not np.isfinite(val):
        return str(val)
    return f"{round_num(val, round_val):g}"


def _build_fmt_map(summary_result, round_val):
    """Apply custom rounding rules to a wide format summary statistics.

    Parameters
    ----------
    summary_result : pandas.DataFrame
        The summary result to round, one row per variable and one column
        per summary statistic.
    round_val : int or str
        Number of decimals or significant figures to round to.

    Returns
    -------
    dict[str, dict[Any, str]]
        Nested dict ``{column: {index: formatted_string}}``.
    """
    columns = summary_result.columns
    fmt_map = {col: {} for col in columns}

    # Rule 1: ESS columns and min_ss are rounded down to int
    ess_cols = {col for col in columns if col.startswith("ess_") or col == "min_ss"}

    # Rule 3: stat columns paired with their mcse columns
    stat_se_pairs = [
        (col[5:], col) for col in columns if col.startswith("mcse_") and col[5:] in columns
    ]
    paired_cols = {col for pair in stat_se_pairs for col in pair}

    # Rule 2: R-hat always shows 2 digits after decimal
    for col in columns:
        if col in ess_cols:
            fmt_map[col] = {idx: _format_ess(val) for idx, val in summary_result[col].items()}
        elif col == "r_hat":
            fmt_map[col] = {idx: _format_rhat(val) for idx, val in summary_result[col].items()}

    for stat_col, se_col in stat_se_pairs:
        for idx in summary_result.index:
            se_val = summary_result.loc[idx, se_col]
            stat_val = summary_result.loc[idx, stat_col]
            fmt_map[se_col][idx] = _format_se(se_val, round_val)
            fmt_map[stat_col][idx] = _format_stat(stat_val, se_val, round_val)

    # Rule 4: remaining float columns
    for col in columns:
        if col in ess_cols or col == "r_hat" or col in paired_cols:
            continue
        if summary_result[col].dtype.kind != "f":
            continue
        fmt_map[col] = {
            idx: _format_float(val, round_val) for idx, val in summary_result[col].items()
        }

    return fmt_map


def _build_fmt_map_long(summary_result, round_val):
    """Apply custom rounding rules to a long format summary result.

    In long format the summary statistics are the index and may repeat, once
    per coordinate combination of the variables, so cells are addressed
    positionally instead of by index label.

    Parameters
    ----------
    summary_result : pandas.DataFrame
        The long format summary result to round: one row per summary statistic
        and coordinate combination, one column per variable.
    round_val : int or str
        Number of decimals or significant figures to round to.

    Returns
    -------
    dict[str, dict[int, str]]
        Nested dict ``{column: {row_position: formatted_string}}``.
    """
    columns = summary_result.columns
    fmt_map = {col: {} for col in columns}
    col_pos = {col: pos for pos, col in enumerate(columns)}
    float_cols = [col for col in columns if summary_result[col].dtype.kind == "f"]

    rows_by_metric = {}
    for pos, metric in enumerate(summary_result.index):
        rows_by_metric.setdefault(metric, []).append(pos)

    handled = set()

    # Rule 1: ESS rows and min_ss are rounded down to int
    # Rule 2: R-hat rows always show 2 digits after the decimal
    for metric, positions in rows_by_metric.items():
        if metric.startswith("ess_") or metric == "min_ss":
            fmt_func = _format_ess
        elif metric == "r_hat":
            fmt_func = _format_rhat
        else:
            continue
        for pos in positions:
            for col in float_cols:
                fmt_map[col][pos] = fmt_func(summary_result.iat[pos, col_pos[col]])
        handled.add(metric)

    # Rule 3: stat rows paired with their mcse rows for the same coordinate combination
    for metric, positions in rows_by_metric.items():
        if not metric.startswith("mcse_"):
            continue
        stat_metric = metric[5:]
        if stat_metric not in rows_by_metric:
            continue
        for se_pos, stat_pos in zip(positions, rows_by_metric[stat_metric]):
            for col in float_cols:
                se_val = summary_result.iat[se_pos, col_pos[col]]
                stat_val = summary_result.iat[stat_pos, col_pos[col]]
                fmt_map[col][se_pos] = _format_se(se_val, round_val)
                fmt_map[col][stat_pos] = _format_stat(stat_val, se_val, round_val)
        handled.add(metric)
        handled.add(stat_metric)

    # Rule 4: remaining float columns
    for metric, positions in rows_by_metric.items():
        if metric in handled:
            continue
        for pos in positions:
            for col in float_cols:
                fmt_map[col][pos] = _format_float(summary_result.iat[pos, col_pos[col]], round_val)

    return fmt_map


class SummaryDataFrame(pd.DataFrame):
    """A pandas DataFrame subclass displaying sensible default digits."""

    _metadata = ["_fmt_map", "_fmt_hash"]

    def __init__(self, *args, fmt_map=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._fmt_map = fmt_map
        self._fmt_hash = self._hash_fmt_columns() if fmt_map is not None else None

    def _hash_fmt_columns(self):
        """Hash the values of the formatted columns, row by row."""
        return {
            col: pd.util.hash_pandas_object(self[col], index=False)
            for col in self._fmt_map
            if col in self.columns
        }

    def _fmt_is_current(self):
        """Check that the formatted columns hold the values the formatting was built for.

        Added columns and row filtering keep the formatting, any change of values does not.
        """
        if self._fmt_map is None or self._fmt_hash is None:
            return False
        try:
            for col, ref_hash in self._fmt_hash.items():
                if col not in self.columns:
                    continue
                new_hash = pd.util.hash_pandas_object(self[col], index=False)
                if not new_hash.index.equals(ref_hash.index):
                    if not new_hash.index.isin(ref_hash.index).all():
                        return False
                    ref_hash = ref_hash.loc[new_hash.index]
                if not np.array_equal(new_hash.to_numpy(), ref_hash.to_numpy()):
                    return False
        except (TypeError, ValueError, KeyError):
            return False
        return True

    @property
    def _constructor(self):
        return SummaryDataFrame

    @property
    def T(self):  # pylint: disable=invalid-name
        return self.transpose()

    def transpose(self, *args, **kwargs):
        transposed_df = super().transpose(*args, **kwargs)

        # pylint: disable=protected-access
        if self._fmt_is_current():
            transposed_df._fmt_map = pd.DataFrame(self._fmt_map).T.to_dict()
            transposed_df._fmt_hash = transposed_df._hash_fmt_columns()
        else:
            transposed_df._fmt_map = None
            transposed_df._fmt_hash = None
        return transposed_df

    def _display_df(self):
        """Return a plain object-dtype DataFrame with formatted strings."""
        display = pd.DataFrame(self).astype(object)
        if self._fmt_map:
            positional_ok = self._fmt_is_current()
            for col, idx_map in self._fmt_map.items():
                if col not in display.columns:
                    continue
                col_pos = display.columns.get_loc(col)
                for key, fmt_val in idx_map.items():
                    if isinstance(key, int):
                        if positional_ok:
                            display.iat[key, col_pos] = fmt_val
                    elif key in display.index:
                        display.loc[key, col] = fmt_val
        return display

    def _repr_html_(self):  # pylint: disable=overridden-final-method
        if not self._fmt_is_current():
            return super()._repr_html_()
        return self._display_df().to_html()

    def to_html(self, *args, **kwargs):
        if not self._fmt_is_current():
            return super().to_html(*args, **kwargs)
        return pd.DataFrame.to_html(self._display_df(), *args, **kwargs)

    def to_latex(self, *args, **kwargs):
        if not self._fmt_is_current():
            return super().to_latex(*args, **kwargs)
        kwargs.setdefault("escape", True)
        return pd.DataFrame.to_latex(self._display_df(), *args, **kwargs)

    def __repr__(self):
        if not self._fmt_is_current():
            return super().__repr__()
        return pd.DataFrame.to_string(self._display_df())

    def __str__(self):
        return self.__repr__()

    def to_string(self, *args, **kwargs):
        if not self._fmt_is_current():
            return super().to_string(*args, **kwargs)
        return pd.DataFrame.to_string(self._display_df(), *args, **kwargs)


def ci_in_rope(
    data,
    rope,
    var_names=None,
    filter_vars=None,
    group="posterior",
    coords=None,
    dim=None,
    ci_prob=None,
    ci_kind=None,
    rope_dim="rope_dim",
):
    """
    Compute the percentage of a credible interval that falls within a ROPE.

    A region of practical equivalence (ROPE) indicates a small range of parameter values
    that are considered to be practically equivalent to the null value for purposes of the
    particular application see [1]_ for more details.

    Parameters
    ----------
    data : DataTree, DataSet or InferenceData
    rope : (2,) array-like or dict of {hashable : (2,) tuple} or Dataset
        If tuple, the lower and upper bounds of the ROPE are the same for all variables.
        If dict, the keys are the variable names and the values are tuples with the lower
        and upper bounds of the ROPE. The keys must be in `var_names`.
    var_names : list of str, optional
        Names of variables for which the ROPE should be computed.
        If None all variables are included.
    filter_vars: {None, "like", "regex"}, default None
        Used for `var_names` only.
        If ``None`` (default), interpret var_names as the real variables names.
        If "like", interpret var_names as substrings of the real variables names.
        If "regex", interpret var_names as regular expressions on the real variables names.
    group: str
        Select a group to compute the ROPE. Defaults to “posterior”.
    coords : dict, optional
        Coordinates defining a subset over the selected group.
    dim : str or sequence of hashable, optional
        Defaults to ``rcParams["data.sample_dims"]``
    ci_prob : float, optional
        Probability for the credible interval. Defaults to ``rcParams["stats.ci_prob"]``.
    ci_kind : {"hdi", "eti"}, optional
        Type of credible interval. Defaults to ``rcParams["stats.ci_kind"]``.
    rope_dim : str, default "rope_dim"
        Name for the dimension containing the ROPE values. Used as the dimension name
        when converting rope to :class:`~xarray.Dataset`

    Returns
    -------
    xarray.Dataset

    See Also
    --------
    summary : Compute summary statistics and or diagnostics.
    hdi : Compute highest density interval (HDI).
    eti : Compute equal tail interval (ETI).

    Examples
    --------
    Apply the same ROPE to a subset of variables:

    .. ipython::

        In [1]: from arviz_base import load_arviz_data
           ...: from arviz_stats import ci_in_rope
           ...: data = load_arviz_data("centered_eight")
           ...: ci_in_rope(data, var_names=["mu", "tau"], rope=(-0.5, 0.5))

    Apply different ROPEs to each variable:

    .. ipython::

        In [1]: ci_in_rope(data, rope={"mu": (-0.5, 0.5), "tau": (0.1, 0.2), "theta": (-0.1, 0.1)})

    References
    ----------
    .. [1] Kruschke. Doing Bayesian Data Analysis, Second Edition: A Tutorial with R,
        JAGS, and Stan. Academic Press, 2014. ISBN 978-0-12-405888-0.
    """
    sample_dims = validate_dims(dim)
    if ci_kind not in ("hdi", "eti", None):
        raise ValueError("ci_kind must be either 'hdi' or 'eti'")

    if ci_kind is None:
        ci_kind = rcParams["stats.ci_kind"]

    dataset = extract(
        data,
        var_names=var_names,
        filter_vars=filter_vars,
        group=group,
        sample_dims=sample_dims,
        combined=False,
        keep_dataset=True,
    )

    if coords is not None:
        dataset = dataset.sel(coords)

    if isinstance(rope, dict):
        if not all(var in dataset.data_vars for var in rope.keys()):
            raise ValueError("`rope` must be a subset of the variables in `data`")
        if not all(isinstance(v, tuple) and len(v) == 2 for v in rope.values()):
            raise ValueError("`rope` must be a dict of tuples of length 2")
    elif isinstance(rope, xr.Dataset):
        if rope_dim not in rope.dims:
            raise ValueError(f"{rope_dim} is not a dimension of `rope`")
        if (rope_len := rope.sizes[rope_dim]) != 2:
            raise ValueError(f"Length of {rope_dim} dim must be 2 but is {rope_len}")
    else:
        try:
            rope = np.array(rope)
        except ValueError as err:
            raise ValueError(
                "`rope` must be a dict, Dataset or array-like, failed to convert to array"
            ) from err
        if len(rope) != 2:
            raise ValueError("`rope` must be a tuple of length 2")

    if ci_kind == "eti":
        c_i = dataset.azstats.eti(prob=ci_prob, dim=sample_dims)
    else:
        c_i = dataset.azstats.hdi(prob=ci_prob, dim=sample_dims)

    ci_low = c_i.sel(ci_bound="lower")
    ci_high = c_i.sel(ci_bound="upper")

    in_ci = (dataset >= ci_low) & (dataset <= ci_high)

    rope = references_to_dataset(rope, dataset, sample_dims=sample_dims, ref_dim=rope_dim)

    ci_samples = dataset.where(in_ci)
    in_rope = (ci_samples >= rope.sel({rope_dim: 0})) & (ci_samples <= rope.sel({rope_dim: 1}))

    proportion = (in_rope.sum(dim=sample_dims) / in_ci.sum(dim=sample_dims)) * 100

    return proportion


def mean(
    data,
    dim=None,
    group="posterior",
    var_names=None,
    filter_vars=None,
    coords=None,
    round_to=None,
    skipna=False,
    **kwargs,
):
    r"""Compute the mean.

    The mean is the average value of a set of numbers, calculated by adding them together
    and dividing by the number of values.


    Parameters
    ----------
    data : array-like, DataArray, Dataset, DataTree, DataArrayGroupBy, DatasetGroupBy, or idata-like
        Input data. It will have different pre-processing applied to it depending on its type:

        - array-like: call array layer within ``arviz-stats``.
        - xarray object: apply dimension aware function to all relevant subsets
        - others: passed to :func:`arviz_base.convert_to_dataset` then treated as
          :class:`xarray.Dataset`. This option is discouraged due to needing this conversion
          which is completely automated and will be needed again in future executions or
          similar functions.

          It is recommended to first perform the conversion manually and then call
          ``arviz_stats.mean``. This allows controlling the conversion step and inspecting
          its results.
    dim : sequence of hashable, optional
        Dimensions over which to compute the mean. Defaults to ``rcParams["data.sample_dims"]``.
    group : hashable, default "posterior"
        Group on which to compute the mean
    var_names : str or list of str, optional
        Names of the variables for which the mean should be computed.
    filter_vars : {None, "like", "regex"}, default None
    coords : dict, optional
        Dictionary of dimension/index names to coordinate values defining a subset
        of the data for which to perform the computation.
    round_to: int or str or None, optional
        If integer, number of decimal places to round the result. Integers can be negative.
        If string of the form '2g' number of significant digits to round the result.
        Defaults to rcParams["stats.round_to"] if None. Use the string "None" or "none" to
        return raw numbers.
    skipna: bool, default False
        If True, ignore NaN values.
    **kwargs : any, optional
        Forwarded to the array or dataarray interface for mean.

    Returns
    -------
    ndarray, DataArray, Dataset, DataTree
        Requested mean of the provided input.

    See Also
    --------
    :func:`arviz_stats.median`, :func:`arviz_stats.mode`


    Examples
    --------
    Calculate the mean of a Normal random variable:

    .. ipython::

        In [1]: import arviz_stats as azs
           ...: import numpy as np
           ...: data = np.random.default_rng().normal(size=2000)
           ...: azs.mean(data)

    Calculate the means for specific variables:

    .. ipython::

        In [1]: import arviz_base as azb
           ...: dt = azb.load_arviz_data("centered_eight")
           ...: azs.mean(dt, var_names=["mu", "theta"])

    Calculate the means excluding the school dimension:

    .. ipython::

        In [1]: azs.mean(dt, dim=["chain", "draw"])
    """
    if round_to is None:
        round_to = rcParams["stats.round_to"]

    return _apply_multi_input_function(
        "mean",
        data,
        dim,
        "dim",
        group=group,
        var_names=var_names,
        filter_vars=filter_vars,
        coords=coords,
        round_to=round_to,
        skipna=skipna,
        **kwargs,
    )


def median(
    data,
    dim=None,
    group="posterior",
    var_names=None,
    filter_vars=None,
    coords=None,
    round_to=None,
    skipna=False,
    **kwargs,
):
    r"""Compute the median.

    The median is the middle value of a set of numbers, half of the numbers are above the median
    and half are below.


    Parameters
    ----------
    data : array-like, DataArray, Dataset, DataTree, DataArrayGroupBy, DatasetGroupBy, or idata-like
        Input data. It will have different pre-processing applied to it depending on its type:

        - array-like: call array layer within ``arviz-stats``.
        - xarray object: apply dimension aware function to all relevant subsets
        - others: passed to :func:`arviz_base.convert_to_dataset` then treated as
          :class:`xarray.Dataset`. This option is discouraged due to needing this conversion
          which is completely automated and will be needed again in future executions or
          similar functions.

          It is recommended to first perform the conversion manually and then call
          ``arviz_stats.median``. This allows controlling the conversion step and inspecting
          its results.
    dim : sequence of hashable, optional
        Dimensions over which to compute the median. Defaults to ``rcParams["data.sample_dims"]``.
    group : hashable, default "posterior"
        Group on which to compute the median
    var_names : str or list of str, optional
        Names of the variables for which the median should be computed.
    filter_vars : {None, "like", "regex"}, default None
    coords : dict, optional
        Dictionary of dimension/index names to coordinate values defining a subset
        of the data for which to perform the computation.
    round_to: int or str or None, optional
        If integer, number of decimal places to round the result. Integers can be negative.
        If string of the form '2g' number of significant digits to round the result.
        Defaults to rcParams["stats.round_to"] if None. Use the string "None" or "none" to
        return raw numbers.
    skipna: bool, default False
        If True, ignore NaN values.
    **kwargs : any, optional
        Forwarded to the array or dataarray interface for median.

    Returns
    -------
    ndarray, DataArray, Dataset, DataTree
        Requested median of the provided input.

    See Also
    --------
    :func:`arviz_stats.mean`, :func:`arviz_stats.mode`


    Examples
    --------
    Calculate the median of a Normal random variable:

    .. ipython::

        In [1]: import arviz_stats as azs
           ...: import numpy as np
           ...: data = np.random.default_rng().normal(size=2000)
           ...: azs.median(data)

    Calculate the medians for specific variables:

    .. ipython::

        In [1]: import arviz_base as azb
           ...: dt = azb.load_arviz_data("centered_eight")
           ...: azs.median(dt, var_names=["mu", "theta"])

    Calculate the medians excluding the school dimension:

    .. ipython::

        In [1]: azs.median(dt, dim=["chain", "draw"])
    """
    if round_to is None:
        round_to = rcParams["stats.round_to"]

    return _apply_multi_input_function(
        "median",
        data,
        dim,
        "dim",
        group=group,
        var_names=var_names,
        filter_vars=filter_vars,
        coords=coords,
        round_to=round_to,
        skipna=skipna,
        **kwargs,
    )


def mode(
    data,
    dim=None,
    group="posterior",
    var_names=None,
    filter_vars=None,
    coords=None,
    round_to=None,
    skipna=False,
    **kwargs,
):
    r"""Compute the mode.

    The mode is the value that appears most frequently in a data set.
    If the data is of type float, we assume it is continuous and use the half-sample method [1]_.
    If the data is of type int, we assume it is discrete and use :func:`numpy.unique` to find the
    most frequent value.


    Parameters
    ----------
    data : array-like, DataArray, Dataset, DataTree, DataArrayGroupBy, DatasetGroupBy, or idata-like
        Input data. It will have different pre-processing applied to it depending on its type:

        - array-like: call array layer within ``arviz-stats``.
        - xarray object: apply dimension aware function to all relevant subsets
        - others: passed to :func:`arviz_base.convert_to_dataset` then treated as
          :class:`xarray.Dataset`. This option is discouraged due to needing this conversion
          which is completely automated and will be needed again in future executions or
          similar functions.

          It is recommended to first perform the conversion manually and then call
          ``arviz_stats.mode``. This allows controlling the conversion step and inspecting
          its results.
    dim : sequence of hashable, optional
        Dimensions over which to compute the mode. Defaults to ``rcParams["data.sample_dims"]``.
    group : hashable, default "posterior"
        Group on which to compute the mode
    var_names : str or list of str, optional
        Names of the variables for which the mode should be computed.
    filter_vars : {None, "like", "regex"}, default None
    coords : dict, optional
        Dictionary of dimension/index names to coordinate values defining a subset
        of the data for which to perform the computation.
    round_to: int or str or None, optional
        If integer, number of decimal places to round the result. Integers can be negative.
        If string of the form '2g' number of significant digits to round the result.
        Defaults to rcParams["stats.round_to"] if None. Use the string "None" or "none" to
        return raw numbers.
    skipna: bool, default False
        If True, ignore NaN values.
    **kwargs : any, optional
        Forwarded to the array or dataarray interface for mode.

    Returns
    -------
    ndarray, DataArray, Dataset, DataTree
        Requested mode of the provided input.

    See Also
    --------
    :func:`arviz_stats.mean`, :func:`arviz_stats.median`


    References
    ----------
    .. [1] Bickel DR, Fruehwirth R. *On a Fast, Robust Estimator of the Mode:
       Comparisons to Other Robust Estimators with Applications.* Computational Statistics
       & Data Analysis. 2006. https://doi.org/10.1016/j.csda.2005.07.011
       arXiv preprint https://doi.org/10.48550/arXiv.math/0505419

    Examples
    --------
    Calculate the mode of a Normal random variable:

    .. ipython::

        In [1]: import arviz_stats as azs
           ...: import numpy as np
           ...: data = np.random.default_rng().normal(size=2000)
           ...: azs.mode(data)

    Calculate the modes for specific variables:

    .. ipython::

        In [1]: import arviz_base as azb
           ...: dt = azb.load_arviz_data("centered_eight")
           ...: azs.mode(dt, var_names=["mu", "theta"])

    Calculate the modes excluding the school dimension:

    .. ipython::

        In [1]: azs.mode(dt, dim=["chain", "draw"])
    """
    if round_to is None:
        round_to = rcParams["stats.round_to"]

    return _apply_multi_input_function(
        "mode",
        data,
        dim,
        "dim",
        group=group,
        var_names=var_names,
        filter_vars=filter_vars,
        coords=coords,
        round_to=round_to,
        skipna=skipna,
        **kwargs,
    )


def std(
    data,
    dim=None,
    group="posterior",
    var_names=None,
    filter_vars=None,
    coords=None,
    round_to=None,
    skipna=False,
    **kwargs,
):
    r"""Compute the standard deviation.

    The standard deviation is a measure of the amount of variation or dispersion of a set of values.

    Parameters
    ----------
    data : array-like, DataArray, Dataset, DataTree, DataArrayGroupBy, DatasetGroupBy, or idata-like
        Input data. It will have different pre-processing applied to it depending on its type:

        - array-like: call array layer within ``arviz-stats``.
        - xarray object: apply dimension aware function to all relevant subsets
        - others: passed to :func:`arviz_base.convert_to_dataset` then treated as
          :class:`xarray.Dataset`. This option is discouraged due to needing this conversion
          which is completely automated and will be needed again in future executions or
          similar functions.

          It is recommended to first perform the conversion manually and then call
          ``arviz_stats.std``. This allows controlling the conversion step and inspecting
          its results.
    dim : sequence of hashable, optional
        Dimensions over which to compute the standard deviation.
        Defaults to ``rcParams["data.sample_dims"]``.
    group : hashable, default "posterior"
        Group on which to compute the standard deviation
    var_names : str or list of str, optional
        Names of the variables for which the standard deviation should be computed.
    filter_vars : {None, "like", "regex"}, default None
    coords : dict, optional
        Dictionary of dimension/index names to coordinate values defining a subset
        of the data for which to perform the computation.
    round_to: int or str or None, optional
        If integer, number of decimal places to round the result. Integers can be negative.
        If string of the form '2g' number of significant digits to round the result.
        Defaults to rcParams["stats.round_to"] if None. Use the string "None" or "none" to
        return raw numbers.
    skipna: bool, default False
        If True, ignore NaN values.
    **kwargs : any, optional
        Forwarded to the array or dataarray interface for std.

    Returns
    -------
    ndarray, DataArray, Dataset, DataTree
        Requested standard deviation of the provided input.

    See Also
    --------
    :func:`arviz_stats.var`, :func:`arviz_stats.mad`


    Examples
    --------
    Calculate the standard deviation of a Normal random variable:

    .. ipython::

        In [1]: import arviz_stats as azs
           ...: import numpy as np
           ...: data = np.random.default_rng().normal(size=2000)
           ...: azs.std(data)

    Calculate the standard deviations for specific variables:

    .. ipython::

        In [1]: import arviz_base as azb
           ...: dt = azb.load_arviz_data("centered_eight")
           ...: azs.std(dt, var_names=["mu", "theta"])

    Calculate the standard deviations excluding the school dimension:

    .. ipython::

        In [1]: azs.std(dt, dim=["chain", "draw"])
    """
    if round_to is None:
        round_to = rcParams["stats.round_to"]

    return _apply_multi_input_function(
        "std",
        data,
        dim,
        "dim",
        group=group,
        var_names=var_names,
        filter_vars=filter_vars,
        coords=coords,
        round_to=round_to,
        skipna=skipna,
        **kwargs,
    )


def var(
    data,
    dim=None,
    group="posterior",
    var_names=None,
    filter_vars=None,
    coords=None,
    round_to=None,
    skipna=False,
    **kwargs,
):
    r"""Compute the variance.

    The variance is a measure of the dispersion of a set of values. It is calculated as the
    average of the squared differences from the mean.


    Parameters
    ----------
    data : array-like, DataArray, Dataset, DataTree, DataArrayGroupBy, DatasetGroupBy, or idata-like
        Input data. It will have different pre-processing applied to it depending on its type:

        - array-like: call array layer within ``arviz-stats``.
        - xarray object: apply dimension aware function to all relevant subsets
        - others: passed to :func:`arviz_base.convert_to_dataset` then treated as
          :class:`xarray.Dataset`. This option is discouraged due to needing this conversion
          which is completely automated and will be needed again in future executions or
          similar functions.

          It is recommended to first perform the conversion manually and then call
          ``arviz_stats.var``. This allows controlling the conversion step and inspecting
          its results.
    dim : sequence of hashable, optional
        Dimensions over which to compute the variance.
        Defaults to ``rcParams["data.sample_dims"]``.
    group : hashable, default "posterior"
        Group on which to compute the variance
    var_names : str or list of str, optional
        Names of the variables for which the variance should be computed.
    filter_vars : {None, "like", "regex"}, default None
    coords : dict, optional
        Dictionary of dimension/index names to coordinate values defining a subset
        of the data for which to perform the computation.
    round_to: int or str or None, optional
        If integer, number of decimal places to round the result. Integers can be negative.
        If string of the form '2g' number of significant digits to round the result.
        Defaults to rcParams["stats.round_to"] if None. Use the string "None" or "none" to
        return raw numbers.
    skipna: bool, default False
        If True, ignore NaN values.
    **kwargs : any, optional
        Forwarded to the array or dataarray interface for var.

    Returns
    -------
    ndarray, DataArray, Dataset, DataTree
        Requested variance of the provided input.

    See Also
    --------
    :func:`arviz_stats.std`, :func:`arviz_stats.mad`


    Examples
    --------
    Calculate the variance of a Normal random variable:

    .. ipython::

        In [1]: import arviz_stats as azs
           ...: import numpy as np
           ...: data = np.random.default_rng().normal(size=2000)
           ...: azs.var(data)

    Calculate the variances for specific variables:

    .. ipython::

        In [1]: import arviz_base as azb
           ...: dt = azb.load_arviz_data("centered_eight")
           ...: azs.var(dt, var_names=["mu", "theta"])

    Calculate the variances excluding the school dimension:

    .. ipython::

        In [1]: azs.var(dt, dim=["chain", "draw"])
    """
    if round_to is None:
        round_to = rcParams["stats.round_to"]

    return _apply_multi_input_function(
        "var",
        data,
        dim,
        "dim",
        group=group,
        var_names=var_names,
        filter_vars=filter_vars,
        coords=coords,
        round_to=round_to,
        skipna=skipna,
        **kwargs,
    )


def mad(
    data,
    dim=None,
    group="posterior",
    var_names=None,
    filter_vars=None,
    coords=None,
    round_to=None,
    skipna=False,
    **kwargs,
):
    r"""Compute the median absolute deviation (MAD).

    The MAD is a robust measure of the variability of a univariate sample of quantitative data.
    It is the median of the absolute deviations from the median of the data.

    Parameters
    ----------
    data : array-like, DataArray, Dataset, DataTree, DataArrayGroupBy, DatasetGroupBy, or idata-like
        Input data. It will have different pre-processing applied to it depending on its type:

        - array-like: call array layer within ``arviz-stats``.
        - xarray object: apply dimension aware function to all relevant subsets
        - others: passed to :func:`arviz_base.convert_to_dataset` then treated as
          :class:`xarray.Dataset`. This option is discouraged due to needing this conversion
          which is completely automated and will be needed again in future executions or
          similar functions.

          It is recommended to first perform the conversion manually and then call
          ``arviz_stats.mad``. This allows controlling the conversion step and inspecting
          its results.
    dim : sequence of hashable, optional
        Dimensions over which to compute the MAD. Defaults to ``rcParams["data.sample_dims"]``.
    group : hashable, default "posterior"
        Group on which to compute the MAD
    var_names : str or list of str, optional
        Names of the variables for which the MAD should be computed.
    filter_vars : {None, "like", "regex"}, default None
    coords : dict, optional
        Dictionary of dimension/index names to coordinate values defining a subset
        of the data for which to perform the computation.
    round_to: int or str or None, optional
        If integer, number of decimal places to round the result. Integers can be negative.
        If string of the form '2g' number of significant digits to round the result.
        Defaults to rcParams["stats.round_to"] if None. Use the string "None" or "none" to
        return raw numbers.
    skipna: bool, default False
        If True, ignore NaN values.
    **kwargs : any, optional
        Forwarded to the array or dataarray interface for mad.

    Returns
    -------
    ndarray, DataArray, Dataset, DataTree
        Requested mad of the provided input.

    See Also
    --------
    :func:`arviz_stats.iqr`, :func:`arviz_stats.std`


    Examples
    --------
    Calculate the median absolute deviation of a Normal random variable:

    .. ipython::

        In [1]: import arviz_stats as azs
           ...: import numpy as np
           ...: data = np.random.default_rng().normal(size=2000)
           ...: azs.mad(data)

    Calculate the median absolute deviations for specific variables:

    .. ipython::

        In [1]: import arviz_base as azb
           ...: dt = azb.load_arviz_data("centered_eight")
           ...: azs.mad(dt, var_names=["mu", "theta"])

    Calculate the median absolute deviations excluding the school dimension:

    .. ipython::

        In [1]: azs.mad(dt, dim=["chain", "draw"])
    """
    if round_to is None:
        round_to = rcParams["stats.round_to"]

    return _apply_multi_input_function(
        "mad",
        data,
        dim,
        "dim",
        group=group,
        var_names=var_names,
        filter_vars=filter_vars,
        coords=coords,
        round_to=round_to,
        skipna=skipna,
        **kwargs,
    )


def iqr(
    data,
    dim=None,
    group="posterior",
    var_names=None,
    filter_vars=None,
    coords=None,
    quantiles=(0.25, 0.75),
    round_to=None,
    skipna=False,
    **kwargs,
):
    r"""Compute the interquantile range.

    The interquantile range (IQR) is a measure of statistical dispersion, being equal to the
    difference between two quantiles. The most common choice for the quantiles it to use the
    0.25 and 0.75 quantiles. This is known as the interquartile range.

    Parameters
    ----------
    data : array-like, DataArray, Dataset, DataTree, DataArrayGroupBy, DatasetGroupBy, or idata-like
        Input data. It will have different pre-processing applied to it depending on its type:

        - array-like: call array layer within ``arviz-stats``.
        - xarray object: apply dimension aware function to all relevant subsets
        - others: passed to :func:`arviz_base.convert_to_dataset` then treated as
          :class:`xarray.Dataset`. This option is discouraged due to needing this conversion
          which is completely automated and will be needed again in future executions or
          similar functions.

          It is recommended to first perform the conversion manually and then call
          ``arviz_stats.iqr``. This allows controlling the conversion step and inspecting
          its results.
    dim : sequence of hashable, optional
        Dimensions over which to compute the interquantile range.
        Defaults to ``rcParams["data.sample_dims"]``.
    group : hashable, default "posterior"
        Group on which to compute the interquantile range
    var_names : str or list of str, optional
        Names of the variables for which the interquantile range should be computed.
    filter_vars : {None, "like", "regex"}, default None
    coords : dict, optional
        Dictionary of dimension/index names to coordinate values defining a subset
        of the data for which to perform the computation.
    quantiles : tuple of float, default (0.25, 0.75)
        Quantiles to use for the interquantile range calculation. Must be between 0 and 1.
    round_to: int or str or None, optional
        If integer, number of decimal places to round the result. Integers can be negative.
        If string of the form '2g' number of significant digits to round the result.
        Defaults to rcParams["stats.round_to"] if None. Use the string "None" or "none" to
        return raw numbers.
    skipna: bool, default False
        If True, ignore NaN values.
    **kwargs : any, optional
        Forwarded to the array or dataarray interface for iqr.

    Returns
    -------
    ndarray, DataArray, Dataset, DataTree
        Requested interquantile range of the provided input.

    See Also
    --------
    :func:`arviz_stats.std`, :func:`arviz_stats.mad`


    Examples
    --------
    Calculate the interquantile range of a Normal random variable:

    .. ipython::

        In [1]: import arviz_stats as azs
           ...: import numpy as np
           ...: data = np.random.default_rng().normal(size=2000)
           ...: azs.iqr(data)

    Calculate the interquantile ranges for specific variables:

    .. ipython::

        In [1]: import arviz_base as azb
           ...: dt = azb.load_arviz_data("centered_eight")
           ...: azs.iqr(dt, var_names=["mu", "theta"])

    Calculate the interquantile ranges excluding the school dimension:

    .. ipython::

        In [1]: azs.iqr(dt, dim=["chain", "draw"])
    """
    if round_to is None:
        round_to = rcParams["stats.round_to"]

    return _apply_multi_input_function(
        "iqr",
        data,
        dim,
        "dim",
        group=group,
        var_names=var_names,
        filter_vars=filter_vars,
        coords=coords,
        quantiles=quantiles,
        round_to=round_to,
        skipna=skipna,
        **kwargs,
    )
