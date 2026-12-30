# pylint: disable=too-many-lines
"""Class with array functions.

"array" functions work on any dimension array,
batching as necessary.
"""

import warnings

import numpy as np
from scipy.linalg import solve_triangular

from arviz_stats.base.density import _DensityBase
from arviz_stats.base.diagnostics import _DiagnosticsBase
from arviz_stats.base.evidence import fit_gaussian, log_ratios, solve_bridge
from arviz_stats.base.stats_utils import make_ufunc


def process_chain_none(ary, chain_axis, draw_axis):
    """Process array with chain and draw axis to cover the case ``chain_axis=None``."""
    if chain_axis is None:
        ary = np.expand_dims(ary, axis=0)
        chain_axis = 0
        draw_axis = draw_axis + 1 if draw_axis >= 0 else draw_axis
    return ary, chain_axis, draw_axis


def process_chain_none_multi(*arys, chain_axis, draw_axis):
    """Process multiple arrays with chain and draw axis to cover the case ``chain_axis=None``."""
    if chain_axis is None:
        arys = tuple(np.expand_dims(ary, axis=0) for ary in arys)
        chain_axis = 0
        draw_axis = draw_axis + 1 if draw_axis >= 0 else draw_axis
    return (*arys, chain_axis, draw_axis)


def process_ary_axes(ary, axes):
    """Process input array and axes to ensure input core dims are the last ones.

    Parameters
    ----------
    ary : array_like
    axes : int or sequence of int
    """
    if axes is None:
        axes = list(range(ary.ndim))
    if isinstance(axes, int):
        axes = [axes]
    axes = [ax if ax >= 0 else ary.ndim + ax for ax in axes]
    reordered_axes = [i for i in range(ary.ndim) if i not in axes] + list(axes)
    ary = np.transpose(ary, axes=reordered_axes)
    return ary, np.arange(-len(axes), 0, dtype=int)


def _prepare_bivariate_inputs(x, y, axis, weights=None):
    x = np.asarray(x)
    y = np.asarray(y)
    if x.shape != y.shape:
        raise ValueError(f"`x` and `y` must have the same shape. Got {x.shape} and {y.shape}.")
    if weights is not None:
        weights = np.asarray(weights)
        if weights.shape != x.shape:
            raise ValueError(
                "`weights` must have the same shape as `x` and `y`. "
                f"Got {weights.shape} and {x.shape}."
            )

    x, axes = process_ary_axes(x, axis)
    y, _ = process_ary_axes(y, axis)
    if weights is not None:
        weights, _ = process_ary_axes(weights, axis)

    sample_ndim = len(axes)
    batch_shape = x.shape[:-sample_ndim]
    sample_size = int(np.prod(x.shape[-sample_ndim:]))
    x = x.reshape(*batch_shape, sample_size)
    y = y.reshape(*batch_shape, sample_size)
    if weights is not None:
        weights = weights.reshape(*batch_shape, sample_size)
    return x, y, weights, batch_shape


def _apply_bivariate_statistic(func, x, y, axis, weights=None, **func_kwargs):
    x, y, weights, batch_shape = _prepare_bivariate_inputs(x, y, axis, weights)
    results = []
    for index in np.ndindex(batch_shape):
        x_batch = x[index]
        y_batch = y[index]
        valid = np.isfinite(x_batch) & np.isfinite(y_batch)
        batch_kwargs = func_kwargs
        if weights is not None:
            weights_batch = weights[index]
            valid &= np.isfinite(weights_batch)
            batch_kwargs = {**func_kwargs, "weights": weights_batch[valid]}
        if not np.any(valid):
            raise ValueError("No finite paired samples remain after removing invalid values.")
        results.append(func(x_batch[valid], y_batch[valid], **batch_kwargs))

    if not batch_shape:
        return results[0]

    output_count = len(results[0])
    return tuple(
        np.stack([result[output_index] for result in results]).reshape(
            batch_shape + results[0][output_index].shape
        )
        for output_index in range(output_count)
    )


class BaseArray(_DensityBase, _DiagnosticsBase):
    """Class with numpy+scipy only functions that take array inputs.

    Notes
    -----
    If a new dimension is created by the function it must be added at the end of the array.
    Otherwise the functions won't be compatible with :func:`xarray.apply_ufunc`.
    """

    def hdi(
        self,
        ary,
        prob,
        axis=-1,
        method="nearest",
        circular=False,
        max_modes=10,
        skipna=False,
        **kwargs,
    ):
        """Compute highest density interval (HDI) on an array of samples.

        See docstring of :func:`arviz_stats.hdi` for full description of computation
        and arguments.

        Parameters
        ----------
        ary : array-like
        prob : float
        axis : int, sequence of int or None, default -1
        method : str, default "nearest"
            Valid options are "nearest", "multimodal" or "multimodal_sample"
        circular : bool, default False
        max_modes : int, default 10
        skipna : bool, default False
        **kwargs
            For continuous data, multimodal methods pass keywords to KDE with a ``bw`` default
            of "dpi" for circular data, "isj" otherwise.
            For discrete data, ``method="multimodal"`` accepts equal-width histogram ``bins``.
        """
        if not 1 >= prob > 0:
            raise ValueError("The value of `prob` must be in the (0, 1] interval.")
        ary, axes = process_ary_axes(ary, axis)
        is_discrete = np.issubdtype(ary.dtype, np.integer) or np.issubdtype(ary.dtype, np.bool_)
        is_multimodal = method.startswith("multimodal")
        if is_multimodal and circular and is_discrete:
            raise ValueError("Multimodal hdi not supported for discrete circular data.")
        if is_discrete and method == "multimodal_sample":
            raise ValueError("Method multimodal_sample not supported for discrete data.")
        hdi_func = {
            "nearest": self._hdi_nearest,
            "multimodal": (
                self._hdi_multimodal_discrete if is_discrete else self._hdi_multimodal_continuous
            ),
            "multimodal_sample": self._hdi_multimodal_continuous,
        }[method]
        hdi_array = make_ufunc(
            hdi_func,
            n_output=1,
            n_input=1,
            n_dims=len(axes),
        )
        func_kwargs = {
            "prob": prob,
            "skipna": skipna,
            "out_shape": (max_modes, 2) if is_multimodal else (2,),
            "circular": circular,
        }
        if is_multimodal:
            func_kwargs["max_modes"] = max_modes
            if is_discrete:
                func_kwargs.pop("circular")
                func_kwargs.pop("skipna")
            else:
                func_kwargs["bw"] = "isj" if not circular else "dpi"
            func_kwargs.update(kwargs)
        else:
            extra_kwargs = list(kwargs.keys())
            if "hdi_prob" in kwargs:
                raise TypeError(
                    "hdi got an unexpected keyword argument: 'hdi_prob'. "
                    "The 'hdi_prob' argument was renamed to 'prob' in arviz-stats 1.0. "
                    "Use 'prob' instead (e.g. prob=0.95). "
                    "See the HDI Function Changes section in the migration guide: "
                    "https://python.arviz.org/en/stable/user_guide/migration_guide.html#hdi-function-changes"
                )
            if len(extra_kwargs) == 1:
                raise TypeError(f"hdi got an unexpected keyword argument: '{extra_kwargs[0]}'")
            if len(extra_kwargs) > 1:
                raise TypeError(f"hdi got unexpected keyword arguments: {extra_kwargs}")
        if method == "multimodal_sample":
            func_kwargs["from_sample"] = True

        result = hdi_array(ary, **func_kwargs)
        if is_multimodal:
            mode_mask = [np.all(np.isnan(result[..., i, :])) for i in range(result.shape[-2])]
            result = result[..., ~np.array(mode_mask), :]
        return result

    def ess(
        self,
        ary,
        chain_axis=-2,
        draw_axis=-1,
        method="bulk",
        relative=False,
        prob=None,
        circular=False,
    ):
        """Compute of ess on array-like inputs.

        See docstring of :func:`arviz_stats.ess` for full description of computation
        and arguments.

        Parameters
        ----------
        ary : array-like
        chain_axis : int, default -2
        draw_axis : int, default -1
        method : str, default "bulk"
        relative : bool, default False
        prob : float or (float, float), default None
            When using the array interface, `prob` is a required argument for
            the "tail", "quantile" (as float) and "local" (as tuple) methods.
        circular : bool, default False
        """
        method = method.lower()
        # fmt: off
        valid_methods = {
            "bulk", "tail", "mean", "sd", "quantile", "local", "median", "mad",
            "z_scale", "folded", "identity"
        }
        # fmt: on
        if method not in valid_methods:
            raise ValueError(f"Requested method '{method}' but it must be one of {valid_methods}")
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        ary, _ = process_ary_axes(ary, [chain_axis, draw_axis])
        ess_func = getattr(self, f"_ess_{method}")
        func_kwargs = {"relative": relative, "circular": circular}
        if prob is not None:
            func_kwargs["prob"] = prob
        ess_array = make_ufunc(ess_func, n_output=1, n_input=1, n_dims=2, ravel=False)
        return ess_array(ary, **func_kwargs)

    def rhat(self, ary, chain_axis=-2, draw_axis=-1, method="rank", circular=False):
        """Compute of rhat on array-like inputs.

        See docstring of :func:`arviz_stats.rhat` for full description of computation
        and arguments.

        Parameters
        ----------
        ary : array-like
        chain_axis : int, default -2
        draw_axis : int, default -1
        method : str, default "rank"
        circular : bool, default False
        """
        method = method.lower()
        valid_methods = {"rank", "folded", "z_scale", "split", "identity"}
        if method not in valid_methods:
            raise ValueError(f"Requested method '{method}' but it must be one of {valid_methods}")
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        ary, _ = process_ary_axes(ary, [chain_axis, draw_axis])
        rhat_func = getattr(self, f"_rhat_{method}")
        rhat_array = make_ufunc(rhat_func, n_output=1, n_input=1, n_dims=2, ravel=False)
        return rhat_array(ary, circular=circular)

    def rhat_nested(self, ary, superchain_ids, method="rank", chain_axis=-2, draw_axis=-1):
        """Compute nested rhat on array-like inputs.

        See docstring of :func:`arviz_stats.rhat_nested` for full description of computation
        and arguments.

        Parameters
        ----------
        ary : array-like
        superchain_ids : array-like
        chain_axis : int, default -2
        draw_axis : int, default -1
        method : str, default "rank"
        """
        method = method.lower()
        valid_methods = {"rank", "folded", "z_scale", "split", "identity"}
        if method not in valid_methods:
            raise ValueError(f"Requested method '{method}' but it must be one of {valid_methods}")
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        ary, _ = process_ary_axes(ary, [chain_axis, draw_axis])
        rhat_func = getattr(self, f"_rhat_nested_{method}")
        rhat_ufunc = make_ufunc(rhat_func, n_output=1, n_input=1, n_dims=2, ravel=False)
        return rhat_ufunc(ary, superchain_ids=superchain_ids)

    def mcse(self, ary, chain_axis=-2, draw_axis=-1, method="mean", prob=None, circular=False):
        """Compute of mcse on array-like inputs.

        See docstring of :func:`arviz_stats.mcse` for full description of computation
        and arguments.

        Parameters
        ----------
        ary : array-like
        chain_axis : int, default -2
        draw_axis : int, default -1
        method : str, default "mean"
        prob : float, default None
            When using the array interface, `prob` is a required argument for
            "quantile" method.
        circular : bool, default False
            Whether to treat the data as circular.
        """
        method = method.lower()
        valid_methods = {"mean", "sd", "median", "quantile"}
        if method not in valid_methods:
            raise ValueError(f"Requested method '{method}' but it must be one of {valid_methods}")
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        ary, _ = process_ary_axes(ary, [chain_axis, draw_axis])
        mcse_func = getattr(self, f"_mcse_{method}")
        func_kwargs = {"circular": circular}
        if prob is not None:
            func_kwargs["prob"] = prob
        mcse_array = make_ufunc(mcse_func, n_output=1, n_input=1, n_dims=2, ravel=False)
        return mcse_array(ary, **func_kwargs)

    def pareto_min_ss(self, ary, chain_axis=-2, draw_axis=-1, prob=None):
        """Compute minimum effective sample size.

        See docstring of :func:`arviz_stats.pareto_min_ss` for full description of computation
        and arguments.

        Parameters
        ----------
        ary : array-like
        chain_axis : int, default -2
        draw_axis : int, default -1
        prob : float
            Probability for the tail ESS used to compute the relative efficiency.
            A float ``p`` uses the ``p`` and ``1 - p`` quantiles. Required argument.
        """
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        ary, _ = process_ary_axes(ary, [chain_axis, draw_axis])
        pms_array = make_ufunc(self._pareto_min_ss, n_output=1, n_input=1, n_dims=2, ravel=False)
        return pms_array(ary, prob=prob)

    def psislw(self, ary, r_eff=1, axis=-1):
        """Compute log weights for Pareto-smoothed importance sampling (PSIS) method.

        Parameters
        ----------
        ary : array-like
        r_eff : float, default 1
        axis : int, sequence of int or None, default -1

        Returns
        -------
        log_weights : array-like
            Same shape as `ary` but `axis` dimensions moved to the end
        khat : array-like
            Shape of `ary` minus dimensions indicated in `axis`
        """
        ary, axes = process_ary_axes(ary, axis)
        psl_ufunc = make_ufunc(
            self._psislw,
            n_output=2,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return psl_ufunc(ary, out_shape=[(ary.shape[i] for i in axes), []], r_eff=r_eff)

    def bfmi(self, ary, chain_axis=-2, draw_axis=-1):
        """Calculate the estimated Bayesian fraction of missing information."""
        no_chain = chain_axis is None
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        ary, _ = process_ary_axes(ary, [chain_axis, draw_axis])
        bfmi_ufunc = make_ufunc(
            self._bfmi,
            n_output=1,
            n_input=1,
            n_dims=2,
            ravel=False,
        )
        bfmi_array = bfmi_ufunc(ary, out_shape=(ary.shape[-2],))
        if no_chain:
            bfmi_array = bfmi_array[..., 0]
        return bfmi_array

    def pareto_khat(
        self,
        ary,
        chain_axis=-2,
        draw_axis=-1,
        r_eff=None,
        tail="both",
        log_weights=False,
        prob=None,
    ):
        """Compute Pareto k-hat diagnostic.

        Parameters
        ----------
        ary : array-like
        chain_axis : int, default -2
        draw_axis : int, default -1
        r_eff : float
        tail : str
        log_weights : bool
        prob : float, optional
            Probability for the tail ESS used to compute `r_eff`.
            A float ``p`` uses the ``p`` and ``1 - p`` quantiles.
            Required when `r_eff` is not given.
        """
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        ary, _ = process_ary_axes(ary, [chain_axis, draw_axis])

        def _khat_wrapper(current_slice):
            return self._pareto_khat(
                current_slice, prob, r_eff=r_eff, tail=tail, log_weights=log_weights
            )[1]

        khat_ufunc = make_ufunc(_khat_wrapper, n_output=1, n_input=1, n_dims=2, ravel=False)
        return khat_ufunc(ary, out_shape=())

    def power_scale_lw(self, ary, alpha=0, axis=-1, prob=None):
        """Compute log weights for power-scaling component by alpha.

        Parameters
        ----------
        ary : array-like
        alpha : float, default 0
        axis : int, sequence of int or None, default -1
        prob : float
            Probability for the tail ESS used to compute the relative efficiency.
            A float ``p`` uses the ``p`` and ``1 - p`` quantiles. Required argument.
        """
        ary, axes = process_ary_axes(ary, axis)
        sample_shape = tuple(ary.shape[i] for i in axes)
        psl_ufunc = make_ufunc(
            self._power_scale_lw,
            n_output=2,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return psl_ufunc(ary, out_shape=(sample_shape, ()), alpha=alpha, prob=prob)

    def power_scale_sense(
        self, ary, lower_w, upper_w, lower_alpha, upper_alpha, chain_axis=-2, draw_axis=-1
    ):
        """Compute power-scaling sensitivity.

        Parameters
        ----------
        ary, lower_w, upper_w : array-like
            All 3 input arrays should have the same shape
        lower_alpha, upper_alpha : float
        chain_axis : int, default -2
        draw_axis : int, default -1
        """
        ary, lower_w, upper_w, chain_axis, draw_axis = process_chain_none_multi(
            ary, lower_w, upper_w, chain_axis=chain_axis, draw_axis=draw_axis
        )
        ary, _ = process_ary_axes(ary, [chain_axis, draw_axis])
        lower_w, _ = process_ary_axes(lower_w, [chain_axis, draw_axis])
        upper_w, _ = process_ary_axes(upper_w, [chain_axis, draw_axis])
        pss_array = make_ufunc(
            self._power_scale_sense, n_output=1, n_input=3, n_dims=2, ravel=False
        )
        return pss_array(ary, lower_w, upper_w, lower_alpha=lower_alpha, upper_alpha=upper_alpha)

    def compute_ranks(self, ary, axis=-1, relative=False):
        """Compute unique ranks of MCMC samples.

        Equal values are assigned randomly ordered ranks using a fixed seed,
        so repeated calls with the same input give the same result.

        Parameters
        ----------
        ary : array-like
        axis : int, sequence of int or None, default -1
        relative : bool, default False
        """
        ary, axes = process_ary_axes(ary, axis)
        compute_ranks_ufunc = make_ufunc(
            self._compute_ranks,
            n_output=1,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return compute_ranks_ufunc(ary, out_shape=(ary.shape[i] for i in axes), relative=relative)

    def get_bins(self, ary, axis=-1, bins="arviz"):
        """Compute default bins.

        Parameters
        ----------
        ary : array-like
        axis : int, sequence of int or None, default -1
        bins : str, scalar or array-like, default "arviz"
        """
        ary, axes = process_ary_axes(ary, axis)
        get_bininfo_ufunc = make_ufunc(
            self._get_bininfo,
            n_output=3,
            n_input=1,
            n_dims=len(axes),
        )
        # TODO: improve handling of array_like bins
        x_min, x_max, width = get_bininfo_ufunc(ary, bins=bins)
        mask = np.isfinite(width) & (width > 0)

        valid_n_bins = np.ceil((x_max[mask] - x_min[mask]) / width[mask])
        constant = x_min == x_max
        is_discrete = ary.dtype.kind in "iub"
        if is_discrete:
            # keep each slice's integer width, narrower slices get zero width bins on the right
            n_bins = max(1, int(np.max(valid_n_bins)))
            last_edge = np.where(constant, np.inf, x_min + width * np.ceil((x_max - x_min) / width))
            x_max = np.where(constant, x_max, x_min + width * n_bins)
        else:
            n_bins = max(1, int(np.ceil(np.mean(valid_n_bins)))) if valid_n_bins.size else 1
        if np.any(constant):
            warnings.warn("Your data appears to have a single value or no finite values")
            x_min = np.where(constant, x_min - 1e-6, x_min)
            x_max = np.where(constant, x_max + 1e-6, x_max)
        bins = np.moveaxis(np.linspace(x_min, x_max, n_bins + 1), 0, -1)
        if is_discrete:
            bins = np.minimum(bins, last_edge[..., None])
        return bins

    def _get_bivariate_counts(self, x, y, axis, weights=None, bounds=None):
        """Compute default in 2D.

        Applies the ``bins="arviz"`` rule with ``d=2`` to each marginal of
        every batch slice and reduces the batch to shared counts so all
        slices use the same grid.

        Parameters
        ----------
        x, y : array-like
            Paired samples with identical shapes.
        axis : int, sequence of int or None
            Axis or axes along which to reduce.
        weights : array-like, optional
            Sample weights with the same shape as ``x`` and ``y``. Samples with
            non-finite weights are ignored.
        bounds : array-like, optional
            ``((xmin, xmax), (ymin, ymax))`` limits (or a flat 4-element
            sequence with the same meaning). When provided, implied counts
            cover these limits instead of the data range.

        Returns
        -------
        tuple of int
            Numbers of bins in the x and y directions.
        """
        x, y, weights, _ = _prepare_bivariate_inputs(x, y, axis, weights)
        valid = np.isfinite(x) & np.isfinite(y)
        if weights is not None:
            valid &= np.isfinite(weights)
        if not np.all(valid):
            x = np.where(valid, x, np.nan)
            y = np.where(valid, y, np.nan)

        bininfo_ufunc = make_ufunc(self._get_bininfo, n_output=3, n_input=1, n_dims=1)
        x_min, x_max, width_x = bininfo_ufunc(x, d=2)
        y_min, y_max, width_y = bininfo_ufunc(y, d=2)
        if bounds is not None and np.size(bounds) == 4:
            (x_min, x_max), (y_min, y_max) = np.asarray(bounds, dtype=float).reshape(2, 2)

        with np.errstate(divide="ignore", invalid="ignore"):
            n_x = np.asarray(np.ceil((x_max - x_min) / width_x))
            n_y = np.asarray(np.ceil((y_max - y_min) / width_y))
        mask = (
            np.isfinite(width_x)
            & (width_x > 0)
            & np.isfinite(width_y)
            & (width_y > 0)
            & np.isfinite(n_x)
            & (n_x >= 1)
            & np.isfinite(n_y)
            & (n_y >= 1)
        )
        if not np.any(mask):
            return 2, 2
        return (
            max(1, int(np.ceil(np.mean(n_x[mask])))),
            max(1, int(np.ceil(np.mean(n_y[mask])))),
        )

    def _get_circular_bins(self, ary, bins, n_axes):
        """Compute circular bin edges for each slice, padded to a common number of bins."""
        if isinstance(bins, np.ndarray):
            return bins
        bininfo_ufunc = make_ufunc(self._circular_bininfo, n_output=3, n_input=1, n_dims=n_axes)
        start, width, n_bins = bininfo_ufunc(ary, bins=bins)
        edges = start[..., None] + width[..., None] * np.arange(int(np.nanmax(n_bins)) + 1)
        # slices with fewer bins end in zero width bins
        return np.minimum(edges, (start + width * n_bins)[..., None])

    # pylint: disable=redefined-builtin, too-many-return-statements
    # noqa: PLR0911
    def histogram(
        self, ary, bins=None, range=None, weights=None, axis=-1, density=True, circular=False
    ):
        """Compute a histogram over one or more axes.

        Parameters
        ----------
        ary : array-like
        bins : int, ndarray or "auto", optional
            Number of equal-width bins or an array of bin edges. For ``ary`` of shape
            ``(n_chains, n_draws)``, pass edges of shape ``(n_chains, n_edges)`` with
            the default ``axis=-1`` or ``(n_edges,)`` with ``axis=None``.
            By default or with ``"auto"``, estimate the edges from the data.
        range : (float, float), optional
            Lower and upper limits when ``bins`` is an integer.
        weights : array-like, optional
            Sample weights with the same shape as ``ary``.
        axis : int, sequence of int or None, default -1
            Axis or axes along which to reduce. If None, reduce over all axes.
        density : bool, default True
            If True, normalize each histogram to have unit area. If False, return
            counts or sums of weights.
        circular : bool, default False
            Whether `ary` holds angles in radians. The bins then start in the largest gap
            between draws and have equal widths, and `range` is ignored.

        Returns
        -------
        hist, bin_edges : array_like
            The shape of `hist` will be that of `ary` minus the dimensions in `axis`
            plus an extra dimension of length ``nbins``, same for `bin_edges` with
            the difference the extra dimension has length ``nbins+1``.
        """
        if axis is None:
            axis = np.arange(ary.ndim)
        if isinstance(axis, int):
            axis = [axis]
        axes = [ax if ax >= 0 else ary.ndim + ax for ax in axis]
        reordered_axes = [i for i in np.arange(ary.ndim) if i not in axes] + list(axes)
        if weights is not None:
            if ary.shape != weights.shape:
                raise ValueError(
                    "`weights` must have the same shape as `ary`. "
                    f"Got ary.shape={ary.shape}, weights.shape={weights.shape}"
                )
            weights = np.transpose(weights, axes=reordered_axes)
        ary = np.transpose(ary, axes=reordered_axes)
        broadcased_shape = ary.shape[: -len(axes)]
        if circular:
            bins = self._get_circular_bins(ary, bins, len(axes))
            # move the angles into the 2π window covered by the bins
            start = bins[..., :1].reshape(bins.shape[:-1] + (1,) * len(axes))
            ary = start + np.mod(ary - start, 2 * np.pi)
            range = None

        if bins is None or (isinstance(bins, str) and bins == "auto"):
            bins = self.get_bins(ary, axis=np.arange(-len(axes), 0, dtype=int))
        elif isinstance(bins, int):
            # avoid broadcasting over bins -> can't be positional argument
            if (range is None) or (np.size(range) == 2):
                # avoid broadcasting over range
                if weights is not None:
                    # ensure broadcasting over weights
                    histogram_ufunc = make_ufunc(
                        lambda ary, weights: self._histogram(
                            ary, bins=bins, range=range, weights=weights, density=density
                        ),
                        n_output=2,
                        n_input=2,
                        n_dims=len(axes),
                    )
                    return histogram_ufunc(ary, weights, shape_from_1st=True)
                # avoid broadcasting over weights -> no broadcasting anywhere
                histogram_ufunc = make_ufunc(
                    self._histogram, n_output=2, n_input=1, n_dims=len(axes)
                )
                return histogram_ufunc(
                    ary, bins=bins, range=range, density=density, shape_from_1st=True
                )
            # ensure broadcasting over range
            if range.shape[:-1] != broadcased_shape:
                expected_shape = broadcased_shape + (2,)
                raise ValueError(
                    "`range` has incompatible shape. "
                    f"Expected shape {expected_shape}, "
                    f"got range.shape={range.shape}"
                )
            if weights is not None:
                # ensure broadcasting over weights
                histogram_ufunc = make_ufunc(
                    lambda ary, range, weights: self._histogram(
                        ary, bins=bins, range=range, weights=weights, density=density
                    ),
                    n_output=2,
                    n_input=3,
                    n_dims=len(axes),
                )
                return histogram_ufunc(ary, range, weights, shape_from_1st=True)
            # avoid broadcasting over weights while broadcasting over range
            histogram_ufunc = make_ufunc(
                lambda ary, range: self._histogram(ary, bins=bins, range=range, density=density),
                n_output=2,
                n_input=2,
                n_dims=len(axes),
            )
            return histogram_ufunc(ary, range, shape_from_1st=True)
        # ensure broadcasting over bins
        if bins.shape[:-1] != broadcased_shape:
            raise ValueError(
                "`bins` has incompatible shape. "
                f"Expected leading dimensions {broadcased_shape}, "
                f"got bins.shape={bins.shape}"
            )
        if (range is None) or (np.size(range) == 2):
            # avoid broadcasting over range
            if weights is not None:
                # ensure broadcasting over weights
                histogram_ufunc = make_ufunc(
                    lambda ary, bins, weights: self._histogram(
                        ary, bins=bins, range=range, weights=weights, density=density
                    ),
                    n_output=2,
                    n_input=3,
                    n_dims=len(axes),
                )
                return histogram_ufunc(ary, bins, weights, shape_from_1st=True)
            # avoid broadcasting over weights
            histogram_ufunc = make_ufunc(
                lambda ary, bins: self._histogram(ary, bins=bins, range=range, density=density),
                n_output=2,
                n_input=2,
                n_dims=len(axes),
            )
            return histogram_ufunc(ary, bins, shape_from_1st=True)
        # ensure broadcasting over range
        if range.shape[:-1] != broadcased_shape:
            expected_shape = broadcased_shape + (2,)
            raise ValueError(
                "`range` has incompatible shape. "
                f"Expected shape {expected_shape}, "
                f"got range.shape={range.shape}"
            )
        if weights is not None:
            # ensure broadcasting over weights
            histogram_ufunc = make_ufunc(
                lambda ary, bins, range, weights: self._histogram(
                    ary, bins=bins, range=range, weights=weights, density=density
                ),
                n_output=2,
                n_input=4,
                n_dims=len(axes),
            )
            return histogram_ufunc(ary, bins, range, weights, shape_from_1st=True)
        # avoid broadcasting over weights
        histogram_ufunc = make_ufunc(
            lambda ary, bins, range: self._histogram(ary, bins=bins, range=range, density=density),
            n_output=2,
            n_input=3,
            n_dims=len(axes),
        )
        return histogram_ufunc(ary, bins, range, shape_from_1st=True)

    def histogram2d(self, x, y, bins=None, range=None, weights=None, axis=-1, density=True):
        """Compute a batched two-dimensional histogram.

        Parameters
        ----------
        x, y : array-like
            Paired samples with identical shapes.
        weights : array-like, optional
            Sample weights with the same shape as ``x`` and ``y``.
        bins : None, str, int or array-like or pair, default None
            Bin specification passed to :func:`numpy.histogram2d`. ``None`` or
            ``"auto"`` applies the default two-dimensional bin rule to each
            marginal, reduced to shared counts over batched input.
        range : array-like, optional
            ``((xmin, xmax), (ymin, ymax))`` passed to :func:`numpy.histogram2d`.
        axis : int, sequence of int or None, default -1
            Axis or axes along which to reduce.
        density : bool, default True
            Normalize the histogram as a probability density.

        Returns
        -------
        histogram, x_edges, y_edges : ndarray
            Histogram values and bin edges, with output dimensions appended after
            any batch dimensions.
        """
        if bins is None or (isinstance(bins, str) and bins == "auto"):
            bins = self._get_bivariate_counts(x, y, axis, weights=weights, bounds=range)
        return _apply_bivariate_statistic(
            self._histogram2d,
            x,
            y,
            axis,
            weights=weights,
            bins=bins,
            range=range,
            density=density,
        )

    def hexbin(
        self, x, y, gridsize="auto", extent=None, weights=None, axis=-1, density=True, regular=True
    ):
        """Compute a batched hexagonal histogram.

        Parameters
        ----------
        x, y : array-like
            Paired samples with identical shapes.
        weights : array-like, optional
            Sample weights with the same shape as ``x`` and ``y``. Values in each
            cell are the sum of its sample weights.
        gridsize : "auto" or int or pair of int, default "auto"
            Number of hexagons in the x and y directions. ``"auto"`` applies the
            default two-dimensional bin rule to each marginal (the counts
            :meth:`histogram2d` would use on those marginals), reduced to shared
            counts over batched input.
            A pair sets both directions explicitly.
        extent : array-like, optional
            Limits ``(xmin, xmax, ymin, ymax)`` of the hexagon grid.
        axis : int, sequence of int or None, default -1
            Axis or axes along which to reduce.
        density : bool, default True
            Divide counts by the valid sample count and hexagon area.
        regular : bool, default True
            Whether to use a regular hexagonal grid. Ignored if ``gridsize`` is not ``"auto"``.

        Returns
        -------
        values, offsets : ndarray
            Values for every cell and their ``(x, y)`` center coordinates.
        """
        if isinstance(gridsize, str):
            if gridsize != "auto":
                raise ValueError('`gridsize` must be "auto", an integer or a pair of integers.')
            nx, ny = self._get_bivariate_counts(x, y, axis, weights=weights, bounds=extent)
            if regular:
                gridsize = max(2, int(round(np.sqrt(nx * ny * 3**0.5 / 2))))
            else:
                hex_nx = max(1, int(round(nx / 2**0.5)))
                hex_ny = max(1, int(round(ny / 2**0.5)))
                gridsize = (hex_nx, hex_ny)
        return _apply_bivariate_statistic(
            self._hexbin,
            x,
            y,
            axis,
            weights=weights,
            gridsize=gridsize,
            extent=extent,
            density=density,
        )

    def kde(self, ary, axis=-1, circular=False, grid_len=512, **kwargs):
        """Compute KDE on array-like inputs.

        Parameters
        ----------
        ary : array-like
        axis : int, sequence of int or None, default -1
        circular : bool, default False
        grid_len : int, default 512
        **kwargs
            Additional keyword arguments passed to the underlying KDE implementation.
            Depending on whether `circular` is True or False, supported arguments include:

            * bw : int, float, or str, optional
                The bandwidth or the method to estimate it. Options include "scott",
                "silverman", "isj", "experimental", or "dpi" and "taylor" (if circular).
                Defaults to "experimental" (or "dpi" if circular).
            * bw_fct : float, optional
                A multiplier for `bw` to tune smoothness manually. Defaults to 1.
            * adaptive : bool, optional
                If True, uses an adaptive bandwidth. Not compatible with circular KDE.
                Defaults to False.
            * extend : bool, optional
                If True, extends the observed range for linear KDE. Defaults to False.
            * extend_fct : float, optional
                Number of standard deviations to widen bounds if `extend` is True.
                Defaults to 0.5.
            * bound_correction : bool, optional
                Whether to perform boundary correction on linear bounds. Defaults to True.
            * custom_lims : list or tuple, optional
                Custom bounds for the range of `ary`. Defaults to None.
            * cumulative : bool, optional
                If True, returns the CDF instead of the PDF. Defaults to False.

        Returns
        -------
        grid, pdf, bw : array-like
            `grid` and `pdf` will have the same shape: the same as `ary` minus the dimensions
            in `axis` plus an extra dimension of length `grid_len`. Same for `bw`
            except it will not have the extra dimension.
        """
        ary, axes = process_ary_axes(ary, axis)
        kde_ufunc = make_ufunc(
            self._kde,
            n_output=3,
            n_input=1,
            n_dims=len(axes),
        )
        return kde_ufunc(
            ary,
            out_shape=((grid_len,), (grid_len,), ()),
            grid_len=grid_len,
            circular=circular,
            **kwargs,
        )

    def kde2d(self, x, y, gridsize=(128, 128), circular=False, hdi_probs=None, axis=-1):
        """Compute a 2D kernel density estimate.

        Parameters
        ----------
        x : array-like
            Samples for the first variable.
        y : array-like
            Samples for the second variable.
        gridsize : tuple of int, default (128, 128)
            Number of grid points along each axis. Use powers of 2 for FFT efficiency.
        circular : bool, default False
            Whether to use circular (wrap) boundary conditions.
        hdi_probs : array-like, optional
            If provided, also compute and return the density contour levels that
            enclose the given highest-density-interval probabilities.
        axis : int or sequence of int, default -1
            Axis or axes along which to reduce ``x`` and ``y``.

        Returns
        -------
        grid : array-like
            2D density array of shape ``(*batch, n_x, n_y)``.
        x_coords : array-like
            Grid coordinates along the x axis, shape ``(*batch, n_x)``.
        y_coords : array-like
            Grid coordinates along the y axis, shape ``(*batch, n_y)``.
        contours : array-like, optional
            Returned only when hdi_probs is not ``None``.
            Density contour levels of shape ``(*batch, len(hdi_probs))``.
        """
        x, axes = process_ary_axes(x, axis)
        y, _ = process_ary_axes(y, axis)

        n_x, n_y = gridsize

        def _kde2d_wrapper(x_flat, y_flat):
            g, xmin, xmax, ymin, ymax = self._fast_kde_2d(
                x_flat, y_flat, gridsize=gridsize, circular=circular
            )
            return g, np.linspace(xmin, xmax, n_x), np.linspace(ymin, ymax, n_y)

        kde2d_ufunc = make_ufunc(
            _kde2d_wrapper,
            n_output=3,
            n_input=2,
            n_dims=len(axes),
        )
        grid, x_coords, y_coords = kde2d_ufunc(x, y, out_shape=((n_x, n_y), (n_x,), (n_y,)))

        if hdi_probs is not None:
            hdi_probs = np.atleast_1d(np.asarray(hdi_probs, dtype=float))
            n_hdi = len(hdi_probs)

            def _contours_wrapper(g):
                return self._find_hdi_contours(g, hdi_probs)

            contours_ufunc = make_ufunc(
                _contours_wrapper,
                n_output=1,
                n_input=1,
                n_dims=2,
            )
            contours = contours_ufunc(grid, out_shape=(n_hdi,))
            return grid, x_coords, y_coords, contours

        return grid, x_coords, y_coords

    def qds(
        self,
        ary,
        nquantiles=100,
        binwidth=None,
        dotsize=1,
        stackratio=1,
        top_only=False,
        axis=-1,
        **kwargs,
    ):
        """Compute quantile dot."""
        ary, axes = process_ary_axes(ary, axis)
        qd_ufunc = make_ufunc(
            self._qds,
            n_output=3,
            n_input=1,
            n_dims=len(axes),
        )

        out_s = min(nquantiles, np.prod([ary.shape[ax] for ax in axes]))

        return qd_ufunc(
            ary,
            out_shape=((out_s,), (out_s,), ()),
            nquantiles=out_s,
            binwidth=binwidth,
            dotsize=dotsize,
            stackratio=stackratio,
            top_only=top_only,
            **kwargs,
        )

    def ecdf(self, ary, npoints=200, pit=False, axis=-1, **kwargs):
        """Compute empirical cumulative distribution function (ECDF).

        Parameters
        ----------
        ary : array-like
        npoints : int, default 200
            Maximun number of evaluation points to use.
        pit : bool
            If True compute the difference between the ecdf and the uniform ecdf,
            with the ecdf evaluated on `npoints` evenly spaced points in the [0, 1] range.
        axis : int, sequence of int or None, default -1
        **kwargs

        Returns
        -------
        x, y : array-like
            Both `x` and `y` will have the same shape: the same as `ary` minus the dimensions
            in `axis` plus an extra dimension of lenght `npoints`.
        """
        ary, axes = process_ary_axes(ary, axis)
        ecdf_ufunc = make_ufunc(
            self._ecdf,
            n_output=2,
            n_input=1,
            n_dims=len(axes),
        )
        return ecdf_ufunc(
            ary,
            out_shape=((npoints,), (npoints,)),
            npoints=npoints,
            pit=pit,
            **kwargs,
        )

    def uniformity_test(self, ary, axis=-1, method="pot_c", **kwargs):
        """Pointwise uniformity test for PIT values.

        Computes a uniformity test p-value and Shapley contributions for PIT values.

        Parameters
        ----------
        ary : array-like
            PIT values in [0, 1].
        axis : int, sequence of int or None, default -1
            Dimensions to reduce.
        method : str, optional
            Method to use for the uniformity test.
            Valid options are pot_c (default), prit_c and piet_c.
        **kwargs
            Additional keyword arguments.

        Returns
        -------
        p_value, shapley_vals, shapley_unsorted : array-like
            ``p_value`` has the batch shape (input shape minus reduced axes).
            ``shapley_vals`` has the batch shape plus the reduced dimension length.
            ``shapley_unsorted`` has the same shape as ``shapley_vals``.
        """
        ary, axes = process_ary_axes(ary, axis)
        n_points = int(np.prod([ary.shape[ax] for ax in axes]))
        if method == "pot_c":
            test_func = self._pot_c
        elif method == "prit_c":
            test_func = self._prit_c
        elif method == "piet_c":
            test_func = self._piet_c
        else:
            raise ValueError(
                f"Requested method '{method}' but it must be one of 'pot_c', 'prit_c' or 'piet_c'"
            )
        uni_test_ufunc = make_ufunc(
            test_func,
            n_output=3,
            n_input=1,
            n_dims=len(axes),
        )
        return uni_test_ufunc(
            ary,
            out_shape=((), (n_points,), (n_points,)),
            **kwargs,
        )

    def mchain_uniformity_test(self, ary, chain_axis=-2, draw_axis=-1, **kwargs):
        """Pointwise multi-chain uniformity test for fractional ranks.

        Tests whether multiple chains have the same rank distribution using a
        hypergeometric-based test combined via the Cauchy combination method.

        Parameters
        ----------
        ary : array-like
            Array of fractional ranks in [0, 1]. The two core dimensions are
            ``chain_axis`` and ``draw_axis``.
        chain_axis : int, default -2
            Axis corresponding to the chain dimension.
        draw_axis : int, default -1
            Axis corresponding to the draw dimension.
        **kwargs
            Additional keyword arguments passed to :meth:`_mtc_c`.

        Returns
        -------
        p_value : array-like
            Global p-value from the multi-chain test.
        b_shapley_vals : array-like
            Between-chain Shapley contributions for each chain per draw, shape (n_draws, n_chains).
        w_shapley_vals : array-like
            Draw-wise Shapley contributions to the global p-value, shape (n_draws,).
        """
        ary = np.asarray(ary)
        ary, _ = process_ary_axes(ary, [chain_axis, draw_axis])
        n_chains = ary.shape[-2]
        n_draws = ary.shape[-1]

        mtc_c_ufunc = make_ufunc(
            self._mtc_c,
            n_output=3,
            n_input=1,
            n_dims=2,
            ravel=False,
        )
        return mtc_c_ufunc(
            ary,
            out_shape=((), (n_draws, n_chains), (n_draws,)),
            **kwargs,
        )

    def bayesian_r2(self, mu_pred, scale, scale_kind="sd", circular=False, axis=-1):
        """Compute Bayesian R² for regression models."""
        mu_pred, axes = process_ary_axes(mu_pred, axis)
        batch_shape = mu_pred.shape[: -len(axes)]
        mu_pred = mu_pred.reshape(int(np.prod(batch_shape)), -1)
        if scale is not None:
            scale = np.broadcast_to(scale, batch_shape).ravel()
        return self._bayesian_r2(mu_pred, scale, scale_kind, circular).reshape(batch_shape)

    def residual_r2(self, y_obs, mu_pred, circular=False, axis=-1):
        """Compute residual R² for Bayesian regression models."""
        mu_pred, axes = process_ary_axes(mu_pred, axis)
        batch_shape = mu_pred.shape[: -len(axes)]
        mu_pred = mu_pred.reshape(int(np.prod(batch_shape)), -1)
        return self._residual_r2(np.ravel(y_obs), mu_pred, circular).reshape(batch_shape)

    def metrics(self, observed, predicted, kind):
        """Compute metrics for Bayesian regression models."""
        func = getattr(self, f"_{kind}", None)

        metrics_ufunc = make_ufunc(
            func,
            n_output=2,
            n_input=2,
            n_dims=1,
            ravel=False,
        )
        return metrics_ufunc(observed, predicted)

    def thin_factor(
        self, ary, target_ess=None, reduce_func="mean", chain_axis=-2, draw_axis=-1, prob=None
    ):
        """Get thinning factor over draw dimension to preserve ESS in samples or target a given ESS.

        Parameters
        ----------
        ary : array-like
        target_ess : int, optional
            By default, the ESS target will be preserving the ESS of all available samples.
            If an integer value is passed, it must be lower than the average ESS of the input
            samples.
        reduce_func : {"mean", "min"}, default "mean"
        chain_axis : int, default -2
        draw_axis : int, default -1
        prob : float
            Probability for the tail ESS.
            A float ``p`` uses the ``p`` and ``1 - p`` quantiles. Required argument.

        Returns
        -------
        int
            Thinning factor
        """
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        n_samples = ary.shape[chain_axis] * ary.shape[draw_axis]

        if prob is None:
            raise TypeError("Prob not defined.")
        bulk_ess = self.ess(ary, chain_axis=chain_axis, draw_axis=draw_axis, method="bulk")
        tail_ess = self.ess(
            ary, chain_axis=chain_axis, draw_axis=draw_axis, method="tail", prob=prob
        )
        ess = np.minimum(bulk_ess, tail_ess)

        if reduce_func == "mean":
            ess_ave = np.mean(ess)
        elif reduce_func == "min":
            ess_ave = np.min(ess)
        else:
            raise ValueError(
                f"`reduce_func` {reduce_func} not recognized. Valid values are 'mean' or 'min'"
            )

        if target_ess is None:
            target_ess = ess_ave
        if target_ess > ess_ave:
            warnings.warn(
                f"ESS not high enough to reach requested {target_ess} ESS. "
                "Returning 1 so no thinning is applied and "
                f"current ESS average at {ess_ave} is preserved."
            )
            return 1
        if reduce_func == "min":
            return int(np.floor(n_samples / target_ess))
        return int(np.ceil(n_samples / target_ess))

    def thin(self, ary, factor="auto", chain_axis=-2, draw_axis=-1, prob=None):
        """Perform thinning on array input.

        Parameters
        ----------
        ary : array-like
        factor : str or int, default "auto"
            The thinning factor. If "auto", the thinning factor is computed based on bulk and tail
            effective sample size. If an integer, the thinning factor is set to that value.
        chain_axis : int, default -2
        draw_axis : int, default -1
        prob : float, optional
            Probability for the tail ESS.
            A float ``p`` uses the ``p`` and ``1 - p`` quantiles.
            Required when `factor` is "auto".

        Returns
        -------
        array-like
            Thinned array
        """
        if factor == "auto":
            factor = self.thin_factor(ary, chain_axis=chain_axis, draw_axis=draw_axis, prob=prob)

        elif isinstance(factor, (float | int)):
            factor = int(factor)
            if factor == 1:
                return ary
            if factor < 1:
                raise ValueError("factor must be greater than 1")

        slices = [slice(None)] * ary.ndim
        slices[draw_axis] = slice(None, None, factor)

        return ary[tuple(slices)]

    def mean(self, ary, round_to=None, skipna=False, axis=None):
        """Compute mean of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to
            None, which returns raw numbers.
        skipna : bool, default False
            Whether to ignore NaN values when computing the mean.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the mean. If None, reduce over all axes.

        Returns
        -------
        mean : array-like
            Mean of the input values along the specified axis.
        """
        ary, axes = process_ary_axes(ary, axis)
        mean_ufunc = make_ufunc(
            self._mean,
            n_output=1,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return mean_ufunc(ary, round_to=round_to, skipna=skipna)

    def median(self, ary, round_to=None, skipna=False, axis=None):
        """Compute median of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to
            None, which returns raw numbers.
        skipna : bool, default False
            Whether to ignore NaN values when computing the median.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the median. If None, reduce over all axes.

        Returns
        -------
        median : array-like
            Median of the input values along the specified axis.
        """
        ary, axes = process_ary_axes(ary, axis)
        median_ufunc = make_ufunc(
            self._median,
            n_output=1,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return median_ufunc(ary, round_to=round_to, skipna=skipna)

    def mode(self, ary, round_to=None, skipna=False, axis=None):
        """Compute mode of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to
            None, which returns raw numbers.
        skipna : bool, default False
            Whether to ignore NaN values when computing the mode.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the mode. If None, reduce over all axes.

        Returns
        -------
        mode : array-like
            Mode of the input values along the specified axis.
        """
        ary, axes = process_ary_axes(ary, axis)
        mode_ufunc = make_ufunc(
            self._mode,
            n_output=1,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return mode_ufunc(ary, round_to=round_to, skipna=skipna)

    def std(self, ary, round_to=None, skipna=False, axis=None):
        """Compute standard deviation of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to
            None, which returns raw numbers.
        skipna : bool, default False
            Whether to ignore NaN values when computing the standard deviation.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the standard deviation.
            If None, reduce over all axes.

        Returns
        -------
        std : array-like
            Standard deviation of the input values along the specified axis.
        """
        ary, axes = process_ary_axes(ary, axis)
        std_ufunc = make_ufunc(
            self._std,
            n_output=1,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return std_ufunc(ary, round_to=round_to, skipna=skipna)

    def var(self, ary, round_to=None, skipna=False, axis=None):
        """Compute variance of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to
            None, which returns raw numbers.
        skipna : bool, default False
            Whether to ignore NaN values when computing the variance.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the variance. If None, reduce over all axes.

        Returns
        -------
        var : array-like
            Variance of the input values along the specified axis.
        """
        ary, axes = process_ary_axes(ary, axis)
        var_ufunc = make_ufunc(
            self._var,
            n_output=1,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return var_ufunc(ary, round_to=round_to, skipna=skipna)

    def mad(self, ary, round_to=None, skipna=False, axis=None):
        """Compute mean absolute deviation of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to
            None, which returns raw numbers.
        skipna : bool, default False
            Whether to ignore NaN values when computing the mean absolute deviation.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the mean absolute deviation.
            If None, reduce over all axes.

        Returns
        -------
        mad : array-like
            Mean absolute deviation of the input values along the specified axis.
        """
        ary, axes = process_ary_axes(ary, axis)
        mad_ufunc = make_ufunc(
            self._mad,
            n_output=1,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return mad_ufunc(ary, round_to=round_to, skipna=skipna)

    def iqr(self, ary, quantiles=(0.25, 0.75), round_to=None, skipna=False, axis=None):
        """Compute interquantile range of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        quantiles : tuple of float, default (0.25, 0.75)
            Quantiles to compute the interquartile range.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to
            None, which returns raw numbers.
        skipna : bool, default False
            Whether to ignore NaN values when computing the interquantile range.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the interquantile range.
            If None, reduce over all axes.

        Returns
        -------
        iqr : array-like
            Interquantile range of the input values along the specified axis.
        """
        ary, axes = process_ary_axes(ary, axis)
        iqr_ufunc = make_ufunc(
            self._iqr,
            n_output=1,
            n_input=1,
            n_dims=len(axes),
            ravel=False,
        )
        return iqr_ufunc(ary, quantiles=quantiles, round_to=round_to, skipna=skipna)

    def bridge_sampler(
        self,
        ary,
        log_prob_fn,
        *,
        chain_axis=-3,
        draw_axis=-2,
        method="normal",
        repetitions=1,
        batch_size=None,
        max_iters=1000,
        random_state=42,
    ):
        """Estimate the log marginal likelihood from an array of posterior draws.

        Fits a Gaussian proposal to the first half of each chain and solves the bridge
        equation of [2]_ on the second half. The Monte Carlo standard error and the
        threshold of 0.3 used to flag unreliable estimates follow [3]_.

        Parameters
        ----------
        ary : array-like
            Posterior draws with one parameter axis and one or two sample axes.
            Supply unconstrained draws. The default order is ``(chain, draw, parameter)``.
        log_prob_fn : callable
            Joint log density of the parameters and observations, including all
            normalizing constants. Accepts an array of shape ``(n_points, n_params)``
            on the input scale and returns an array of shape ``(n_points,)``. Include
            the log Jacobian if you transformed the draws.
        chain_axis : int or None, default -3
            Axis for chains. Set to ``None`` for a ``(draw, parameter)`` matrix.
        draw_axis : int, default -2
            Axis for draws within each chain.
        method : {"normal", "warp3"}, default "normal"
            Use a Gaussian proposal with the original target density or with the
            symmetrized target density of Warp-III bridge sampling [1]_.
        repetitions : int, default 1
            Number of runs with fresh proposal draws.
        batch_size : int, optional
            Maximum number of rows per density evaluation. By default, evaluate all
            draws in a single batch.
        max_iters : int, default 1000
            Maximum number of bridge iterations per run.
        random_state : int or numpy.random.Generator, default 42
            Seed or random number generator for proposal draws. Use ``None`` for no seed.

        Returns
        -------
        estimates : array-like
            Log marginal likelihood for each run, with ``NaN`` for runs that failed
            to converge.
        standard_errors : array-like
            Log-scale Monte Carlo standard error for each run, adjusted for
            autocorrelation within chains.
        iterations : array-like
            Number of bridge iterations in each run.
        n_eff : float
            Effective sample size used for the bridge weights. This is the median
            effective sample size of the parameter means on the second half of each chain.

        References
        ----------
        .. [1] Meng and Schilling. *Warp Bridge Sampling*. Journal of Computational and
           Graphical Statistics. 11(3) (2002) https://doi.org/10.1198/106186002457

        .. [2] Meng and Wong. *Simulating Ratios of Normalizing Constants via a Simple Identity:
           A Theoretical Exploration*. Statistica Sinica. 6(4) (1996)
           https://www3.stat.sinica.edu.tw/statistica/j6n4/j6n43/j6n43.htm

        .. [3] Micaletto and Vehtari. *Bridge Sampling Diagnostics*. (2026)
           arXiv preprint https://arxiv.org/abs/2508.14487
        """
        if method not in ("normal", "warp3"):
            raise ValueError("method must be 'normal' or 'warp3'.")

        for name, value in (
            ("repetitions", repetitions),
            ("max_iters", max_iters),
            ("batch_size", 1 if batch_size is None else batch_size),
        ):
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not callable(log_prob_fn):
            raise TypeError("log_prob_fn must be callable.")

        ary = np.asarray(ary, dtype=float)
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        if ary.ndim != 3:
            raise ValueError(
                "Expected samples with chain, draw and parameter axes. "
                "Set chain_axis=None for a (draw, parameter) matrix."
            )
        ary = np.moveaxis(ary, (chain_axis, draw_axis), (0, 1))
        chains, draws, p = ary.shape
        split = round(draws / 2)
        if draws - split < 4:
            raise ValueError("At least four evaluation draws per chain are required for ESS.")
        if not np.isfinite(ary).all():
            raise ValueError("Draws must be finite.")

        gaussian = fit_gaussian(ary[:, :split].reshape(-1, p))

        held_out = ary[:, split:]
        n_eff = float(np.median(self.ess(held_out, chain_axis=0, draw_axis=1, method="mean")))
        if not np.isfinite(n_eff) or n_eff <= 0:
            raise ValueError("Could not estimate posterior ESS. Check chain mixing.")

        points = held_out.reshape(-1, p)
        center = gaussian.mean if method == "warp3" else None
        posterior = log_ratios(points, gaussian.logpdf(points), log_prob_fn, batch_size, center)
        if not np.isfinite(posterior).all():
            raise ValueError("The joint density must be finite at all posterior draws.")

        rng = np.random.default_rng(random_state)
        estimates = np.empty(repetitions)
        standard_errors = np.full(repetitions, np.nan)
        iterations = np.empty(repetitions, dtype=int)

        for i in range(repetitions):
            proposal_draws = gaussian.rvs(len(points), random_state=rng)
            logq = gaussian.logpdf(proposal_draws)
            proposal = log_ratios(proposal_draws, logq, log_prob_fn, batch_size, center)
            estimates[i], iterations[i], num, den = solve_bridge(
                posterior, proposal, n_eff, max_iters
            )
            if den is None:
                continue

            # Only the posterior summands carry within-chain autocorrelation.
            den_eff = self.ess(den.reshape(chains, -1), method="mean")
            relative_variance = num.var(ddof=1) / num.size + den.var(ddof=1) / den_eff
            standard_errors[i] = np.sqrt(np.log1p(relative_variance))

        if np.isfinite(estimates).all() and not np.all(standard_errors < 0.3):
            warnings.warn(
                "Bridge sampling MCSE is unavailable or at least 0.3 in one or more runs. "
                "The estimate may be unreliable. Check posterior coverage and increase draws.",
                UserWarning,
                stacklevel=2,
            )

        return estimates, standard_errors, iterations, n_eff

    def loo(
        self,
        ary,
        chain_axis=-2,
        draw_axis=-1,
        r_eff=1.0,
        log_weights=None,
        pareto_k=None,
        log_jacobian=None,
    ):
        """Compute Pareto-smoothed importance sampling leave-one-out cross-validation (PSIS-LOO-CV).

        Parameters
        ----------
        ary : array-like
            Log-likelihood values.
        chain_axis : int, default -2
            Axis for chains.
        draw_axis : int, default -1
            Axis for draws.
        r_eff : float, default 1.0
            Relative effective sample size.
        log_weights : array-like, optional
            Pre-computed PSIS log weights.
        pareto_k : array-like, optional
            Pre-computed Pareto k-hat diagnostic values.
        log_jacobian : array-like, optional
            Log-Jacobian adjustment for variable transformations.

        Returns
        -------
        elpd_i : array-like
            Pointwise expected log predictive density.
        pareto_k : array-like
            Pareto k-hat diagnostic values.
        p_loo_i : array-like
            Pointwise effective number of parameters.
        """
        if log_weights is None:
            ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        else:
            ary, log_weights, chain_axis, draw_axis = process_chain_none_multi(
                ary, log_weights, chain_axis=chain_axis, draw_axis=draw_axis
            )
        ary, axes = process_ary_axes(ary, [chain_axis, draw_axis])

        if log_weights is not None:
            log_weights = np.asarray(log_weights)
            log_weights, _ = process_ary_axes(log_weights, [chain_axis, draw_axis])
            log_weights = log_weights.ravel()

        loo_ufunc = make_ufunc(self._loo, n_output=3, n_input=1, n_dims=len(axes))
        return loo_ufunc(
            ary, r_eff=r_eff, log_weights=log_weights, pareto_k=pareto_k, log_jacobian=log_jacobian
        )

    def loo_approximate_posterior(
        self,
        ary,
        log_p,
        log_q,
        chain_axis=-2,
        draw_axis=-1,
        log_jacobian=None,
    ):
        """Compute PSIS-LOO-CV with approximate posterior correction.

        Parameters
        ----------
        ary : array-like
            Log-likelihood values.
        log_p : array-like
            Target log-density values.
        log_q : array-like
            Proposal log-density values.
        chain_axis : int, default -2
            Axis for chains.
        draw_axis : int, default -1
            Axis for draws.
        log_jacobian : float, optional
            Log-Jacobian adjustment for variable transformations.

        Returns
        -------
        elpd_i : array-like
            Pointwise expected log predictive density.
        pareto_k : array-like
            Pareto k-hat diagnostic values.
        p_loo_i : array-like
            Pointwise effective number of parameters.
        """
        ary, log_p, log_q, chain_axis, draw_axis = process_chain_none_multi(
            ary, log_p, log_q, chain_axis=chain_axis, draw_axis=draw_axis
        )

        ary, axes = process_ary_axes(ary, [chain_axis, draw_axis])
        log_p, _ = process_ary_axes(log_p, [chain_axis, draw_axis])
        log_q, _ = process_ary_axes(log_q, [chain_axis, draw_axis])

        loo_approx_ufunc = make_ufunc(
            self._loo_approximate_posterior, n_output=3, n_input=3, n_dims=len(axes)
        )
        return loo_approx_ufunc(ary, log_p, log_q, log_jacobian=log_jacobian)

    def loo_mixture(
        self,
        ary,
        obs_axes,
        chain_axis=-2,
        draw_axis=-1,
        log_jacobian=None,
    ):
        """Compute mixture importance sampling LOO (Mix-IS-LOO).

        Parameters
        ----------
        ary : array-like
            Full log-likelihood array.
        obs_axes : tuple of int
            Axes corresponding to observation dimensions.
        chain_axis : int, default -2
            Axis for chains.
        draw_axis : int, default -1
            Axis for draws.
        log_jacobian : array-like, optional
            Log-Jacobian adjustment for variable transformations.

        Returns
        -------
        elpd_i : array-like
            Pointwise expected log predictive density.
        p_loo_i : array-like
            Pointwise effective number of parameters.
        mix_log_weights : array-like
            Mixture log weights.
        """
        ary, chain_axis, draw_axis = process_chain_none(ary, chain_axis, draw_axis)
        ndim = ary.ndim
        chain_axis = chain_axis % ndim
        draw_axis = draw_axis % ndim
        obs_axes = tuple(ax % ndim for ax in obs_axes)
        sample_axes = (chain_axis, draw_axis)

        return self._mixture(
            ary, obs_axes=obs_axes, sample_axes=sample_axes, log_jacobian=log_jacobian
        )

    def loo_score(
        self,
        ary,
        y_obs,
        log_weights,
        kind="crps",
        chain_axis=-2,
        draw_axis=-1,
    ):
        """Compute CRPS or SCRPS with PSIS-LOO-CV weights.

        Parameters
        ----------
        ary : array-like
            Posterior predictive samples.
        y_obs : array-like
            Observed values.
        log_weights : array-like
            Pre-computed PSIS log weights.
        kind : str, default "crps"
            Score type, either "crps" or "scrps".
        chain_axis : int, default -2
            Axis for chains.
        draw_axis : int, default -1
            Axis for draws.

        Returns
        -------
        scores : array-like
            Score values (negative orientation for maximization).
        """
        ary, log_weights, chain_axis, draw_axis = process_chain_none_multi(
            ary, log_weights, chain_axis=chain_axis, draw_axis=draw_axis
        )
        ary, axes = process_ary_axes(ary, [chain_axis, draw_axis])
        log_weights, _ = process_ary_axes(log_weights, [chain_axis, draw_axis])

        loo_score_ufunc = make_ufunc(self._loo_score, n_output=1, n_input=3, n_dims=len(axes))
        return loo_score_ufunc(ary, y_obs, log_weights, kind)

    def loo_pit(
        self,
        ary,
        y_obs,
        log_weights,
        chain_axis=-2,
        draw_axis=-1,
        random_state=None,
        pareto_pit=False,
    ):
        """Compute LOO-PIT values with PSIS-LOO-CV weights.

        Parameters
        ----------
        ary : array-like
            Posterior predictive samples.
        y_obs : array-like
            Observed values.
        log_weights : array-like
            Pre-computed PSIS log weights.
        chain_axis : int, default -2
            Axis for chains.
        draw_axis : int, default -1
            Axis for draws.
        random_state : int or Generator, optional
            Random seed or Generator for tie-breaking. If None, uses seed 214.
        pareto_pit : bool, optional
            If True, use Pareto-smoothed PIT values. Default is False.

        Returns
        -------
        pit_values : array-like
            LOO-PIT values in [0, 1].
        """
        ary, log_weights, chain_axis, draw_axis = process_chain_none_multi(
            ary, log_weights, chain_axis=chain_axis, draw_axis=draw_axis
        )
        ary, axes = process_ary_axes(ary, [chain_axis, draw_axis])
        log_weights, _ = process_ary_axes(log_weights, [chain_axis, draw_axis])

        if random_state is None:
            rng = np.random.default_rng(214)
        else:
            rng = np.random.default_rng(random_state)

        n_sample_dims = len(axes)
        sample_size = int(np.prod(ary.shape[-n_sample_dims:]))
        ary = ary.reshape(*ary.shape[:-n_sample_dims], sample_size)
        log_weights = log_weights.reshape(*log_weights.shape[:-n_sample_dims], sample_size)

        return self._loo_pit(ary, y_obs, log_weights, rng=rng, pareto_pit=pareto_pit)

    def loo_resample(
        self,
        ary,
        log_weights,
        chain_axis=-2,
        draw_axis=-1,
        random_state=None,
    ):
        """Resample posterior or posterior predictive draws using PSIS-LOO weights.

        Parameters
        ----------
        ary : array-like
            Posterior or posterior predictive samples. Broadcast against `log_weights`
            after moving sample axes to the end. The same draw indices are used
            along non-sample axes over which `log_weights` is broadcast.
        log_weights : array-like
            Pre-computed PSIS log weights.
        chain_axis : int or None, default -2
            Axis for chains. If None, `ary` and `log_weights` have no chain axis.
        draw_axis : int, default -1
            Axis for draws.
        random_state : int or Generator, optional
            Random seed or Generator for resampling. If None, uses seed 31247.

        Returns
        -------
        resampled : ndarray
            Resampled draws with shape ``(*obs_shape, n_samples)``, where
            ``n_samples`` is the total number of input samples across sample axes.
        """
        ary = np.asarray(ary)
        log_weights = np.asarray(log_weights, dtype=float)
        ary, log_weights, chain_axis, draw_axis = process_chain_none_multi(
            ary, log_weights, chain_axis=chain_axis, draw_axis=draw_axis
        )
        ary, axes = process_ary_axes(ary, [chain_axis, draw_axis])
        log_weights, _ = process_ary_axes(log_weights, [chain_axis, draw_axis])

        if random_state is None:
            rng = np.random.default_rng(31247)
        else:
            rng = np.random.default_rng(random_state)

        n_sample_dims = len(axes)
        sample_size = int(np.prod(ary.shape[-n_sample_dims:]))
        ary = ary.reshape(*ary.shape[:-n_sample_dims], sample_size)
        log_weights = log_weights.reshape(*log_weights.shape[:-n_sample_dims], sample_size)

        return self._loo_resample(ary, log_weights, rng=rng)

    def loo_expectation(
        self,
        ary,
        log_weights,
        kind="mean",
        chain_axis=-2,
        draw_axis=-1,
    ):
        """Compute weighted expectation with PSIS-LOO-CV weights.

        Parameters
        ----------
        ary : array-like
            Posterior predictive samples.
        log_weights : array-like
            Pre-computed PSIS log weights.
        kind : str, default "mean"
            Type of expectation: "mean", "median", "var", "sd",
            "circular_mean", "circular_var", "circular_sd".
        chain_axis : int, default -2
            Axis for chains.
        draw_axis : int, default -1
            Axis for draws.

        Returns
        -------
        expectation : array-like
            Weighted expectation values.
        """
        ary, log_weights, chain_axis, draw_axis = process_chain_none_multi(
            ary, log_weights, chain_axis=chain_axis, draw_axis=draw_axis
        )
        ary, axes = process_ary_axes(ary, [chain_axis, draw_axis])
        log_weights, _ = process_ary_axes(log_weights, [chain_axis, draw_axis])

        loo_expectation_ufunc = make_ufunc(
            self._loo_expectation, n_output=1, n_input=2, n_dims=len(axes)
        )
        return loo_expectation_ufunc(ary, log_weights, kind)

    def loo_quantile(
        self,
        ary,
        log_weights,
        prob,
        chain_axis=-2,
        draw_axis=-1,
    ):
        """Compute weighted quantile with PSIS-LOO-CV weights.

        Parameters
        ----------
        ary : array-like
            Posterior predictive samples.
        log_weights : array-like
            Pre-computed PSIS log weights.
        prob : float
            Quantile probability in [0, 1].
        chain_axis : int, default -2
            Axis for chains.
        draw_axis : int, default -1
            Axis for draws.

        Returns
        -------
        quantile : array-like
            Weighted quantile values.
        """
        ary, log_weights, chain_axis, draw_axis = process_chain_none_multi(
            ary, log_weights, chain_axis=chain_axis, draw_axis=draw_axis
        )
        ary, axes = process_ary_axes(ary, [chain_axis, draw_axis])
        log_weights, _ = process_ary_axes(log_weights, [chain_axis, draw_axis])

        loo_quantile_ufunc = make_ufunc(self._loo_quantile, n_output=1, n_input=2, n_dims=len(axes))
        return loo_quantile_ufunc(ary, log_weights, prob)

    def loo_influence(
        self,
        ary,
        log_weights,
        kind="mean",
        standardize=True,
        probs=None,
        chain_axis=-2,
        draw_axis=-1,
    ):
        """Compute influential observations based on leave-one-out (LOO) expectations.

        Parameters
        ----------
        ary : array-like
            Posterior or posterior predictive samples. It is broadcast against
            `log_weights`, so, for example, posterior samples with shape
            ``(chain, draw)`` can be combined with log weights with shape
            ``(n_obs, chain, draw)``.
        log_weights : array-like
            Pre-computed PSIS log weights.
        kind : str, default "mean"
            Summary to compare. One of "mean", "median", "sd", "var", "quantile" or
            "octiles". "octiles" averages the change over the seven octiles from 0.125
            to 0.875.
        standardize : bool, default True
            Whether to divide the change by the standard deviation (``kind="mean"``),
            the MAD (``kind="median"``) or the summary itself (``kind="sd"`` and
            ``kind="var"``). Ignored for "quantile" and "octiles".
        probs : float or list of float, optional
            Quantile probabilities to use when `kind` is "quantile". The change is
            averaged over them. Ignored for the other kinds.
        chain_axis : int, default -2
            Axis for chains.
        draw_axis : int, default -1
            Axis for draws.

        Returns
        -------
        influence : array-like
            Influence of each observation.
        """
        valid_kinds = ("mean", "median", "sd", "var", "quantile", "octiles")
        if kind not in valid_kinds:
            raise ValueError(f"kind must be one of {valid_kinds}, got {kind}")
        if kind == "octiles":
            probs = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
        elif kind == "quantile" and probs is None:
            raise ValueError("probs must be provided when kind is 'quantile'")

        ary, log_weights = np.broadcast_arrays(ary, log_weights)
        ary, log_weights, chain_axis, draw_axis = process_chain_none_multi(
            ary, log_weights, chain_axis=chain_axis, draw_axis=draw_axis
        )
        sample_axes = [chain_axis, draw_axis]

        if kind in ("quantile", "octiles"):
            probs = np.atleast_1d(probs)
            loo_values = np.stack(
                [
                    self.loo_quantile(
                        ary, log_weights, prob, chain_axis=chain_axis, draw_axis=draw_axis
                    )
                    for prob in probs
                ],
                axis=-1,
            )
            full_values = self.quantile(ary, probs, axis=sample_axes)
            return np.abs(loo_values - full_values).mean(axis=-1)

        summaries = {"mean": self.mean, "median": self.median, "sd": self.std, "var": self.var}
        scales = {"mean": self.std, "median": self.mad, "sd": self.std, "var": self.var}
        loo_values = self.loo_expectation(
            ary, log_weights, kind=kind, chain_axis=chain_axis, draw_axis=draw_axis
        )
        influence = np.abs(loo_values - summaries[kind](ary, axis=sample_axes))
        if standardize:
            influence = influence / scales[kind](ary, axis=sample_axes)
        return influence

    def loo_summary(self, elpd_i, p_loo_i):
        """Aggregate pointwise LOO values.

        Parameters
        ----------
        elpd_i : array-like
            Pointwise expected log predictive density.
        p_loo_i : array-like
            Pointwise effective number of parameters.

        Returns
        -------
        elpd : float
            Total expected log predictive density.
        elpd_se : float
            Standard error of elpd.
        p_loo : float
            Total effective number of parameters.
        lppd : float
            Log pointwise predictive density.
        """
        return self._summary(elpd_i, p_loo_i)

    def loo_r2(self, y_obs, ypred_loo, n_simulations=4000, circular=False, random_state=42):
        """Compute LOO-adjusted R-squared using Dirichlet-weighted bootstrap.

        Parameters
        ----------
        y_obs : array-like
            Observed values.
        ypred_loo : array-like
            LOO predictions (same shape as y_obs).
        n_simulations : int, default 4000
            Number of Dirichlet-weighted bootstrap samples.
        circular : bool, default False
            Whether the variable is circular (angles in radians).
        random_state : int, default 42
            Random seed for reproducibility.

        Returns
        -------
        loo_r_squared : array-like
            R-squared samples with shape (n_simulations,).
        """
        y_obs = np.asarray(y_obs).ravel()
        ypred_loo = np.asarray(ypred_loo).ravel()

        return self._loo_r2(
            y_obs,
            ypred_loo,
            n_simulations=n_simulations,
            circular=circular,
            random_state=random_state,
        )

    def log_lik_nonfactorized(self, y, mean, cov=None, prec=None, chol=None, lower=True, df=None):
        """Compute pointwise conditional log-likelihoods of a multivariate normal or Student-t.

        Parameters
        ----------
        y : array-like
            Observed values, with the observations along the last axis.
        mean : array-like
            Mean of the distribution. Must broadcast against y.
        cov : array-like, optional
            Covariance matrix of the multivariate normal or scale matrix of the
            multivariate Student-t, along the last two axes.
        prec : array-like, optional
            Precision matrix, the inverse of cov, along the last two axes.
        chol : array-like, optional
            Cholesky factor of cov, along the last two axes.
        lower : bool, default True
            Whether chol is the lower triangular factor. If False, it is the upper one.
        df : array-like, optional
            Degrees of freedom of the multivariate Student-t. If None, the distribution
            is multivariate normal.

        Returns
        -------
        log_lik : array-like
            Log-likelihood of each observation given all the others.
        """
        if sum(matrix is not None for matrix in (cov, prec, chol)) != 1:
            raise ValueError("Exactly one of `cov`, `prec` and `chol` must be provided.")
        if cov is not None:
            prec = np.linalg.inv(cov)
        elif chol is not None:
            chol_inv = solve_triangular(chol, np.eye(np.shape(chol)[-1]), lower=lower)
            prec = chol_inv.mT @ chol_inv if lower else chol_inv @ chol_inv.mT

        return self._log_lik_nonfactorized(np.asarray(y) - mean, np.asarray(prec), df)

    def srs_estimator(self, y_sample, n_data_points):
        """Compute simple random sampling estimate for subsampled LOO.

        Parameters
        ----------
        y_sample : array-like
            Values of the statistic for the subsample, shape (m,).
        n_data_points : int
            Total number of data points (N).

        Returns
        -------
        y_hat : float
            The estimated statistic using simple random sampling.
        var_y_hat : float
            The variance of the estimator (sampling uncertainty).
        hat_var_y : float
            The estimated variance of the statistic.
        """
        y_sample = np.asarray(y_sample).ravel()
        return self._srs_estimator(y_sample, n_data_points)

    def diff_srs_estimator(
        self,
        elpd_loo_i,
        lpd_approx_sample,
        lpd_approx_all,
        n_data_points,
    ):
        """Difference estimator for subsampled LOO.

        Parameters
        ----------
        elpd_loo_i : array-like
            Pointwise ELPD values for the subsample, shape (m,).
        lpd_approx_sample : array-like
            LPD approximation values for the subsample, shape (m,).
        lpd_approx_all : array-like
            LPD approximation values for the full dataset, shape (N,).
        n_data_points : int
            Total number of data points (N).

        Returns
        -------
        elpd_loo_hat : float
            The estimated ELPD using the difference estimator.
        subsampling_se : float
            The standard error due to subsampling uncertainty.
        total_se : float
            The total standard error (approximation + sampling uncertainty).
        """
        elpd_loo_i = np.asarray(elpd_loo_i).ravel()
        lpd_approx_sample = np.asarray(lpd_approx_sample).ravel()
        lpd_approx_all = np.asarray(lpd_approx_all).ravel()

        return self._diff_srs_estimator(
            elpd_loo_i, lpd_approx_sample, lpd_approx_all, n_data_points
        )


array_stats = BaseArray()
