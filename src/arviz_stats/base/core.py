# pylint: disable=no-self-use
"""Core stats functions.

Functions that are needed by multiple "organization classes"
should go here. e.g. fft is used for kde bandwidth estimation and for ess.
"""

import warnings

import numpy as np
from scipy.fftpack import next_fast_len
from scipy.stats import circmean

from arviz_stats.base.stats_utils import round_num


def _geyer_initial_sequence(pairs):
    """Sum the initial positive, monotone sequence of autocorrelation pairs."""
    total = 0.0
    previous = np.inf
    for pair in pairs:
        if not pair >= 0:
            break
        previous = min(previous, pair)
        total += previous
    return total


def _geyer_ess(acov, chain_mean_term):
    """Estimate ESS autocorrelation time and return the retained correlations."""
    n_draw = acov.shape[1]
    mean_var = np.mean(acov[:, 0]) * n_draw / (n_draw - 1.0)
    var_plus = mean_var * (n_draw - 1.0) / n_draw + chain_mean_term

    rho = np.zeros(n_draw)
    rho_even = 1.0
    rho[0] = rho_even
    rho_odd = 1.0 - (mean_var - np.mean(acov[:, 1])) / var_plus
    rho[1] = rho_odd

    t = 1
    while t < (n_draw - 3) and (rho_even + rho_odd) > 0.0:
        rho_even = 1.0 - (mean_var - np.mean(acov[:, t + 1])) / var_plus
        rho_odd = 1.0 - (mean_var - np.mean(acov[:, t + 2])) / var_plus
        if (rho_even + rho_odd) >= 0:
            rho[t + 1] = rho_even
            rho[t + 2] = rho_odd
        t += 2

    max_t = t - 2
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    pair_end = max(max_t + 1, 0)
    pairs = rho[:pair_end:2] + rho[1:pair_end:2]
    pair_sum = _geyer_initial_sequence(pairs)
    tau = -1.0 + 2.0 * pair_sum + np.sum(rho[max_t + 1 : max_t + 2])
    return tau, rho


class _CoreBase:
    _geyer_ess = staticmethod(_geyer_ess)

    @staticmethod
    def _geyer_initial_sequences(pairs):
        return np.array([_geyer_initial_sequence(row) for row in pairs])

    def fft(self, x):
        return np.fft.fft(x)

    def rfft(self, ary, n, axis=-1):
        return np.fft.rfft(ary, n=n, axis=axis)

    def irfft(self, ary, n, axis=-1):
        return np.fft.irfft(ary, n=n, axis=axis)

    def autocov(self, ary, axis=-1):
        """Compute autocovariance estimates for every lag for the input array.

        Parameters
        ----------
        ary : array-like
        axis : int, default -1
        """
        if not isinstance(axis, int):
            raise ValueError("Only integer values are allowed for `axis` in autocov.")
        axis = axis if axis >= 0 else len(ary.shape) + axis
        n = ary.shape[axis]
        m = next_fast_len(2 * n)

        ary = ary - ary.mean(axis, keepdims=True)

        # added to silence tuple warning for a submodule
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            ifft_ary = self.rfft(ary, n=m, axis=axis)
            ifft_ary *= np.conjugate(ifft_ary)

            shape = tuple(
                slice(None) if dim_len != axis else slice(0, n)
                for dim_len, _ in enumerate(ary.shape)
            )
            cov = self.irfft(ifft_ary, n=m, axis=axis)[shape]
            cov /= n

        return cov

    def autocorr(self, ary, axis=-1):
        """Compute autocorrelation using FFT for every lag for the input array.

        See https://en.wikipedia.org/wiki/autocorrelation#Efficient_computation

        Parameters
        ----------
        ary : array-like
        axis : int, default -1
        """
        if not isinstance(axis, int):
            raise ValueError("Only integer values are allowed for `axis` in autocorr.")
        corr = self.autocov(ary, axis=axis)
        axis = axis if axis >= 0 else len(corr.shape) + axis
        norm = tuple(
            slice(None, None) if dim != axis else slice(None, 1) for dim, _ in enumerate(corr.shape)
        )
        with np.errstate(invalid="ignore"):
            corr /= corr[norm]
        return corr

    def circular_mean(self, ary):
        """Compute mean of circular variable measured in radians.

        The result is between -pi and pi.
        """
        return circmean(ary, high=np.pi, low=-np.pi)

    def _circular_standardize(self, ary):
        """Standardize circular data to the interval [-pi, pi]."""
        return np.mod(ary + np.pi, 2 * np.pi) - np.pi

    def quantile(self, ary, quantile, axis=-1, method="linear", skipna=False, weights=None):
        """Compute the quantile of an array of samples.

        Implementation wise, the version in `arviz_stats.base.array_stats`
        calls either :func:`numpy.quantile` or :func:`numpy.nanquantile`
        and ensures the added dimension is the last one for compatibility
        with :func:`xarray.apply_ufunc` when using it as part of the ``DataArray`` interface.

        Parameters
        ----------
        ary : array-like
        quantile : float or array-like
        axis : int or sequence of int or None, default -1
        method : str, default "linear"
        skipna : bool, default False
        weights : array-like, optional
            Array with the same shape as `a` with the weights associated to the values of `a`.

        Notes
        -----
        Should default to NumPy's "linear" method, which corresponds to
        type 7 from H&F [1]_.

        References
        ----------
        .. [1] R. J. Hyndman and Y. Fan,
           "Sample quantiles in statistical packages,"
           The American Statistician, 50(4), pp. 361-365, 1996
        """
        ary = np.asarray(ary)
        if ary.dtype.kind == "b":
            ary = ary.astype(float)
        if skipna:
            result = np.nanquantile(ary, quantile, axis=axis, method=method, weights=weights)
        else:
            result = np.quantile(ary, quantile, axis=axis, method=method, weights=weights)
        if np.ndim(quantile) == 0:
            return result
        return np.moveaxis(result, 0, -1)

    def eti(self, ary, prob, axis=-1, method="linear", skipna=False, weights=None):
        """Compute the equal tail interval (ETI) of an array of samples.

        Parameters
        ----------
        ary : array-like
        prob : float
            Probability to be contained within the returned interval.
        axis : int or sequence of int or None, default -1
        method : str, optional
        skipna : bool, default False
        weights : array-like, optional
        """
        edge_prob = (1 - prob) / 2
        return self.quantile(
            ary,
            [edge_prob, 1 - edge_prob],
            axis=axis,
            method=method,
            skipna=skipna,
            weights=weights,
        )

    def _float_rankdata(self, ary):
        """Compute unique ranks, breaking ties according to the sorting order."""
        ranks = np.empty(len(ary), dtype=int)
        ranks[np.argsort(ary, axis=None, kind="stable")] = np.arange(1, ary.size + 1)
        return ranks

    def _compute_ranks(self, ary, relative=False):
        """Compute unique ranks by breaking ties randomly.

        The randomization preserves the ordering of distinct values while
        assigning unique ranks to tied observations.
        """
        ary_shape = ary.shape
        ary = ary.flatten()
        permutation = np.random.default_rng(214).permutation(ary.size)
        out = np.empty(ary.size, dtype=int)
        out[permutation] = self._float_rankdata(ary[permutation])
        out = out.reshape(ary_shape)
        if relative:
            return out / out.size
        return out

    def _get_bininfo(self, values, bins="arviz", d=1):
        """Compute ``(min, max, width)`` for the default or given bin rule.

        Parameters
        ----------
        values : array-like
        bins : str, int or array-like, default "arviz"
        d : int, default 1
            Dimension of the density being binned. The Freedman-Diaconis width
            scales as ``n**(-1/(d + 2))``.
        """
        values = np.asarray(values)
        finite = np.isfinite(values)
        if not finite.all():
            values = values[finite]
        dtype = values.dtype.kind

        if isinstance(bins, str) and bins != "arviz":
            bins = np.histogram_bin_edges(values, bins=bins)

        if isinstance(bins, np.ndarray):
            return bins[0], bins[-1], bins[1] - bins[0]

        if not values.size:
            return np.nan, np.nan, np.nan

        if dtype in "iub":
            x_min = values.min().astype(int)
            x_max = values.max().astype(int)
        else:
            x_min = values.min().astype(float)
            x_max = values.max().astype(float)

        if isinstance(bins, int):
            width = (x_max - x_min) / bins
            if dtype in "iub":
                width = max(1, width)
            return x_min, x_max, width

        # Sturges width estimator
        width_sturges = (x_max - x_min) / (np.log2(values.size) + 1)

        # The Freedman-Diaconis width estimator.
        iqr = np.subtract(*self.quantile(values, [0.75, 0.25]))  # pylint: disable=assignment-from-no-return
        width_fd = 2 * iqr * values.size ** (-1 / (d + 2))

        # Correct Freedman-Diaconis. Heuristic to limit the maximal number of bins
        width_sqrt = (x_max - x_min) / np.sqrt(values.size)
        corr_fd = max(width_fd, width_sqrt / 2)

        width = min(width_sturges, corr_fd)
        if dtype in "iub":
            width = np.round(max(1, width)).astype(int)
            if x_max > x_min:
                x_max = x_min + ((x_max - x_min) // width + 1) * width

        return x_min, x_max, width

    def _get_bins(self, values, bins="arviz"):
        """
        Automatically compute the number of bins for histograms.

        Parameters
        ----------
        values : array_like
        bins : int, str or array_like, default "arviz"
            If `bins` "arviz", use ArviZ default rule (explained in detail in notes),
            if it is a different string it is passed to :func:`numpy.histogram_bin_edges`.
            If `bins` is an integer it is interpreted as the number of bins, however,
            if `values` holds discrete data, there is an extra check to prevent
            the width of the bins to be smaller than ``1``.
            If it is an array it is returned as it.

        Returns
        -------
        array with the bins

        Notes
        -----
        Computes the width of the bins by taking the minimum of the Sturges and
        the Freedman-Diaconis estimators.
        According to numpy `np.histogram` this provides good all around performance.

        The Sturges is a very simplistic estimator based on the assumption of normality of the data.
        This estimator has poor performance for non-normal data, which becomes especially obvious
        for large data sets. The estimate depends only on size of the data.

        The Freedman-Diaconis rule uses interquartile range (IQR) to estimate the binwidth.
        It is considered a robust version of the Scott rule as the IQR is less affected by outliers
        than the standard deviation. However, the IQR depends on fewer points than the standard
        deviation, so it is less accurate, especially for long tailed distributions.

        For two-dimensional input the same rule is applied to each marginal with the
        ``d=2`` exponent ``n**(-1/4)`` (the MISE-optimal rate for 2D histograms,
        Scott), instead of the 1D ``n**(-1/3)``.
        """
        dtype = values.dtype.kind

        x_min, x_max, width = self._get_bininfo(values, bins)

        if dtype in "iub":
            bins = np.arange(x_min, values.max() + width + 1, width)
        else:
            if np.isclose(x_min, x_max):
                width = 1e-3
            bins = np.arange(x_min, x_max + width, width)

        return bins

    # pylint: disable=redefined-builtin
    def _histogram(self, ary, bins=None, range=None, weights=None, density=True):
        if bins is None:
            bins = self._get_bins(ary)
        if ary.dtype == bool:  # np.histogram warns on boolean input
            ary = ary.astype(np.uint8)
        if isinstance(bins, int) and range is None:
            # Infer the range from observed draws, as in _get_bininfo.
            finite = np.isfinite(ary)
            if not finite.all() and finite.any():
                ary = ary[finite]
                if weights is not None:
                    weights = weights[finite]
        counts, edges = np.histogram(ary, bins=bins, range=range, weights=weights)
        if not density:
            return counts, edges
        # zero width bins pad batched integer histograms and get density 0
        widths = np.diff(edges)
        hist = np.divide(
            counts, widths * counts.sum(), out=np.zeros(widths.shape), where=widths > 0
        )
        return hist, edges

    def _histogram2d(self, x, y, bins=10, range=None, weights=None, density=True):
        return np.histogram2d(
            x,
            y,
            bins=bins,
            range=range,
            weights=weights,
            density=density,
        )

    @staticmethod
    def _nonsingular_extent(lower, upper):
        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("Extent values must be finite.")
        if lower > upper:
            raise ValueError("Extent upper bounds must be greater than lower bounds.")
        if lower == upper:
            delta = 0.1 * abs(lower) if lower else 0.1
            return lower - delta, upper + delta
        return lower, upper

    def _hexbin(self, x, y, gridsize=100, extent=None, weights=None, density=True):
        if np.isscalar(gridsize):
            if not isinstance(gridsize, (int, np.integer)):
                raise ValueError("`gridsize` values must be integers.")
            nx = int(gridsize)
            ny = int(nx / 1.732)
        else:
            try:
                nx, ny = gridsize
            except (TypeError, ValueError) as err:
                raise ValueError("`gridsize` must be an integer or a pair of integers.") from err

        if not isinstance(nx, (int, np.integer)) or not isinstance(ny, (int, np.integer)):
            raise ValueError("`gridsize` values must be integers.")
        nx, ny = int(nx), int(ny)
        if nx <= 0 or ny <= 0:
            raise ValueError("`gridsize` values must be positive.")

        if extent is None:
            xmin, xmax = self._nonsingular_extent(np.min(x), np.max(x))
            ymin, ymax = self._nonsingular_extent(np.min(y), np.max(y))
        else:
            if np.size(extent) != 4:
                raise ValueError("`extent` must contain (xmin, xmax, ymin, ymax).")
            xmin, xmax, ymin, ymax = np.asarray(extent, dtype=float)
            xmin, xmax = self._nonsingular_extent(xmin, xmax)
            ymin, ymax = self._nonsingular_extent(ymin, ymax)

        nx1, ny1 = nx + 1, ny + 1
        nx2, ny2 = nx, ny

        padding = 1e-9 * (xmax - xmin)
        xmin -= padding
        xmax += padding
        sx = (xmax - xmin) / nx
        sy = (ymax - ymin) / ny

        ix = (x - xmin) / sx
        iy = (y - ymin) / sy
        ix1 = np.round(ix).astype(int)
        iy1 = np.round(iy).astype(int)
        ix2 = np.floor(ix).astype(int)
        iy2 = np.floor(iy).astype(int)

        i1 = np.where(
            (0 <= ix1) & (ix1 < nx1) & (0 <= iy1) & (iy1 < ny1),
            ix1 * ny1 + iy1 + 1,
            0,
        )
        i2 = np.where(
            (0 <= ix2) & (ix2 < nx2) & (0 <= iy2) & (iy2 < ny2),
            ix2 * ny2 + iy2 + 1,
            0,
        )
        d1 = (ix - ix1) ** 2 + 3 * (iy - iy1) ** 2
        d2 = (ix - ix2 - 0.5) ** 2 + 3 * (iy - iy2 - 0.5) ** 2
        use_first_grid = d1 < d2

        counts1 = np.bincount(
            i1[use_first_grid],
            weights=None if weights is None else weights[use_first_grid],
            minlength=1 + nx1 * ny1,
        )[1:]
        counts2 = np.bincount(
            i2[~use_first_grid],
            weights=None if weights is None else weights[~use_first_grid],
            minlength=1 + nx2 * ny2,
        )[1:]
        values = np.concatenate((counts1, counts2)).astype(float)

        offsets = np.zeros((nx1 * ny1 + nx2 * ny2, 2), dtype=float)
        offsets[: nx1 * ny1, 0] = np.repeat(np.arange(nx1), ny1)
        offsets[: nx1 * ny1, 1] = np.tile(np.arange(ny1), nx1)
        offsets[nx1 * ny1 :, 0] = np.repeat(np.arange(nx2) + 0.5, ny2)
        offsets[nx1 * ny1 :, 1] = np.tile(np.arange(ny2), nx2) + 0.5
        offsets[:, 0] = offsets[:, 0] * sx + xmin
        offsets[:, 1] = offsets[:, 1] * sy + ymin

        if density:
            hexagon_area = sx * sy / 2
            in_extent_count = values.sum()
            if in_extent_count == 0:
                raise ValueError("No samples fall inside the requested extent.")
            values /= in_extent_count * hexagon_area

        return values, offsets

    def _hdi_linear_nearest_common(self, ary, prob):
        n = len(ary)

        ary = np.sort(ary)
        interval_idx_inc = min(int(np.floor(prob * n)), n - 1)
        n_intervals = n - interval_idx_inc
        interval_width = np.subtract(ary[interval_idx_inc:], ary[:n_intervals], dtype=np.float64)

        if len(interval_width) == 0:
            raise ValueError("Too few elements for interval calculation. ")

        min_idx = np.argmin(interval_width)
        hdi_interval = ary[[min_idx, min_idx + interval_idx_inc]]

        return hdi_interval

    def _hdi_nearest(self, ary, prob, circular, skipna):
        """Compute HDI over the flattened array as closest samples that contain the given prob."""
        ary = ary.flatten()
        nans = np.isnan(ary)
        if nans.any():
            if not skipna or nans.all():
                return np.full(2, np.nan)
            ary = ary[~nans]

        if circular:
            mean = self.circular_mean(ary)
            ary = self._circular_standardize(ary - mean)

        hdi_interval = self._hdi_linear_nearest_common(ary, prob)

        if circular:
            hdi_interval = self._circular_standardize(hdi_interval + mean)

        return hdi_interval

    def _hdi_multimodal_continuous(
        self, ary, prob, skipna, max_modes, circular, from_sample=False, **kwargs
    ):
        """Compute HDI if the distribution is multimodal."""
        ary = ary.flatten()
        if skipna:
            ary = ary[~np.isnan(ary)]

        bins, density, _ = self.kde(ary, circular=circular, **kwargs)
        if from_sample:
            ary_density = np.interp(ary, bins, density)
            hdi_intervals, interval_probs = self._hdi_from_point_densities(
                ary, ary_density, prob, circular
            )
        else:
            dx = (bins[-1] - bins[0]) / (len(bins) - 1)
            bin_probs = density * dx

            hdi_intervals, interval_probs = self._hdi_from_bin_probabilities(
                bins, bin_probs, prob, circular, dx
            )
            # bins are the cell centers, the intervals go up to the cell edges
            hdi_intervals = hdi_intervals + np.array([-dx / 2, dx / 2])
            if circular:
                hdi_intervals = self._circular_standardize(hdi_intervals)

        return self._pad_hdi_to_maxmodes(hdi_intervals, interval_probs, max_modes)

    def _hdi_multimodal_discrete(self, ary, prob, max_modes, bins=None):
        """Compute HDI if the distribution is multimodal."""
        ary = ary.flatten()

        if bins is None:
            bins, counts = np.unique(ary, return_counts=True)
            bin_probs = counts / len(ary)
            dx = 1
            half_width = 0
        else:
            counts, edges = self._histogram(ary, bins=bins, density=False)
            widths = np.diff(edges)
            dx = widths[0]
            if dx <= 0 or not np.allclose(widths, dx, atol=0):
                raise ValueError("Discrete multimodal HDI requires equal-width bins.")
            bins = 0.5 * (edges[1:] + edges[:-1])
            bin_probs = counts / counts.sum()
            half_width = dx / 2

        hdi_intervals, interval_probs = self._hdi_from_bin_probabilities(
            bins, bin_probs, prob, False, dx
        )
        hdi_intervals = hdi_intervals + np.array([-half_width, half_width])

        return self._pad_hdi_to_maxmodes(hdi_intervals, interval_probs, max_modes)

    def _hdi_from_point_densities(self, points, densities, prob, circular):
        if circular:
            points = self._circular_standardize(points)

        sorted_idx = np.argsort(points)
        points = points[sorted_idx]
        densities = densities[sorted_idx]

        # find idx of points in the interval
        interval_size = int(np.ceil(prob * len(points)))
        sorted_idx = np.argsort(densities)[::-1]
        idx_in_interval = sorted_idx[:interval_size]
        idx_in_interval.sort()

        # find idx of interval bounds
        probs_in_interval = np.full(idx_in_interval.shape, 1 / len(points))
        interval_bounds_idx, interval_probs = self._interval_points_to_bounds(
            idx_in_interval, probs_in_interval, 1, circular, period=len(points)
        )

        return points[interval_bounds_idx], interval_probs

    def _hdi_from_bin_probabilities(self, bins, bin_probs, prob, circular, dx):
        if circular:
            bins = self._circular_standardize(bins)
            sorted_idx = np.argsort(bins)
            bins = bins[sorted_idx]
            bin_probs = bin_probs[sorted_idx]

        # find idx of bins in the interval
        sorted_idx = np.argsort(bin_probs)[::-1]
        cum_probs = bin_probs[sorted_idx].cumsum()
        interval_size = np.searchsorted(cum_probs, prob, side="left") + 1
        idx_in_interval = sorted_idx[:interval_size]
        idx_in_interval.sort()

        # get points in intervals
        intervals = bins[idx_in_interval]
        probs_in_interval = bin_probs[idx_in_interval]

        return self._interval_points_to_bounds(intervals, probs_in_interval, dx, circular)

    def _interval_points_to_bounds(self, points, probs, dx, circular, period=2 * np.pi):
        cum_probs = probs.cumsum()

        is_bound = np.diff(points) > dx * 1.01
        is_lower_bound = np.insert(is_bound, 0, True)
        is_upper_bound = np.append(is_bound, True)
        interval_bounds = np.column_stack([points[is_lower_bound], points[is_upper_bound]])
        interval_probs = (
            cum_probs[is_upper_bound] - cum_probs[is_lower_bound] + probs[is_lower_bound]
        )

        if (
            circular
            and np.mod(dx * 1.01 + interval_bounds[-1, -1] - interval_bounds[0, 0], period)
            <= dx * 1.01
        ):
            interval_bounds[-1, 1] = interval_bounds[0, 1]
            interval_bounds = interval_bounds[1:, :]
            interval_probs[-1] += interval_probs[0]
            interval_probs = interval_probs[1:]

        return interval_bounds, interval_probs

    def _pad_hdi_to_maxmodes(self, hdi_intervals, interval_probs, max_modes):
        if hdi_intervals.shape[0] > max_modes:
            warnings.warn(
                f"found more modes than {max_modes}, returning only the {max_modes} highest "
                "probability modes"
            )
            hdi_intervals = hdi_intervals[np.argsort(interval_probs)[::-1][:max_modes], :]
        elif hdi_intervals.shape[0] < max_modes:
            hdi_intervals = np.vstack(
                [hdi_intervals, np.full((max_modes - hdi_intervals.shape[0], 2), np.nan)]
            )
        return hdi_intervals

    def _mean(self, ary, round_to=None, skipna=False, axis=None):
        """Compute mean of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to None.
            Use None to return raw numbers.
        skipna : bool, default False
            If True, ignore NaN values.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the mean.
        """
        if skipna:
            ary = ary[~np.isnan(ary)]
        return round_num(np.mean(ary, axis=axis), round_to)

    def _median(self, ary, round_to=None, skipna=False, axis=None):
        """Compute median of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to None.
            Use None to return raw numbers.
        skipna : bool, default False
            If True, ignore NaN values.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the median.
        """
        if skipna:
            ary = ary[~np.isnan(ary)]
        return round_num(np.median(ary, axis=axis), round_to)

    def _mode(self, ary, round_to=None, skipna=False):
        ary = ary.flatten()

        if skipna:
            ary = ary[~np.isnan(ary)]

        if ary.size == 0:
            return np.nan
        if ary.size == 1:
            val = ary.item()
            return round_num(val, round_to) if ary.dtype.kind == "f" else val

        if ary.dtype.kind == "f":
            # For continuous data, we use the half-sample mode algorithm.
            if np.isnan(ary).any():
                return np.nan
            x = np.sort(ary)
            while len(x) > 2:
                n = (len(x) + 1) // 2
                # width of each window of n consecutive sorted values
                widths = x[n - 1 :] - x[: len(x) - n + 1]
                if len(x) == 3 and widths[0] == widths[1]:
                    # equal gaps: the middle point, as in Bickel & Frühwirth (2006)
                    return round_num(x[1], round_to)
                min_idx = np.argmin(widths)
                x = x[min_idx : min_idx + n]

            return round_num((x[0] + x[1]) / 2, round_to)
        # For discrete data, we use the most frequent value.
        vals, cnts = np.unique(ary, return_counts=True)
        return vals[cnts.argmax()]

    def _std(self, ary, round_to=None, skipna=False, axis=None):
        """Compute standard deviation of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to None.
            Use None to return raw numbers.
        skipna : bool, default False
            If True, ignore NaN values.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the standard deviation.
        """
        if skipna:
            ary = ary[~np.isnan(ary)]
        if np.size(ary) < 2:
            return np.nan
        return round_num(np.std(ary, axis=axis, ddof=1), round_to)

    def _var(self, ary, round_to=None, skipna=False, axis=None):
        """Compute variance of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to None.
            Use None to return raw numbers.
        skipna : bool, default False
            If True, ignore NaN values.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the variance.
        """
        if skipna:
            ary = ary[~np.isnan(ary)]
        if np.size(ary) < 2:
            return np.nan
        return round_num(np.var(ary, axis=axis, ddof=1), round_to)

    def _mad(self, ary, round_to=None, skipna=False, axis=None):
        """Compute median absolute deviation of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to None.
            Use None to return raw numbers.
        skipna : bool, default False
            If True, ignore NaN values.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the median absolute deviation.
        """
        if skipna:
            ary = ary[~np.isnan(ary)]
        if np.size(ary) == 0:
            return np.nan
        median = np.median(ary, axis=axis)
        mad = np.median(np.abs(ary - median), axis=axis)
        return round_num(mad, round_to)

    def _iqr(self, ary, quantiles=(0.25, 0.75), round_to=None, skipna=False, axis=None):
        """Compute interquantile range of values along the specified axis.

        Parameters
        ----------
        ary : array-like
            Input array.
        quantiles : tuple of two floats, default (0.25, 0.75)
            Quantiles to compute the interquantile range. Defaults to (0.25, 0.75), that is,
            the interquartile range.
        round_to : int or str, optional
            If integer, number of decimal places to round the result. If string of the
            form '2g' number of significant digits to round the result. Defaults to None.
            Use None to return raw numbers.
        skipna : bool, default False
            If True, ignore NaN values.
        axis : int, sequence of int or None, default None
            Axis or axes along which to compute the interquartile range.
        """
        if skipna:
            ary = ary[~np.isnan(ary)]
        if ary.size == 0:
            return np.nan
        if np.asarray(ary).dtype.kind == "b":
            ary = np.asarray(ary, dtype=float)
        q1, q3 = np.quantile(ary, quantiles, axis=axis)
        iqr = q3 - q1
        return round_num(iqr, round_to)
