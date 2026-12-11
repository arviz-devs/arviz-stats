# pylint: disable=invalid-name,too-many-lines
"""Density estimation functions for ArviZ."""

import math
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.signal import convolve, convolve2d
from scipy.signal.windows import gaussian
from scipy.sparse import coo_array
from scipy.special import (  # pylint: disable=no-name-in-module
    betainc,
    gammaln,
    ive,
    ndtr,
    ndtri,
)
from scipy.stats import binom

from arviz_stats.base.core import _CoreBase


class _DensityBase(_CoreBase):
    """Class with numpy+scipy only density related functions."""

    bw_methods_linear = ("scott", "silverman", "isj", "experimental")

    def dct1d(self, x):
        """Discrete Cosine Transform in 1 Dimension.

        Parameters
        ----------
        x : numpy array
            1 dimensional array of values for which the
            DCT is desired

        Returns
        -------
        output : DTC transformed values
        """
        x_len = len(x)

        even_increasing = np.arange(0, x_len, 2)
        # For odd x_len, x_len - 1 is even and would duplicate the even
        # indices while dropping all odd ones. Start from x_len - 2 instead
        # so that the decreasing indices are odd for both parities.
        odd_start = x_len - 2 if x_len % 2 else x_len - 1
        odd_decreasing = np.arange(odd_start, 0, -2)

        x = np.concatenate((x[even_increasing], x[odd_decreasing]))

        w_1k = np.r_[1, (2 * np.exp(-(0 + 1j) * (np.arange(1, x_len)) * np.pi / (2 * x_len)))]
        output = np.real(w_1k * self.fft(x))

        return output

    def _fixed_point(self, t, n, k_sq, a_sq):  # pylint: disable=no-self-use
        """Calculate t-zeta*gamma^[l](t).

        Implementation of the function t-zeta*gamma^[l](t) derived from equation (30) in [1].

        References
        ----------
        .. [1] Kernel density estimation via diffusion.
        Z. I. Botev, J. F. Grotowski, and D. P. Kroese.
        Ann. Statist. 38 (2010), no. 5, 2916--2957.
        """
        k_sq = np.asarray(k_sq, dtype=np.float64)
        a_sq = np.asarray(a_sq, dtype=np.float64)

        l = 7  # noqa: E741
        f = np.sum(np.power(k_sq, l) * a_sq * np.exp(-k_sq * np.pi**2 * t))
        f *= 0.5 * np.pi ** (2.0 * l)

        for j in np.arange(l - 1, 2 - 1, -1):
            c1 = (1 + 0.5 ** (j + 0.5)) / 3
            c2 = np.prod(np.arange(1.0, 2 * j + 1, 2, dtype=np.float64))
            c2 /= (np.pi / 2) ** 0.5
            t_j = np.power((c1 * (c2 / (n * f))), (2.0 / (3.0 + 2.0 * j)))
            f = np.sum(k_sq**j * a_sq * np.exp(-k_sq * np.pi**2.0 * t_j))
            f *= 0.5 * np.pi ** (2 * j)

        out = t - (2 * n * np.pi**0.5 * f) ** (-0.4)
        return out

    def _root(self, function, n, args, x, grid_range):
        # The right bound is at most 0.01
        found = False
        n = max(min(1050, n), 50)
        tol = 10e-12 + 0.01 * (n - 50) / 1000

        while not found:
            try:
                bw, res = brentq(function, 0, 0.01, args=args, full_output=True, disp=False)
                found = res.converged
            except ValueError:
                bw = 0
                tol *= 2.0
                found = False
            if bw <= 0 or tol >= 1:
                bw = (self.bw_silverman(x) / grid_range) ** 2
                return bw
        return bw

    def bw_scott(self, x, x_std=None, **kwargs):  # pylint: disable=unused-argument, no-self-use
        """Scott's Rule."""
        if x_std is None:
            x_std = np.std(x)
        bw = 1.06 * x_std * len(x) ** (-0.2)
        return bw

    def bw_silverman(self, x, x_std=None, **kwargs):  # pylint: disable=unused-argument
        """Silverman's Rule."""
        if x_std is None:
            x_std = np.std(x)
        q25, q75 = self.quantile(x, [0.25, 0.75])
        x_iqr = q75 - q25
        a = min(x_std, x_iqr / 1.34)
        bw = 0.9 * a * len(x) ** (-0.2)
        return bw

    def bw_isj(self, x, grid_counts=None, x_std=None, grid_range=None):
        """Improved Sheather-Jones bandwidth estimation.

        Notes
        -----
        Improved Sheather and Jones method as explained in [1]_.
        This method is used internally by the KDE estimator, resulting in saved computation time
        as minimums, maximums and the grid are pre-computed.

        References
        ----------
        .. [1] Kernel density estimation via diffusion.
        Z. I. Botev, J. F. Grotowski, and D. P. Kroese.
        Ann. Statist. 38 (2010), no. 5, 2916--2957.
        """
        x_len = len(x)

        # Relative frequency per bin
        if grid_counts is None:
            x_min = np.min(x)
            x_max = np.max(x)
            x_std = np.std(x)
            grid_len = 256
            grid_min = x_min - 0.5 * x_std
            grid_max = x_max + 0.5 * x_std
            grid_range = grid_max - grid_min
            grid_counts, _ = self._histogram(
                x, bins=grid_len, range=(grid_min, grid_max), density=False
            )
        else:
            grid_len = len(grid_counts) - 1

        grid_relfreq = grid_counts / x_len

        # Discrete cosine transform of the data
        a_k = self.dct1d(grid_relfreq)

        k_sq = np.arange(1, grid_len) ** 2
        a_sq = a_k[range(1, grid_len)] ** 2

        t = self._root(
            self._fixed_point, x_len, args=(x_len, k_sq, a_sq), x=x, grid_range=grid_range
        )
        h = t**0.5 * grid_range
        return h

    def bw_experimental(self, x, grid_counts=None, x_std=None, grid_range=None):
        """Experimental bandwidth estimator."""
        bw_silverman = self.bw_silverman(x, x_std=x_std)
        bw_isj = self.bw_isj(x, grid_counts=grid_counts, grid_range=grid_range)
        return 0.5 * (bw_silverman + bw_isj)

    def get_bw(self, x, bw, grid_counts=None, x_std=None, grid_range=None):
        """Compute bandwidth for a given data `x` and `bw`.

        Also checks `bw` is correctly specified.

        Parameters
        ----------
        x : 1-D numpy array
            1 dimensional array of sample data from the
            variable for which a density estimate is desired.
        bw: int, float or str
            If numeric, indicates the bandwidth and must be positive.
            If str, indicates the method to estimate the bandwidth.
        grid_counts : array-like, optional
            Precomputed histogram counts for the data `x`.
        x_std : float, optional
            Standard deviation of the data `x`.
        grid_range : float, optional
            Range of the grid used for histogram.

        Returns
        -------
        bw: float
            Bandwidth
        """
        if isinstance(bw, bool):
            raise ValueError(
                "`bw` must not be of type `bool`.\n"
                "Expected a positive numeric or one of the following strings:\n"
                f"{self.bw_methods_linear}."
            )
        if isinstance(bw, int | float | np.integer | np.floating):
            if bw < 0:
                raise ValueError(f"Numeric `bw` must be positive.\nInput: {bw:.4f}.")
        elif isinstance(bw, str):
            bw_lower = bw.lower()

            if bw_lower not in self.bw_methods_linear:
                raise ValueError(
                    "Unrecognized bandwidth method.\n"
                    f"Input is: {bw_lower}.\n"
                    f"Expected one of: {self.bw_methods_linear}."
                )

            bw_fun = getattr(self, f"bw_{bw_lower}")
            bw = bw_fun(x, grid_counts=grid_counts, x_std=x_std, grid_range=grid_range)
        else:
            raise ValueError(
                "Unrecognized `bw` argument.\n"
                "Expected a positive numeric or one of the following strings:\n"
                f"{self.bw_methods_linear}."
            )
        return bw

    def _normalize_angle(self, x, zero_centered=True):  # pylint: disable=no-self-use
        """Normalize angles.

        Normalize angles in radians to [-pi, pi) or [0, 2 * pi) according to `zero_centered`.
        """
        if zero_centered:
            return (x + np.pi) % (2 * np.pi) - np.pi
        return x % (2 * np.pi)

    def _vonmises_pdf(self, x, mu, kappa):  # pylint: disable=no-self-use
        """Calculate vonmises_pdf."""
        if kappa <= 0:
            raise ValueError("Argument 'kappa' must be positive.")
        pdf = 1 / (2 * np.pi * ive(0, kappa)) * np.exp(np.cos(x - mu) - 1) ** kappa
        return pdf

    def _a1inv(self, x):  # pylint: disable=no-self-use
        """Compute inverse function.

        Inverse function of the ratio of the first and
        zeroth order Bessel functions of the first kind.

        Returns the value k, such that a1inv(x) = k, i.e. a1(k) = x.
        """
        if 0 <= x < 0.53:
            return 2 * x + x**3 + (5 * x**5) / 6
        if x < 0.85:
            return -0.4 + 1.39 * x + 0.43 / (1 - x)
        return 1 / (x**3 - 4 * x**2 + 3 * x)

    def _kappa_mle(self, x):
        mean = self.circular_mean(x)
        kappa = self._a1inv(np.mean(np.cos(x - mean)))
        return kappa

    def bw_taylor(self, x):
        """Taylor's rule for circular bandwidth estimation.

        Notes
        -----
        This function implements a rule-of-thumb for choosing the bandwidth of a von Mises kernel
        density estimator that assumes the underlying distribution is von Mises as introduced in
        Taylor (2008) [1]_.
        It is analogous to Scott's rule for the Gaussian KDE.

        Circular bandwidth has a different scale from linear bandwidth. Unlike linear scale, low
        bandwidths are associated with oversmoothing and high values with undersmoothing.

        References
        ----------
        .. [1] C.C Taylor (2008). Automatic bandwidth selection for circular
            density estimation.
            Computational Statistics and Data Analysis, 52, 7, 3493–3500.
        """
        x_len = len(x)
        kappa = self._kappa_mle(x)
        num = 3 * x_len * kappa**2 * ive(2, 2 * kappa)
        den = 4 * np.pi**0.5 * ive(0, kappa) ** 2
        return (num / den) ** 0.4

    def check_custom_lims(self, custom_lims, x_min, x_max):  # pylint: disable=no-self-use
        """Check if `custom_lims` are of the correct type.

        It accepts numeric lists/tuples of length 2.

        Parameters
        ----------
        custom_lims : Object whose type is checked.

        Returns
        -------
        list
            Validated custom limits as a list of two numeric values.
        """
        if not isinstance(custom_lims, list | tuple):
            raise TypeError(
                "`custom_lims` must be a numeric list or tuple of length 2.\n"
                f"Not an object of {type(custom_lims)}."
            )

        if len(custom_lims) != 2:
            raise AttributeError(f"`len(custom_lims)` must be 2, not {len(custom_lims)}.")

        any_bool = any(isinstance(i, bool) for i in custom_lims)
        if any_bool:
            raise TypeError("Elements of `custom_lims` must be numeric or None, not bool.")

        custom_lims = list(custom_lims)  # convert to a mutable object
        if custom_lims[0] is None:
            custom_lims[0] = x_min

        if custom_lims[1] is None:
            custom_lims[1] = x_max

        all_numeric = all(isinstance(i, int | float | np.integer | np.number) for i in custom_lims)
        if not all_numeric:
            raise TypeError(
                "Elements of `custom_lims` must be numeric or None.\nAt least one of them is not."
            )

        if not custom_lims[0] < custom_lims[1]:
            raise ValueError("`custom_lims[0]` must be smaller than `custom_lims[1]`.")

        if custom_lims[0] > x_min or custom_lims[1] < x_max:
            raise ValueError("Some observations are outside `custom_lims` boundaries.")

        return custom_lims

    def get_grid(
        self,
        x_min,
        x_max,
        x_std,
        extend_fct,
        grid_len,
        custom_lims,
        extend=True,
        bound_correction=False,
    ):
        """Compute the grid that bins the data used to estimate the density function.

        Parameters
        ----------
        x_min : float
            Minimum value of the data
        x_max: float
            Maximum value of the data.
        x_std: float
            Standard deviation of the data.
        extend_fct: bool
            Indicates the factor by which `x_std` is multiplied
            to extend the range of the data.
        grid_len: int
            Number of bins
        custom_lims: tuple or list
            Custom limits for the domain of the density estimation.
            Must be numeric of length 2. Overrides `extend`.
        extend: bool, optional
            Whether to extend the range of the data or not.
            Default is True.
        bound_correction: bool, optional
            Whether the density estimations performs boundary correction or not.
            This does not impacts directly in the output, but is used
            to override `extend`. Overrides `extend`.
            Default is False.

        Returns
        -------
        grid_min: float
            Minimum value of the grid.
        grid_max: float
            Maximum value of the grid.
        grid_len: int
            Number of bins.
        """
        # Set up number of bins.
        grid_len = max(int(grid_len), 100)

        # Set up domain
        if custom_lims is not None:
            custom_lims = self.check_custom_lims(custom_lims, x_min, x_max)
            grid_min = custom_lims[0]
            grid_max = custom_lims[1]
        elif extend and not bound_correction:
            grid_extend = extend_fct * x_std
            grid_min = x_min - grid_extend
            grid_max = x_max + grid_extend
        else:
            grid_min = x_min
            grid_max = x_max
        return grid_min, grid_max, grid_len

    def kde_linear(
        self,
        x,
        bw="experimental",
        adaptive=False,
        extend=False,
        bound_correction=True,
        extend_fct=0,
        bw_fct=1,
        custom_lims=None,
        cumulative=False,
        grid_len=512,
    ):
        """One dimensional density estimation for linear data.

        Given an array of data points `x` it returns an estimate of
        the probability density function that generated the samples in `x`.

        Parameters
        ----------
        x : 1D numpy array
            Data used to calculate the density estimation.
        bw: int, float or str, optional
            If numeric, indicates the bandwidth and must be positive.
            If str, indicates the method to estimate the bandwidth and must be one of "scott",
            "silverman", "isj" or "experimental". Defaults to "experimental".
        adaptive: boolean, optional
            Indicates if the bandwidth is adaptive or not.
            It is the recommended approach when there are multiple modes with different spread.
            It is not compatible with convolution. Defaults to False.
        extend: boolean, default False
            Whether to extend the observed range for `x` in the estimation.
            It extends each bound by a multiple of the standard deviation of `x`
            given by `extend_fct`. Defaults to False.
        bound_correction: boolean, optional
            Whether to perform boundary correction on the bounds of `x` or not.
            Defaults to True.
        extend_fct: float, optional
            Number of standard deviations used to widen the lower and upper bounds of `x`.
            Defaults to 0.
        bw_fct: float, optional
            A value that multiplies `bw` which enables tuning smoothness by hand.
            Must be positive. Values below 1 decrease smoothness while values above 1 decrease it.
            Defaults to 1 (no modification).
        custom_lims: list or tuple, optional
            A list or tuple of length 2 indicating custom bounds for the range of `x`.
            Defaults to None which disables custom bounds.
        cumulative: bool, optional
            Whether return the PDF or the cumulative PDF. Defaults to False.
        grid_len: int, optional
            The number of intervals used to bin the data points i.e. the length of the grid used in
            the estimation. Defaults to 512.

        Returns
        -------
        grid : Gridded numpy array for the x values.
        pdf : Numpy array for the density estimates.
        bw: optional, the estimated bandwidth.
        """
        # Check `bw_fct` is numeric and positive
        if not isinstance(bw_fct, int | float | np.integer | np.floating):
            raise TypeError(f"`bw_fct` must be a positive number, not an object of {type(bw_fct)}.")

        if bw_fct <= 0:
            raise ValueError(f"`bw_fct` must be a positive number, not {bw_fct}.")

        # Preliminary calculations
        x_min = x.min()
        x_max = x.max()
        x_std = np.std(x)

        # Determine grid
        grid_min, grid_max, grid_len = self.get_grid(
            x_min, x_max, x_std, extend_fct, grid_len, custom_lims, extend, bound_correction
        )
        grid_range = grid_max - grid_min
        grid_counts, grid_edges = self._histogram(
            x, bins=grid_len, range=(grid_min, grid_max), density=False
        )

        # Bandwidth estimation
        bw = bw_fct * self.get_bw(x, bw, grid_counts, x_std, grid_range)

        # Density estimation
        if adaptive:
            grid, pdf = self.kde_adaptive(
                x, bw, grid_edges, grid_counts, grid_len, bound_correction
            )
        else:
            grid, pdf = self.kde_convolution(
                x, bw, grid_edges, grid_counts, grid_len, bound_correction
            )

        if cumulative:
            pdf = pdf.cumsum() / pdf.sum()
        else:
            # explicitly normalize to 1
            bin_width = grid_edges[1] - grid_edges[0]
            pdf /= pdf.sum() * bin_width

        return grid, pdf, bw

    # pylint: disable=no-self-use
    def kde_convolution(self, x, bw, grid_edges, grid_counts, grid_len, bound_correction):
        """Kernel density with convolution.

        One dimensional Gaussian kernel density estimation via convolution of the binned relative
        frequencies and a Gaussian filter. This is an internal function used by `kde()`.
        """
        # Calculate relative frequencies per bin
        bin_width = grid_edges[1] - grid_edges[0]
        f = grid_counts / bin_width / len(x)

        # Bandwidth must consider the bin width
        bw /= bin_width

        # See: https://stackoverflow.com/questions/2773606/gaussian-filter-in-matlab

        grid = (grid_edges[1:] + grid_edges[:-1]) / 2

        kernel_n = 2 * math.ceil(4 * bw) + 1

        kernel = gaussian(kernel_n, bw)

        if bound_correction:
            npad = int(grid_len / 5)
            f = np.concatenate([f[npad - 1 :: -1], f, f[grid_len : grid_len - npad - 1 : -1]])
            pdf = convolve(f, kernel, mode="same", method="direct")[npad : npad + grid_len]
        else:
            pdf = convolve(f, kernel, mode="same", method="direct")
        pdf /= bw * (2 * np.pi) ** 0.5

        return grid, pdf

    def kde_adaptive(self, x, bw, grid_edges, grid_counts, grid_len, bound_correction):
        """Compute Adaptive Kernel Density Estimation.

        Notes
        -----
        One dimensional adaptive Gaussian kernel density estimation.
        The implementation uses the binning technique.
        Since there is not a unique `bw`, the convolution is not possible.
        The alternative implemented in this function is known as Abramson's method.

        This is an internal function used by `kde()`.
        """
        # Pilot computations used for bandwidth adjustment
        pilot_grid, pilot_pdf = self.kde_convolution(
            x, bw, grid_edges, grid_counts, grid_len, bound_correction
        )

        # Adds to avoid np.log(0) and zero division
        pilot_pdf += 1e-9

        # Determine the modification factors
        pdf_interp = np.interp(x, pilot_grid, pilot_pdf)
        geom_mean = np.exp(np.mean(np.log(pdf_interp)))

        # Power of c = 0.5 -> Abramson's method
        adj_factor = (geom_mean / pilot_pdf) ** 0.5
        bw_adj = bw * adj_factor

        # Estimation of Gaussian KDE via binned method (convolution not possible)
        grid = pilot_grid

        if bound_correction:
            grid_npad = int(grid_len / 5)
            grid_width = grid_edges[1] - grid_edges[0]
            grid_pad = grid_npad * grid_width
            grid_padded = np.linspace(
                grid_edges[0] - grid_pad,
                grid_edges[grid_len - 1] + grid_pad,
                num=grid_len + 2 * grid_npad,
            )
            grid_counts = np.concatenate(
                [
                    grid_counts[grid_npad - 1 :: -1],
                    grid_counts,
                    grid_counts[grid_len : grid_len - grid_npad - 1 : -1],
                ]
            )
            bw_adj = np.concatenate(
                [
                    bw_adj[grid_npad - 1 :: -1],
                    bw_adj,
                    bw_adj[grid_len : grid_len - grid_npad - 1 : -1],
                ]
            )
            pdf_mat = (grid_padded - grid_padded[:, None]) / bw_adj[:, None]
            pdf_mat = np.exp(-0.5 * pdf_mat**2) * grid_counts[:, None]
            pdf_mat /= (2 * np.pi) ** 0.5 * bw_adj[:, None]
            pdf = np.sum(pdf_mat[:, grid_npad : grid_npad + grid_len], axis=0) / len(x)

        else:
            pdf_mat = (grid - grid[:, None]) / bw_adj[:, None]
            pdf_mat = np.exp(-0.5 * pdf_mat**2) * grid_counts[:, None]
            pdf_mat /= (2 * np.pi) ** 0.5 * bw_adj[:, None]
            pdf = np.sum(pdf_mat, axis=0) / len(x)

        return grid, pdf

    def kde_circular(
        self,
        x,
        bw="taylor",
        bw_fct=1,
        custom_lims=None,
        cumulative=False,
        grid_len=512,
    ):
        """One dimensional density estimation for circular data.

        Given an array of data points `x` measured in radians, it returns an estimate of the
        probability density function that generated the samples in `x`.

        Parameters
        ----------
        x : 1D numpy array
            Data used to calculate the density estimation.
        bw: int, float or str, optional
            If numeric, indicates the bandwidth and must be positive.
            If str, indicates the method to estimate the bandwidth and must be "taylor"
            since it is the only option supported so far. Defaults to "taylor".
        bw_fct: float, optional
            A value that multiplies `bw` which enables tuning smoothness by hand. Must be positive.
            Values above 1 decrease smoothness while values below 1 decrease it.
            Defaults to 1 (no modification).
        custom_lims: list or tuple, optional
            A list or tuple of length 2 indicating custom bounds for the range of `x`.
            Defaults to None which means the estimation limits are [-pi, pi].
        cumulative: bool, optional
            Whether return the PDF or the cumulative PDF. Defaults to False.
        grid_len: int, optional
            The number of intervals used to bin the data points
            i.e. the length of the grid used in the estimation. Defaults to 512.
        """
        # All values between -pi and pi
        x = self._normalize_angle(x)

        # Check `bw_fct` is numeric and positive
        if not isinstance(bw_fct, int | float | np.integer | np.floating):
            raise TypeError(f"`bw_fct` must be a positive number, not an object of {type(bw_fct)}.")

        if bw_fct <= 0:
            raise ValueError(f"`bw_fct` must be a positive number, not {bw_fct}.")

        # Determine bandwidth
        if isinstance(bw, bool):
            raise ValueError(
                "`bw` can't be of type `bool`.\nExpected a positive numeric or 'taylor'"
            )
        if isinstance(bw, int | float | np.integer | np.floating) and bw < 0:
            raise ValueError(f"Numeric `bw` must be positive.\nInput: {bw:.4f}.")
        if isinstance(bw, str):
            if bw == "taylor":
                bw = self.bw_taylor(x)
            else:
                raise ValueError(f"`bw` must be a positive numeric or `taylor`, not {bw}")
        bw *= bw_fct

        # Determine grid
        if custom_lims is not None:
            custom_lims = self.check_custom_lims(custom_lims, x.min(), x.max())
            grid_min = custom_lims[0]
            grid_max = custom_lims[1]
            assert grid_min >= -np.pi, "Lower limit can't be smaller than -pi"
            assert grid_max <= np.pi, "Upper limit can't be larger than pi"
        else:
            grid_min = -np.pi
            grid_max = np.pi

        bins = np.linspace(grid_min, grid_max, grid_len + 1)
        bin_counts, bin_edges = np.histogram(x, bins=bins, density=False)
        grid = 0.5 * (bin_edges[1:] + bin_edges[:-1])

        kern = self._vonmises_pdf(x=grid, mu=0, kappa=bw)
        pdf = np.fft.ifftshift(
            np.fft.irfft(np.fft.rfft(kern) * np.fft.rfft(bin_counts), n=grid_len)
        )
        pdf /= len(x)

        if cumulative:
            pdf = pdf.cumsum() / pdf.sum()

        return grid, pdf, bw

    def _kde(self, x, circular=False, grid_len=512, **kwargs):
        x = x.flatten()
        x = x[np.isfinite(x)]
        if x.size == 0 or np.all(x == x[0]):
            warnings.warn("Your data appears to have a single value or no finite values")

            return np.zeros(grid_len), np.full(grid_len, np.nan), np.nan

        if circular:
            if circular == "degrees":
                x = np.radians(x)
            kde_fun = self.kde_circular
        else:
            kde_fun = self.kde_linear

        return kde_fun(x, grid_len=grid_len, **kwargs)

    def _fast_kde_2d(self, x, y, gridsize=(128, 128), circular=False):
        """
        2D fft-based Gaussian kernel density estimate (KDE).

        The code was adapted from https://github.com/mfouesneau/faststats

        Parameters
        ----------
        x : Numpy array or list
        y : Numpy array or list
        gridsize : tuple
            Number of points used to discretize data. Use powers of 2 for fft optimization
        circular: bool
            If True use circular boundaries. Defaults to False

        Returns
        -------
        grid: A gridded 2D KDE of the input points (x, y)
        xmin: minimum value of x
        xmax: maximum value of x
        ymin: minimum value of y
        ymax: maximum value of y
        """
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        y = np.asarray(y, dtype=float)
        y = y[np.isfinite(y)]

        xmin, xmax = x.min(), x.max()
        ymin, ymax = y.min(), y.max()

        len_x = len(x)
        weights = np.ones(len_x)
        n_x, n_y = gridsize

        d_x = (xmax - xmin) / (n_x - 1)
        d_y = (ymax - ymin) / (n_y - 1)

        xyi = np.vstack((x, y)).T
        xyi -= [xmin, ymin]
        xyi /= [d_x, d_y]
        xyi = np.floor(xyi, xyi).T

        scotts_factor = len_x ** (-1 / 6)
        cov = np.cov(xyi, ddof=1)
        std_devs = np.diag(cov) ** 0.5
        kern_nx, kern_ny = np.round(scotts_factor * 2 * np.pi * std_devs)

        inv_cov = np.linalg.inv(cov * scotts_factor**2)

        x_x = np.arange(kern_nx) - kern_nx / 2
        y_y = np.arange(kern_ny) - kern_ny / 2
        # "ij" indexing so the kernel is laid out like the grid: x along rows, y along columns
        x_x, y_y = np.meshgrid(x_x, y_y, indexing="ij")

        kernel = np.vstack((x_x.flatten(), y_y.flatten()))
        kernel = np.dot(inv_cov, kernel) * kernel
        kernel = np.exp(-kernel.sum(axis=0) / 2)
        kernel = kernel.reshape((int(kern_nx), int(kern_ny)))

        boundary = "wrap" if circular else "symm"

        grid = coo_array((weights, xyi), shape=(n_x, n_y)).toarray()
        grid = convolve2d(grid, kernel, mode="same", boundary=boundary)

        norm_factor = np.linalg.det(2 * np.pi * cov * scotts_factor**2)
        norm_factor = len_x * d_x * d_y * norm_factor**0.5

        grid /= norm_factor

        return grid, xmin, xmax, ymin, ymax

    def _find_hdi_contours(self, density, hdi_probs):
        """
        Find contours enclosing regions of highest posterior density.

        Parameters
        ----------
        density : array-like
            A 2D KDE on a grid with cells of equal area.
        hdi_probs : array-like
            An array of highest density interval confidence probabilities.

        Returns
        -------
        contour_levels : array
            The contour levels corresponding to the given HDI probabilities.
        """
        # Using the algorithm from corner.py
        sorted_density = np.sort(density, axis=None)[::-1]
        sm = sorted_density.cumsum()
        sm /= sm[-1]

        contours = np.empty_like(hdi_probs)
        for idx, hdi_prob in enumerate(hdi_probs):
            try:
                contours[idx] = sorted_density[sm <= hdi_prob][-1]
            except IndexError:
                contours[idx] = sorted_density[0]

        return contours

    def _qds(self, x, nquantiles, binwidth, dotsize, stackratio, top_only):
        """Compute quantile dot stacking for 1D data."""
        x = x.flatten()
        x = x[np.isfinite(x)]
        qvalues, binwidth = self._compute_quantiles_and_binwidth(x, nquantiles, binwidth)

        # also catches a zero width (e.g. constant data), for which stacking never ends
        if not binwidth > 0:
            return np.full(nquantiles, np.nan), np.full(nquantiles, np.nan), np.nan

        stack_locs, stack_counts = self._wilkinson_algorithm(qvalues, binwidth)

        radius = dotsize * binwidth / 2
        dotheight = stackratio / (nquantiles * binwidth)

        x, y = self._layout_stacks(
            stack_locs,
            stack_counts,
            nquantiles,
            dotheight,
            top_only,
        )
        return x, y, radius

    def _ecdf(self, ary, npoints, pit):
        """Compute empirical cumulative distribution function (ECDF)."""
        ary = ary[np.isfinite(ary)]
        total_points = len(ary)
        if npoints is None:
            npoints = min(total_points, 200)

        if total_points == 0:
            eval_points = np.full(npoints, np.nan)
            ecdf = np.full(npoints, np.nan)
            return eval_points, ecdf

        if pit:
            eval_points = np.linspace(0, 1, npoints)
        else:
            eval_points = np.linspace(np.min(ary), np.max(ary), npoints)

        ary = np.sort(ary)
        ecdf = np.searchsorted(ary, eval_points, side="right") / total_points

        if pit:
            ecdf -= eval_points
        return eval_points, ecdf

    @staticmethod
    def _shapley_mean(values):
        """Compute closed-form Shapley contributions along the last axis."""
        n = values.shape[-1]
        if n == 0:
            return values.copy()
        if n == 1:
            return np.zeros(values.shape)

        harmonic_n = np.sum(1.0 / np.arange(1, n + 1))
        sum_values = np.sum(values, axis=-1, keepdims=True)
        mean_others = (sum_values - values) / (n - 1)

        return (values / n) + ((harmonic_n - 1) / n) * (values - mean_others)

    def _pot_c(self, ary):
        """Pointwise Order-based Test with Cauchy combination (Beta-based tests)."""
        ary = ary[np.isfinite(ary)]
        n = len(ary)

        if n == 0:
            return np.nan, np.array([]), np.array([])

        sort_idx = np.argsort(ary)
        x_sorted = ary[sort_idx]

        i_vals = np.arange(1, n + 1)

        probs = betainc(i_vals, i_vals[::-1], x_sorted)
        ps = 2 * np.minimum(probs, 1 - probs)
        cauchy_vals = np.tan((0.5 - ps) * np.pi)
        p_value = self._cauchy_combination(ps, cauchy_vals, truncate=True)

        shapley_vals = self._shapley_mean(cauchy_vals)

        shapley_unsorted = np.empty_like(shapley_vals)
        shapley_unsorted[sort_idx] = shapley_vals

        return p_value, shapley_vals, shapley_unsorted

    def _prit_c(self, ary):
        """Pointwise Rank-based Individual Test with Cauchy combination (Binomial-based tests)."""
        ary = ary[np.isfinite(ary)]
        n = len(ary)

        if n == 0:
            return np.nan, np.array([]), np.array([])

        sort_idx = np.argsort(ary)
        x = ary[sort_idx]
        N = len(x)

        ranks = np.searchsorted(x, x, side="right")

        p_exact = binom.pmf(ranks, N, x)
        probs1 = binom.cdf(ranks, N, x) - 0.5 * p_exact
        ps = 2 * np.minimum(probs1, 1 - probs1)

        cauchy_vals = np.tan((0.5 - ps) * np.pi)
        p_value = self._cauchy_combination(ps, cauchy_vals, truncate=True)
        shapley_vals = self._shapley_mean(cauchy_vals)

        shapley_unsorted = np.empty_like(shapley_vals)
        shapley_unsorted[sort_idx] = shapley_vals

        return p_value, shapley_vals, shapley_unsorted

    def _piet_c(self, ary):
        """Pointwise Inverse-CDF Evaluation Tests Combination (Exp(1)-based tests)."""
        ary = ary[np.isfinite(ary)]
        n = len(ary)

        if n == 0:
            return np.nan, np.array([]), np.array([])

        sort_idx = np.argsort(ary)
        ary = ary[sort_idx]
        pe = -np.expm1(np.log(ary))
        ps = 2 * np.minimum(pe, 1 - pe)
        cauchy_vals = np.tan((0.5 - ps) * np.pi)
        p_value = self._cauchy_combination(ps, cauchy_vals, truncate=False)
        shapley_vals = self._shapley_mean(cauchy_vals)

        shapley_unsorted = np.empty_like(shapley_vals)
        shapley_unsorted[sort_idx] = shapley_vals

        return p_value, shapley_vals, shapley_unsorted

    def _mtc_c(self, ary):
        """Pointwise multi-chain uniformity test with Cauchy combination.

        Tests whether multiple chains have the same rank distribution using a
        hypergeometric-based test. The input is expected to be a 2D array of
        fractional ranks with shape ``(n_chains, n_draws)``.

        Parameters
        ----------
        ary : array-like
            2D array of fractional ranks in [0, 1], with shape (n_chains, n_draws).

        Returns
        -------
        p_value : float
            Global p-value from the multi-chain test.
        b_shapley_vals : ndarray
            Between-chain Shapley contributions for each chain per draw,
            shape (n_draws, n_chains).
        w_shapley_vals : ndarray
            Draw-wise Shapley contributions to the global p-value,
            shape (n_draws,).
        """
        ary = np.asarray(ary)
        if ary.ndim != 2:
            raise ValueError("_mtc_c expects a 2D array")
        if not np.all(np.isfinite(ary)):
            raise ValueError("_mtc_c requires finite fractional ranks (no NaN or Inf).")

        n_chains, n_draws = ary.shape

        if n_draws == 0:
            return np.nan, np.array([]), np.array([])
        if n_chains < 2:
            raise ValueError("_mtc_c requires at least 2 chains for a multi-chain test.")

        max_lag = min(100, n_draws - 1)
        z = np.arange(1, n_draws + 1) / (n_draws + 1)
        samples = n_chains * n_draws
        k = np.floor(z * samples).astype(int)
        tau = np.stack([self._geyer_taus(chain, z, max_lag) for chain in ary])
        tau_pooled = np.maximum(np.median(tau, axis=0), 1)

        sorted_ary = np.sort(ary, axis=1)
        ecdfs = np.stack(
            [np.searchsorted(sorted_ary[j], z, side="right") for j in range(n_chains)], axis=1
        )
        eps = np.finfo(float).eps
        tiny = np.finfo(float).tiny
        mean = n_draws * k / samples
        pointwise = np.empty((n_draws, n_chains))
        for idx in range(n_draws):
            # The hypergeometric null is shared by all chains for a given threshold
            pmf = self._hypergeom_pmf_row(samples, k[idx], n_draws)
            lower = np.cumsum(pmf)
            upper = np.cumsum(pmf[::-1])[::-1]
            x = ecdfs[idx]
            above = x > mean[idx]
            # Mid-p tail nearest to the observed count. Use the lower or upper tail directly
            # instead of mirroring the distribution, so no precision is lost in the far tails.
            tail = np.where(above, upper[x], lower[x]) - 0.5 * pmf[x]
            p_mid = np.clip(2 * tail, tiny, 1)
            # Convert the mid-p value to a z-score for the pointwise test
            score = ndtri(p_mid / 2) / np.sqrt(tau_pooled[idx])
            # Two-sided p-value for the pointwise test
            pointwise[idx] = np.clip(2 * ndtr(score), eps, 1 - eps)

        valid = n_draws * np.minimum(z, 1 - z) >= 10
        if not valid.any():
            return np.nan, np.zeros((n_draws, n_chains)), np.zeros(n_draws)

        b_cauchy_vals = np.zeros((n_draws, n_chains))
        w_cauchy_vals = np.zeros(n_draws)
        b_cauchy_vals[valid] = np.tan((0.5 - pointwise[valid]) * np.pi)
        combined = np.clip(0.5 - np.arctan(b_cauchy_vals[valid].mean(axis=1)) / np.pi, eps, 1 - eps)
        w_cauchy_vals[valid] = np.tan((0.5 - combined) * np.pi)
        p_value = 0.5 - np.arctan(w_cauchy_vals[valid].mean()) / np.pi

        b_shapley_vals = self._shapley_mean(b_cauchy_vals)
        w_shapley_vals = np.zeros(n_draws)
        w_shapley_vals[valid] = self._shapley_mean(w_cauchy_vals[valid])
        return p_value, b_shapley_vals, w_shapley_vals

    @staticmethod
    def _hypergeom_pmf_row(pop_size, successes, n_draws):
        """Exact hypergeometric PMF for ``t = 0, ..., n_draws``.

        The recurrence is started at the mode (computed in log-space to stay finite) and
        extended outwards in both directions. This avoids the underflow of a forward
        recurrence from ``t = 0`` and is shared across all chains for a given threshold.
        """
        support_low = max(0, n_draws - (pop_size - successes))
        support_high = min(n_draws, successes)
        pmf = np.zeros(n_draws + 1)

        mode = int(np.floor((n_draws + 1) * (successes + 1) / (pop_size + 2)))
        mode = min(max(mode, support_low), support_high)
        log_pmf = (
            gammaln(successes + 1)
            - gammaln(mode + 1)
            - gammaln(successes - mode + 1)
            + gammaln(pop_size - successes + 1)
            - gammaln(n_draws - mode + 1)
            - gammaln(pop_size - successes - n_draws + mode + 1)
            - gammaln(pop_size + 1)
            + gammaln(n_draws + 1)
            + gammaln(pop_size - n_draws + 1)
        )
        pmf[mode] = np.exp(log_pmf)

        if mode > support_low:
            t = np.arange(mode - 1, support_low - 1, -1)
            ratio = ((t + 1) * (pop_size - successes - n_draws + t + 1)) / (
                (successes - t) * (n_draws - t)
            )
            pmf[support_low:mode] = (pmf[mode] * np.cumprod(ratio))[::-1]
        if mode < support_high:
            t = np.arange(mode + 1, support_high + 1)
            ratio = (
                (successes - t + 1) * (n_draws - t + 1) / (t * (pop_size - successes - n_draws + t))
            )
            pmf[mode + 1 : support_high + 1] = pmf[mode] * np.cumprod(ratio)
        return pmf

    def _geyer_taus(self, chain, z, max_lag):
        """Estimate Geyer autocorrelation times for each threshold indicator."""
        n = len(chain)
        counts = np.searchsorted(np.sort(chain), z, side="right")
        unique_counts, first, inverse = np.unique(counts, return_index=True, return_inverse=True)
        constant = (unique_counts == 0) | (unique_counts == n)
        tau = np.ones(len(unique_counts))
        active = ~constant
        if active.any():
            thresholds = z[first[active]]
            k = unique_counts[active]
            p = k / n
            q = (n - k) / n
            pair_count = (max_lag + 1) // 2
            rho = np.empty((len(k), 2 * pair_count))
            if pair_count:
                rho[:, 0] = 1
            for lag in range(1, 2 * pair_count):
                maxima = np.sort(np.maximum(chain[:-lag], chain[lag:]))
                joint = np.searchsorted(maxima, thresholds, side="right")
                left = k - np.searchsorted(np.sort(chain[-lag:]), thresholds, side="right")
                right = k - np.searchsorted(np.sort(chain[:lag]), thresholds, side="right")
                neither = n - lag - left - right + joint
                covariance = joint * q**2 - (left + right - 2 * joint) * p * q + neither * p**2
                rho[:, lag] = covariance / (k * q)
            pairs = rho[:, ::2] + rho[:, 1::2]
            tau[active] = -1 + 2 * self._geyer_initial_sequences(pairs)
        return tau[inverse]

    def _cauchy_combination(self, ps, cauchy_vals, truncate):
        """Combine p-values using the Cauchy combination method.

        With ``truncate=True`` this is the truncated Cauchy combination test:
        terms with p >= 0.5 are zeroed out but the denominator remains the
        total number of terms, following Eq. (24) of Tesso and Vehtari (2026),
        https://arxiv.org/abs/2603.02928. An input with no p-values below 0.5
        therefore yields a statistic of 0 and a p-value of 0.5.
        """
        if truncate:
            cauchy_mean = np.mean(np.where(ps < 0.5, cauchy_vals, 0.0))
        else:
            cauchy_mean = np.mean(cauchy_vals)
        return 0.5 - np.arctan(cauchy_mean) / np.pi

    def _compute_quantiles_and_binwidth(self, values, nquantiles, binwidth=None):
        """
        Compute evenly spaced quantile values and binwidth.

        Parameters
        ----------
        values : array-like
            Input data.
        nquantiles : int
            Number of quantiles to compute.
        binwidth : float, optional
            Pre-computed binwidth. If None, it will be estimated.

        Returns
        -------
        qvalues : ndarray
            The computed quantile values (sorted).
        binwidth : float
            Binwidth for stacking dots.
        """
        len_values = len(values)
        if nquantiles > len_values:
            warnings.warn(
                f"nquantiles ({nquantiles}) must be ≤ number of data points ({len_values});"
                f"using {len_values} instead.",
                UserWarning,
            )
            nquantiles = len_values

        if nquantiles < 1:
            return np.array([]), np.nan

        qlist = np.linspace(1 / (2 * nquantiles), 1 - 1 / (2 * nquantiles), nquantiles)
        qvalues = self.quantile(values, qlist)

        if binwidth is None:
            binwidth = ((qvalues[-1] - qvalues[0]) ** 2 / (2 * nquantiles * np.pi)) ** 0.5

        return qvalues, binwidth

    def _wilkinson_algorithm(self, values, binwidth):
        """
        Wilkinson's algorithm to distribute dots into horizontal stacks [1]_.

        Parameters
        ----------
        values : array-like
            Sorted numeric values.
        binwidth : float
            Horizontal binwidth for stacking.

        Returns
        -------
        stack_locs : list of float
            Central location of each stack.
        stack_counts : list of int
            Number of dots in each stack.

        References
        ----------
        .. [1] Wilkinson, L. *Dot plots*. The American Statistician. (1999).
           https://doi.org/10.1080/00031305.1999.10474474
        """
        ndots = len(values)
        count = 0
        stack_locs, stack_counts = [], []

        while count < ndots:
            stack_first_dot = values[count]
            num_dots_stack = 0
            while count < ndots and values[count] - stack_first_dot < binwidth:
                num_dots_stack += 1
                count += 1
            stack_locs.append((stack_first_dot + values[count - 1]) / 2)
            stack_counts.append(num_dots_stack)

        return stack_locs, stack_counts

    def _layout_stacks(
        self,
        stack_locs,
        stack_counts,
        nquantiles,
        dotheight,
        top_only,
    ):
        """Use count and location of stacks to get coordinates of dots.

        Parameters
        ----------
        stack_locs : array-like
            Central x (or y) position of each stack.
        stack_counts : array-like of int
            Number of dots in each stack.
        nquantiles : int
            Total number of quantiles (dots).
        dotheight : float
            Height of each dot.
        top_only : bool, default False
            When True, return only the top dot from each horizontal stack
            (i.e., the maximum y per bin). When False, return all dots.

        Returns
        -------
        x, y : ndarray
            Coordinates of each dot.
        """
        stack_locs = np.asarray(stack_locs)
        stack_counts = np.asarray(stack_counts, dtype=int)
        binradius = dotheight / 2

        if top_only:
            x = stack_locs
            y = dotheight * (stack_counts - 1) + binradius
            # pad with NaNs because we are returning fewer points than nquantiles
            x_pad = np.full(nquantiles, np.nan)
            y_pad = np.full(nquantiles, np.nan)
            m = min(len(x), nquantiles)
            x_pad[:m] = x[:m]
            y_pad[:m] = y[:m]
            return x_pad, y_pad

        x = np.repeat(stack_locs, stack_counts)
        y = np.hstack(
            [dotheight * np.arange(count) + binradius for count in stack_counts if count > 0]
        )
        return x, y
