"""Array numba functions."""

import numpy as np
from numba import guvectorize, jit

from arviz_stats.base.array import BaseArray


def process_ary_axes(ary, axes):
    """Process input array and axes to ensure input core dims are flattened into the last axis.

    Parameters
    ----------
    ary : array_like
    axes : int or sequence of int
    """
    if isinstance(axes, int):
        axes = [axes]
    axes = [ax if ax >= 0 else ary.ndim + ax for ax in axes]
    reordered_axes = [i for i in range(ary.ndim) if i not in axes] + list(axes)
    ary = np.transpose(ary, axes=reordered_axes)
    ary = ary.reshape((*ary.shape[: -len(axes)], -1))
    return ary


@guvectorize(
    "void(float64[:], float64[:], float64[:])",
    "(n),(m)->(m)",
    target="parallel",
    cache="true",
    nopython=True,
)
def _quantile_ufunc(a, q, out):
    out[:] = 0
    aux = np.quantile(a, q)
    for i in np.ndindex(out.shape):
        out[i] = aux[i]


@jit(nopython=True)
def _histogram_jit(ary, bins, range=None):  # pylint: disable=redefined-builtin
    return np.histogram(ary, bins, range)


class NumbaArray(BaseArray):
    """Class with numba accelerated/guvectorized functions that take array inputs."""

    def __init__(self):
        """Initialize class to reimplement bottleneck methods with numba."""
        super().__init__()
        self._kde_ufunc = None
        self._hist_ufunc = None

    def quantile(self, ary, quantile, axis=-1, method="linear", skipna=False, weights=None):
        """Compute the quantile.

        Notes
        -----
        When `method` is not "linear", `skipna` is True or `weights` are given, this falls
        back to the pure numpy quantile function. Otherwise, numba is used to jit compile
        the quantile function and ensure it is a ufunc.
        """
        if method != "linear" or skipna or weights is not None:
            return super().quantile(
                ary, quantile, axis=axis, method=method, skipna=skipna, weights=weights
            )

        axes = axis
        if axes is not None:
            ary = process_ary_axes(ary, axes)
            axes = [(-1,), (0,), (0,)]
        else:
            ary = ary.ravel()
            axes = [(-1,), (0,), (0,)]

        quantile_ary = np.atleast_1d(quantile)

        # pylint: disable=no-value-for-parameter, unexpected-keyword-arg
        result = _quantile_ufunc(ary, quantile_ary, axes=axes)

        result = np.moveaxis(result, 0, -1)

        if np.ndim(quantile) == 0:
            return result[..., 0]

        return result

    def _histogram(self, ary, bins=None, range=None, weights=None, density=True):  # pylint: disable=redefined-builtin
        """Compute the histogram of the data."""
        if bins is None:
            bins = self._get_bins(ary)
        if weights is not None:
            raise NotImplementedError("numba doesn't support the weights argument")
        hist, bin_edges = _histogram_jit(ary, bins, range)
        if density:
            widths = bin_edges[1:] - bin_edges[:-1]
            hist = np.divide(hist, len(ary) * widths, out=np.zeros(widths.shape), where=widths > 0)
        return hist, bin_edges

    @property
    def kde_ufunc(self):
        """Property to cache the guvectorized kde function.

        Notes
        -----
        The function being guvectorized is the kde method of the class,
        so it can't be done until the class is initialized.
        """
        if self._kde_ufunc is None:
            # pylint: disable=line-too-long, unused-argument
            @guvectorize(
                [
                    "void(float64[:],float64[:],boolean,float64,boolean,float64[:],float64[:],float64[:])",
                    "void(float64[:],float64[:],boolean,UnicodeCharSeq(1),boolean,float64[:],float64[:],float64[:])",
                ],
                "(n),(m),(),(),()->(m),(m),()",
                cache=True,
                target="parallel",
                nopython=False,
                forceobj=True,
            )
            def kde_gufunc(a, grid_in, circular, bw, adaptive, grid, pdf, bw_out):
                grid[:] = 0
                pdf[:] = 0
                bw_out[0] = 0
                bw = {
                    "t": "scott",
                    "e": "experimental",
                    "i": "isj",
                    "s": "silverman",
                    "y": "taylor",
                    "d": "dpi",
                }.get(bw, bw)
                if circular:
                    grid_aux, pdf_aux, bw_aux = self.kde_circular(a, bw=bw, grid_len=len(grid_in))
                else:
                    grid_aux, pdf_aux, bw_aux = self.kde_linear(
                        a, bw=bw, adaptive=adaptive, grid_len=len(grid_in)
                    )
                for i in np.ndindex(grid.shape):
                    grid[i] = grid_aux[i]
                    pdf[i] = pdf_aux[i]
                bw_out[0] = bw_aux

            self._kde_ufunc = kde_gufunc
        return self._kde_ufunc

    def kde(self, ary, axis=-1, circular=False, grid_len=512, **kwargs):
        """Compute the guvectorized kde.

        Parameters
        ----------
        ary : array-like
            Input array.
        axis : int, sequence of int or None, default -1
            Axis or axes along which the KDE is computed.
        circular : bool, default False
            Whether the data is circular (e.g., angles).
        grid_len : int, default 512
            Number of points on the KDE grid.
        **kwargs : any, optional
            Additional keyword arguments forwarded to the array or dataarray interface.
            See :func:`arviz_stats.base.array_stats.kde` for the full list of supported arguments.

        Notes
        -----
        There currenly is no jit compiling of the kde computation steps other than the
        ``histogram`` computation. Numba is only used for ufunc generation.
        The ufunc is cached the first time to avoid unnecessary compilation while
        ensuring the proper method of the initialized class is the one being guvectorized.
        The ufunc only takes ``bw`` and ``adaptive``, any other keyword argument
        falls back to the base implementation, as does a ``bw`` that is neither
        a string nor a number.
        """
        bw = kwargs.get("bw", "dpi" if circular else "experimental")
        if (
            set(kwargs) - {"bw", "adaptive"}
            or isinstance(bw, bool)
            or not isinstance(bw, str | int | float | np.integer | np.floating)
        ):
            return super().kde(ary, axis=axis, circular=circular, grid_len=grid_len, **kwargs)
        if axis is not None:
            ary = process_ary_axes(ary, axis)
            kwargs["axes"] = [(-1,), (0,), (), (), ()]
        else:
            ary = ary.ravel()
        if not isinstance(bw, str):
            bw = float(bw)
        bw = {
            "scott": "t",
            "experimental": "e",
            "isj": "i",
            "silverman": "s",
            "taylor": "y",
            "dpi": "d",
        }.get(bw, bw)
        adaptive = kwargs.get("adaptive", False)

        # pylint: disable=no-value-for-parameter
        return self.kde_ufunc(ary, np.empty(grid_len), circular, bw, adaptive)


NumbaArray.histogram.__doc__ = (
    NumbaArray.histogram.__doc__
    + """

Notes
-----
The `weights` argument is not supported, but the `density` argument is supported.
It uses the jit compiled histogram function to accelerate computations.
``histogram`` is called in multiple places along the codebase
(like the ``kde`` function for instance),
so this function alone accelerates slightly a significant part of the codebase.
"""
)

array_stats = NumbaArray()
