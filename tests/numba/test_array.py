"""Test array functions."""

# pylint: disable=redefined-outer-name, no-self-use, protected-access
import numpy as np
import pytest
from numpy.testing import assert_allclose

from ..helpers import importorskip

importorskip("numba")

from arviz_stats.numba.array import NumbaArray, _histogram_jit, _quantile_ufunc, process_ary_axes


class TestProcessAryAxes:
    def test_process_ary_axes_single_axis(self, rng):
        ary = rng.normal(size=(3, 4, 5))
        result = process_ary_axes(ary, -1)
        assert result.shape == (3, 4, 5)

    def test_process_ary_axes_multiple_axes(self, rng):
        ary = rng.normal(size=(3, 4, 5))
        result = process_ary_axes(ary, [1, 2])
        assert result.shape == (3, 20)

    def test_process_ary_axes_negative_index(self, rng):
        ary = rng.normal(size=(3, 4, 5))
        result = process_ary_axes(ary, -2)
        assert result.shape == (3, 5, 4)


class TestQuantileUfunc:
    def test_quantile_ufunc_basic(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        q = np.array([0.25, 0.5, 0.75])
        out = np.zeros(3)
        _quantile_ufunc(a, q, out)
        assert out.shape == (3,)
        assert_allclose(out[1], 3.0, rtol=0.01)

    def test_quantile_ufunc_single_quantile(self):
        a = np.arange(100, dtype=float)
        q = np.array([0.5])
        out = np.zeros(1)
        _quantile_ufunc(a, q, out)
        assert_allclose(out[0], 49.5, rtol=0.01)


class TestHistogramJit:
    def test_histogram_jit_basic(self, rng):
        ary = rng.normal(size=100)
        hist, edges = _histogram_jit(ary, 10)
        assert len(hist) == 10
        assert len(edges) == 11
        assert np.sum(hist) == 100

    def test_histogram_jit_with_range(self, rng):
        ary = rng.normal(size=100)
        hist, edges = _histogram_jit(ary, 10, range=(-3, 3))
        assert len(hist) == 10
        assert len(edges) == 11
        assert edges[0] == -3
        assert edges[-1] == 3


class TestNumbaArray:
    def test_quantile_linear(self, rng):
        array_stats = NumbaArray()
        ary = rng.normal(size=(4, 100))
        result = array_stats.quantile(ary, np.array([0.5]), axis=-1)
        assert result.shape == (4, 1)

    def test_quantile_multiple_quantiles(self, rng):
        array_stats = NumbaArray()
        ary = rng.normal(size=(4, 100))
        result = array_stats.quantile(ary, [0.25, 0.5, 0.75], axis=-1)
        assert result.shape == (4, 3)

    @pytest.mark.parametrize(
        "axis,expected_shape",
        [
            (0, (20, 30, 1)),
            (1, (10, 30, 1)),
            (-1, (10, 20, 1)),
            (-2, (10, 30, 1)),
            (None, (1,)),
            ((0, 1), (30, 1)),
            ((0, -1), (20, 1)),
        ],
    )
    def test_quantile_axis(self, rng, axis, expected_shape):
        array_stats = NumbaArray()
        ary = rng.normal(size=(10, 20, 30))

        result = array_stats.quantile(ary, np.array([0.5]), axis=axis)

        assert result.shape == expected_shape

    @pytest.mark.parametrize(
        "axis,expected_shape",
        [
            (0, (3, 4)),
            (1, (2, 4)),
            (-1, (2, 3)),
            (None, ()),  # axis=None results in a 0-dimensional scalar
            ((0, 1), (4,)),  # Operating on multiple axes drops both
        ],
    )
    def test_quantile_scalar(self, rng, axis, expected_shape):
        """Test that passing a scalar quantile triggers the ndim==0 return path."""
        array_stats = NumbaArray()
        ary = rng.normal(size=(2, 3, 4))

        # We pass 0.5 (a scalar) instead of [0.5] (a list)
        result = array_stats.quantile(ary, 0.5, axis=axis)

        assert result.shape == expected_shape

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_quantile_axis_multiple_quantiles(self, rng, axis):
        array_stats = NumbaArray()
        ary = rng.normal(size=(10, 20, 30))
        result = array_stats.quantile(ary, [0.25, 0.5, 0.75], axis=axis)
        expected_shape = {
            0: (20, 30, 3),
            1: (10, 30, 3),
            -1: (10, 20, 3),
        }
        assert result.shape == expected_shape[axis]

    def test_quantile_fallback_non_linear(self, rng):
        array_stats = NumbaArray()
        ary = rng.normal(size=(4, 100))
        result = array_stats.quantile(ary, 0.5, axis=-1, method="midpoint")
        assert result.shape == (4,)

    @pytest.mark.parametrize("kwargs", [{"method": "nearest"}, {"skipna": True}])
    def test_quantile_fallback_matches_base(self, rng, kwargs):
        from arviz_stats.base.array import BaseArray

        ary = rng.normal(size=(4, 100, 3))
        ary[0, :5, 0] = np.nan
        q = [0.05, 0.5, 0.95]
        result = NumbaArray().quantile(ary, q, axis=(0, 1), **kwargs)
        expected = BaseArray().quantile(ary, q, axis=(0, 1), **kwargs)
        assert_allclose(result, expected)

    def test_histogram_basic(self, rng):
        array_stats = NumbaArray()
        ary = rng.normal(size=100)
        hist, edges = array_stats._histogram(ary, bins=10)
        assert len(hist) == 10
        assert len(edges) == 11

    def test_histogram_density(self, rng):
        array_stats = NumbaArray()
        ary = rng.normal(size=100)
        hist, edges = array_stats._histogram(ary, bins=10, density=True)
        bin_width = edges[1] - edges[0]
        assert_allclose(np.sum(hist) * bin_width, 1.0, rtol=0.01)

    def test_histogram_density_with_range(self, rng):
        from arviz_stats.base.array import BaseArray

        numba_stats = NumbaArray()
        base_stats = BaseArray()
        ary = rng.normal(size=1000)
        hist, edges = numba_stats._histogram(ary, bins=10, range=(-1.0, 1.0), density=True)
        base_hist, base_edges = base_stats._histogram(ary, bins=10, range=(-1.0, 1.0), density=True)
        assert_allclose(np.sum(hist * np.diff(edges)), 1.0)
        assert_allclose(hist, base_hist)
        assert_allclose(edges, base_edges)

    def test_histogram_bins_none(self, rng):
        array_stats = NumbaArray()
        ary = rng.normal(size=100)

        hist, bin_edges = array_stats._histogram(ary, bins=None)

        assert hist is not None
        assert bin_edges is not None
        assert len(hist) > 0
        assert len(bin_edges) == len(hist) + 1

    def test_histogram_weights_not_supported(self, rng):
        array_stats = NumbaArray()
        ary = rng.normal(size=100)
        weights = np.ones(100)
        with pytest.raises(NotImplementedError, match="weights"):
            array_stats._histogram(ary, bins=10, weights=weights)

    def test_kde_basic(self, rng):
        array_stats = NumbaArray()
        ary = rng.normal(size=(4, 100))
        grid, pdf, bw = array_stats.kde(ary, axis=-1, grid_len=256)  # pylint: disable=unpacking-non-sequence
        assert grid.shape == (4, 256)
        assert pdf.shape == (4, 256)
        assert bw.shape == (4,)

    def test_kde_bw_matches_base(self, rng):
        """The numba backend must return the same bandwidth as the base one."""
        from arviz_stats.base.array import BaseArray

        ary = rng.normal(size=(4, 100))
        _, _, bw = NumbaArray().kde(ary, axis=-1, grid_len=256)  # pylint: disable=unpacking-non-sequence
        _, _, expected_bw = BaseArray().kde(  # pylint: disable=unpacking-non-sequence
            ary, axis=-1, grid_len=256
        )
        assert_allclose(bw, expected_bw)

    @pytest.mark.parametrize(
        "axis,expected_shape,expected_bw_shape",
        [
            (0, (20, 30, 128), (20, 30)),
            (1, (10, 30, 128), (10, 30)),
            (-1, (10, 20, 128), (10, 20)),
            (-2, (10, 30, 128), (10, 30)),
            (None, (128,), ()),
            ((0, 1), (30, 128), (30,)),
            ((0, -1), (20, 128), (20,)),
        ],
    )
    def test_kde_axis(self, rng, axis, expected_shape, expected_bw_shape):
        array_stats = NumbaArray()
        ary = rng.normal(size=(10, 20, 30))

        grid, pdf, bw = array_stats.kde(ary, axis=axis, grid_len=128)  # pylint: disable=unpacking-non-sequence

        assert grid.shape == expected_shape
        assert pdf.shape == expected_shape
        assert bw.shape == expected_bw_shape

    def test_kde_circular_matches_base(self, rng):
        """The numba backend must honour ``circular``, like the base one does."""
        from arviz_stats.base.array import BaseArray

        ary = rng.vonmises(0.0, 2.0, size=(4, 100))

        grid, pdf, bw = NumbaArray().kde(  # pylint: disable=unpacking-non-sequence
            ary, axis=-1, circular=True, grid_len=256
        )
        e_grid, e_pdf, e_bw = BaseArray().kde(  # pylint: disable=unpacking-non-sequence
            ary, axis=-1, circular=True, grid_len=256
        )
        assert_allclose(grid, e_grid)
        assert_allclose(pdf, e_pdf)
        assert_allclose(bw, e_bw)

        # and the circular estimate must not silently be the linear one
        _, linear_pdf, _ = NumbaArray().kde(  # pylint: disable=unpacking-non-sequence
            ary, axis=-1, circular=False, grid_len=256
        )
        assert not np.allclose(pdf, linear_pdf)

    @pytest.mark.parametrize(
        "circular,kwargs",
        [
            (False, {"bw": 0.5}),
            (False, {"bw": 1}),
            (True, {"bw": 5.0}),
            (True, {"bw": 5}),
            (
                False,
                {
                    "bw_fct": 2,
                    "cumulative": True,
                    "custom_lims": (-4, 4),
                    "bound_correction": False,
                },
            ),
        ],
    )
    def test_kde_kwargs_match_base(self, rng, circular, kwargs):
        from arviz_stats.base.array import BaseArray

        if circular:
            ary = rng.vonmises(0.0, 2.0, size=(4, 100))
        else:
            ary = rng.normal(size=(4, 100))
        result = NumbaArray().kde(ary, axis=-1, circular=circular, grid_len=256, **kwargs)
        expected = BaseArray().kde(ary, axis=-1, circular=circular, grid_len=256, **kwargs)
        for res, exp in zip(result, expected):
            assert_allclose(res, exp)

    @pytest.mark.parametrize("circular", [False, True])
    def test_kde_bool_bw_raises(self, rng, circular):
        ary = rng.normal(size=(4, 100))
        with pytest.raises(ValueError, match="bool"):
            NumbaArray().kde(ary, axis=-1, circular=circular, bw=True)

    def test_kde_unknown_kwarg_raises(self, rng):
        ary = rng.normal(size=(4, 100))
        with pytest.raises(TypeError):
            NumbaArray().kde(ary, axis=-1, unknown_kwarg=True)

    def test_kde_ufunc_caching(self):
        array_stats = NumbaArray()
        assert array_stats._kde_ufunc is None
        _ = array_stats.kde_ufunc
        assert array_stats._kde_ufunc is not None
        ufunc1 = array_stats.kde_ufunc
        ufunc2 = array_stats.kde_ufunc
        assert ufunc1 is ufunc2
