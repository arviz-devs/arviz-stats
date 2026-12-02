"""Tests for core base functions."""

# pylint: disable=redefined-outer-name, no-self-use, protected-access
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal, assert_array_equal

from arviz_stats.base.core import _CoreBase


@pytest.fixture
def core():
    return _CoreBase()


class TestFFT:
    def test_fft(self, core):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        result = core.fft(x)
        expected = np.fft.fft(x)
        assert_array_almost_equal(result, expected)

    @pytest.mark.parametrize("n", [5, 10, 20])
    def test_rfft(self, core, rng, n):
        x = rng.normal(size=5)
        result = core.rfft(x, n=n)
        expected = np.fft.rfft(x, n=n)
        assert_array_almost_equal(result, expected)

    @pytest.mark.parametrize("n", [5, 10, 20])
    def test_irfft(self, core, rng, n):
        x = rng.normal(size=5)
        fft_result = np.fft.rfft(x, n=n)
        result = core.irfft(fft_result, n=n)
        expected = np.fft.irfft(fft_result, n=n)
        assert_array_almost_equal(result, expected)

    @pytest.mark.parametrize("axis", [-1, 0, 1])
    def test_rfft_axis(self, core, rng, axis):
        data = rng.normal(size=(4, 10, 5))
        result = core.rfft(data, n=20, axis=axis)
        expected = np.fft.rfft(data, n=20, axis=axis)
        assert_array_almost_equal(result, expected)


class TestAutoCorrelation:
    @pytest.mark.parametrize("axis", [-1, 0, 1, 2])
    def test_autocov_shape(self, core, rng, axis):
        x = rng.normal(size=(10, 20, 5))
        result = core.autocov(x, axis=axis)
        assert result.shape == x.shape

    def test_autocov_lag_zero(self, core, rng):
        x = rng.normal(size=(4, 100))
        result = core.autocov(x, axis=-1)
        for i in range(x.shape[0]):
            assert_allclose(result[i, 0], np.var(x[i, :]), rtol=0.01)

    def test_autocov_axis_zero(self, core, rng):
        x = rng.normal(size=(50, 3))
        result = core.autocov(x, axis=0)
        centered = x - x.mean(axis=0)
        expected = np.stack(
            [np.correlate(col, col, mode="full")[49:] / 50 for col in centered.T], axis=1
        )
        assert_allclose(result, expected, atol=1e-12)

    def test_autocorr_axis_zero(self, core, rng):
        x = rng.normal(size=(50, 3))
        autocov = core.autocov(x, axis=0)
        assert_allclose(core.autocorr(x, axis=0), autocov / autocov[0], atol=1e-12)

    @pytest.mark.parametrize("axis", [-1, 0, 1, 2])
    def test_autocorr_shape(self, core, rng, axis):
        x = rng.normal(size=(10, 20, 5))
        result = core.autocorr(x, axis=axis)
        assert result.shape == x.shape

    def test_autocorr_lag_zero(self, core, rng):
        x = rng.normal(size=(4, 100))
        result = core.autocorr(x, axis=-1)
        assert_allclose(result[:, 0], 1.0, atol=1e-10)

    def test_autocorr_invalid_axis(self, core, rng):
        x = rng.normal(size=(5, 10))
        with pytest.raises(ValueError, match="Only integer values"):
            core.autocorr(x, axis=1.5)

    def test_autocov_invalid_axis(self, core, rng):
        x = rng.normal(size=(5, 10))
        with pytest.raises(ValueError, match="Only integer values"):
            core.autocov(x, axis=1.5)


class TestCircularStatistics:
    def test_circular_mean_zero(self, core):
        angles = np.array([0.1, -0.1, 0.05, -0.05])
        result = core.circular_mean(angles)
        assert_allclose(result, 0.0, atol=0.05)

    def test_circular_mean_pi_boundary(self, core):
        angles = np.array([np.pi - 0.1, -np.pi + 0.1])
        result = core.circular_mean(angles)
        assert abs(abs(result) - np.pi) < 0.15

    @pytest.mark.parametrize(
        "input_val,expected",
        [
            (0.0, 0.0),
            (np.pi / 2, np.pi / 2),
            (np.pi, -np.pi),
            (-np.pi / 2, -np.pi / 2),
            (2 * np.pi, 0.0),
            (3 * np.pi, -np.pi),
        ],
    )
    def test_circular_standardize(self, core, input_val, expected):
        result = core._circular_standardize(np.array([input_val]))
        assert_allclose(result[0], expected, atol=1e-10)

    def test_circular_standardize_range(self, core):
        angles = np.linspace(-4 * np.pi, 4 * np.pi, 100)
        result = core._circular_standardize(angles)
        assert np.all(result >= -np.pi)
        assert np.all(result < np.pi)


class TestQuantile:
    @pytest.mark.parametrize("q", [0.25, 0.5, 0.75, 0.9])
    def test_quantile(self, core, q):
        x = np.arange(1, 101, dtype=float)
        result = core.quantile(x, q)
        expected = np.quantile(x, q)
        assert_allclose(result, expected)

    def test_quantile_multiple(self, core):
        x = np.arange(1, 101, dtype=float)
        result = core.quantile(x, [0.25, 0.5, 0.75])
        expected = np.quantile(x, [0.25, 0.5, 0.75])
        assert_allclose(result, expected)

    @pytest.mark.parametrize("axis", [None, 0, 1, -1])
    def test_quantile_axis(self, core, rng, axis):
        x = rng.normal(size=(10, 20))
        result = core.quantile(x, 0.5, axis=axis)
        expected = np.quantile(x, 0.5, axis=axis)
        assert_allclose(result, expected)

    @pytest.mark.parametrize("skipna", [True, False])
    def test_quantile_nan(self, core, skipna):
        x = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        result = core.quantile(x, 0.5, skipna=skipna)
        if skipna:
            assert_allclose(result, 3.0)
        else:
            assert np.isnan(result)

    def test_quantile_bool(self, core, rng):
        x = rng.uniform(size=(4, 100)) < 0.3
        q = [0.1, 0.5, 0.75, 0.9]
        result = core.quantile(x, q, axis=None)
        expected = np.quantile(x.astype(float), q)
        assert_allclose(result, expected)

        x = np.array([False, False, True, True, True], dtype=bool)
        assert_allclose(core.quantile(x, 0.5), 1.0)
        assert_allclose(core.eti(x, prob=0.5), [0.0, 1.0])

    @pytest.mark.parametrize("prob", [0.5, 0.9, 0.95])
    def test_eti(self, core, prob):
        x = np.arange(1, 101, dtype=float)
        result = core.eti(x, prob=prob)
        assert result.shape == (2,)
        assert result[0] < result[1]
        edge_prob = (1 - prob) / 2
        expected = np.quantile(x, [edge_prob, 1 - edge_prob])
        assert_allclose(result, expected)


class TestRanking:
    def test_float_rankdata(self, core):
        x = np.array([3.0, 1.0, 2.0, 4.0])
        result = core._float_rankdata(x)
        expected = np.array([3, 1, 2, 4])
        assert_array_equal(result, expected)

    def test_float_rankdata_range(self, core, rng):
        x = rng.normal(size=100)
        result = core._float_rankdata(x)
        assert_array_equal(np.sort(result), np.arange(1, 101))

    @pytest.mark.parametrize("relative", [True, False])
    def test_compute_ranks(self, core, relative):
        x = np.array([3.0, 1.0, 2.0, 4.0])
        result = core._compute_ranks(x, relative=relative)
        if relative:
            assert np.all(result >= 0)
            assert np.all(result <= 1)
        else:
            assert_array_equal(np.sort(result), [1, 2, 3, 4])

    def test_compute_ranks_discrete(self, core):
        x = np.array([3, 1, 2, 4], dtype=int)
        result = core._compute_ranks(x)
        assert result.dtype == np.int64

    @pytest.mark.parametrize("dtype", [np.int64, np.uint64, float, bool])
    def test_compute_ranks_ties(self, core, dtype):
        x = np.array([[0, 1, 0], [1, 0, 1]], dtype=dtype)
        ranks = core._compute_ranks(x)
        assert ranks.shape == x.shape
        assert_array_equal(np.sort(ranks, axis=None), np.arange(1, x.size + 1))
        assert ranks[x == 0].max() < ranks[x == 1].min()
        assert_array_equal(ranks, core._compute_ranks(x))
        assert_allclose(core._compute_ranks(x, relative=True), ranks / x.size)

    def test_compute_ranks_ties_not_biased_by_position(self, core):
        x = np.ones((4, 1000), dtype=int)
        ranks = core._compute_ranks(x)
        assert_array_equal(np.sort(ranks.ravel()), np.arange(1, x.size + 1))
        mean_rank = ranks.mean(axis=1)
        assert np.all(np.abs(mean_rank - (x.size + 1) / 2) < 200)

    def test_compute_ranks_large_integers(self, core):
        x = np.array([2**53 + 1, 2**53], dtype=np.int64)
        assert_array_equal(core._compute_ranks(x), [2, 1])

    def test_compute_ranks_discrete_dtype_consistency(self, core):
        draws = np.random.default_rng(3).integers(0, 2, size=(4, 1000))
        expected = core._compute_ranks(draws.astype(np.int64))
        assert expected[draws == 0].max() < expected[draws == 1].min()
        for dtype in (bool, np.uint8, np.int8, np.int32, np.uint64, np.float32, np.float64):
            ranks = core._compute_ranks(draws.astype(dtype))
            assert_array_equal(ranks, expected)


class TestBinning:
    def test_get_bininfo(self, core, rng):
        x = rng.normal(size=100)
        x_min, x_max, width = core._get_bininfo(x)
        assert x_min <= x.min()
        assert x_max >= x.max()
        assert width > 0

    @pytest.mark.parametrize("bins", [10, 20, 50])
    def test_get_bininfo_integer_bins(self, core, rng, bins):
        x = rng.normal(size=100)
        _, _, width = core._get_bininfo(x, bins=bins)
        expected_width = (x.max() - x.min()) / bins
        assert_allclose(width, expected_width, rtol=0.01)

    def test_get_bininfo_discrete(self, core, rng):
        x = rng.integers(0, 50, size=100)
        _, _, width = core._get_bininfo(x)
        assert width >= 1

    def test_get_bininfo_discrete_upper_edge(self, core, rng):
        x = rng.integers(0, 2, size=1000)
        assert core._get_bininfo(x) == (0, 2, 1)

    @pytest.mark.parametrize("high", [2, 10])
    def test_histogram_discrete(self, core, rng, high):
        x = rng.integers(-1, high, size=1000)
        counts, edges = core._histogram(x, density=False)
        values, expected = np.unique(x, return_counts=True)
        assert_array_equal(edges[:-1], values)
        assert_array_equal(counts, expected)

    def test_get_bins_sorted(self, core, rng):
        x = rng.normal(size=100)
        bins = core._get_bins(x)
        assert_array_equal(bins, np.sort(bins))

    def test_get_bins_coverage(self, core, rng):
        x = rng.normal(size=100)
        bins = core._get_bins(x)
        assert bins[0] <= x.min()
        assert bins[-1] >= x.max()

    def test_histogram_counts(self, core, rng):
        x = rng.normal(size=1000)
        counts, edges = core._histogram(x, density=False)
        assert counts.sum() == 1000
        assert len(counts) == len(edges) - 1

    @pytest.mark.parametrize("bins", [10, 20, 50])
    def test_histogram_bins(self, core, rng, bins):
        x = rng.normal(size=1000)
        counts, _ = core._histogram(x, bins=bins)
        assert len(counts) == bins

    def test_histogram_density(self, core, rng):
        x = rng.normal(size=1000)
        counts, edges = core._histogram(x, density=True)
        widths = np.diff(edges)
        integral = np.sum(counts * widths)
        assert_allclose(integral, 1.0, rtol=0.01)

    def test_histogram_range(self, core, rng):
        x = rng.normal(size=1000)
        _, edges = core._histogram(x, bins=20, range=(-2, 2))
        assert_allclose(edges[0], -2)
        assert_allclose(edges[-1], 2)


class TestHDI:
    @pytest.mark.parametrize("prob", [0.5, 0.9, 0.95])
    def test_hdi_linear_nearest_common(self, core, prob):
        x = np.arange(100, dtype=float)
        result = core._hdi_linear_nearest_common(x, prob=prob)
        assert result.shape == (2,)
        assert result[0] < result[1]

    def test_hdi_nearest(self, core, rng):
        x = rng.normal(size=1000)
        result = core._hdi_nearest(x, prob=0.9, circular=False, skipna=False)
        assert result.shape == (2,)
        assert result[0] < result[1]

    @pytest.mark.parametrize("prob", [0.5, 0.9, 0.95])
    def test_hdi_nearest_circular(self, core, rng, prob):
        x = rng.vonmises(0, 2, size=1000)
        result = core._hdi_nearest(x, prob=prob, circular=True, skipna=False)
        assert result.shape == (2,)
        assert np.all(result >= -np.pi)
        assert np.all(result <= np.pi)

    def test_hdi_nearest_skipna(self, core, rng):
        x = np.concatenate([rng.normal(size=100), [np.nan] * 10])
        result = core._hdi_nearest(x, prob=0.9, circular=False, skipna=True)
        assert not np.any(np.isnan(result))

    def test_hdi_nearest_nan(self, core, rng):
        x = np.append(rng.normal(size=100), np.nan)
        assert np.all(np.isnan(core._hdi_nearest(x, prob=0.9, circular=False, skipna=False)))


class TestMode:
    def test_mode_discrete(self, core):
        x = np.array([1, 2, 2, 2, 3, 3, 4])
        result = core._mode(x)
        assert result == 2

    def test_mode_continuous(self, core, rng):
        x = rng.normal(5, 1, 1000)
        result = core._mode(x)
        assert 3 < result < 7

    def test_mode_single_value(self, core):
        x = np.array([5.1234])
        assert core._mode(x) == 5.1234
        assert core._mode(x, round_to=2) == 5.12
        assert core._mode(np.array([5]), round_to=2) == 5
        assert core._mode(np.array([True]), round_to=2) is True

    def test_mode_empty(self, core):
        x = np.array([])
        result = core._mode(x)
        assert np.isnan(result)

    @pytest.mark.parametrize("x, expected", [([1.0, np.nan], 1.0), ([np.nan, np.nan], np.nan)])
    def test_mode_skipna_few_values(self, core, x, expected):
        result = core._mode(np.array(x), skipna=True)
        assert_allclose(result, expected)

    def test_mode_with_nan(self, core):
        x = np.array([1.0, 2.0, 2.0, np.nan, 2.0, 3.0])
        assert np.isnan(core._mode(x))
        assert_allclose(core._mode(x, skipna=True), 2.0)

    @pytest.mark.parametrize(
        "x, expected",
        [
            ([0.0, 10.0, 10.1], 10.05),
            ([12.0, 15.0, 25.0, 32.0, 37.0], 34.5),
            ([1.0, 2.0, 5.0, 20.0, 25.0, 27.0, 31.0], 26.0),
            ([1.0, 2.0, 2.0, 2.0, 3.0], 2.0),
            ([1.0, 2.0, 3.0], 2.0),
        ],
    )
    def test_mode_half_sample(self, core, x, expected):
        result = core._mode(np.array(x))
        assert_allclose(result, expected)


class TestStd:
    def test_std_continuous(self, core, rng):
        x = rng.normal(5, 1, 1000)
        result = core._std(x)
        assert_allclose(result, 1.0, rtol=0.1)

    def test_std_single_value(self, core):
        x = np.array([5.0])
        result = core._std(x)
        assert np.isnan(result)

    def test_std_empty(self, core):
        x = np.array([])
        result = core._std(x)
        assert np.isnan(result)

    def test_std_with_nan(self, core):
        x = np.array([1.0, 2.0, 2.0, np.nan, 2.0, 3.0])
        result = core._std(x)
        assert np.isnan(result)
        result = core._std(x, skipna=True)
        assert not np.isnan(result)


class TestVar:
    def test_var_continuous(self, core, rng):
        x = rng.normal(5, 2, 1000)
        result = core._var(x)
        assert_allclose(result, 4.0, rtol=0.1)

    def test_var_single_value(self, core):
        x = np.array([5.0])
        result = core._var(x)
        assert np.isnan(result)

    def test_var_empty(self, core):
        x = np.array([])
        result = core._var(x)
        assert np.isnan(result)

    def test_var_with_nan(self, core):
        x = np.array([1.0, 2.0, 2.0, np.nan, 2.0, 3.0])
        result = core._var(x)
        assert np.isnan(result)
        result = core._var(x, skipna=True)
        assert not np.isnan(result)


class TestMAD:
    def test_mad_continuous(self, core, rng):
        x = rng.normal(5, 1, 1000)
        result = core._mad(x)
        assert_allclose(result, 0.67, rtol=0.1)

    def test_mad_single_value(self, core):
        x = np.array([5.0])
        result = core._mad(x)
        assert result == 0.0

    def test_mad_empty(self, core):
        x = np.array([])
        result = core._mad(x)
        assert np.isnan(result)

    def test_mad_with_nan(self, core):
        x = np.array([1.0, 2.0, 2.0, np.nan, 2.0, 3.0])
        result = core._mad(x)
        assert np.isnan(result)
        result = core._mad(x, skipna=True)
        assert not np.isnan(result)


class TestIQR:
    def test_iqr_continuous(self, core, rng):
        x = rng.normal(5, 1, 1000)
        result = core._iqr(x)
        assert_allclose(result, 1.34, rtol=0.1)

    def test_iqr_single_value(self, core):
        x = np.array([5.0])
        result = core._iqr(x)
        assert result == 0.0

    def test_iqr_empty(self, core):
        x = np.array([])
        result = core._iqr(x)
        assert np.isnan(result)

    def test_iqr_with_nan(self, core):
        x = np.array([1.0, 2.0, 2.0, np.nan, 2.0, 3.0])
        result = core._iqr(x)
        assert np.isnan(result)
        result = core._iqr(x, skipna=True)
        assert not np.isnan(result)

    def test_iqr_bool(self, core):
        x = np.array([False, False, True, True], dtype=bool)
        assert_allclose(core._iqr(x), 1.0)
