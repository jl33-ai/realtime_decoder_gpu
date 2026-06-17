"""Tests for realtime_decoder_gpu.utils."""

import numpy as np
import pytest

from realtime_decoder_gpu import utils


class TestNormalizeToProbability:

    def test_sums_to_one(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        out = utils.normalize_to_probability(x)
        assert np.isclose(out.sum(), 1.0)

    def test_preserves_ratios(self):
        x = np.array([1.0, 3.0])
        out = utils.normalize_to_probability(x)
        assert np.isclose(out[1] / out[0], 3.0)

    def test_ignores_nan(self):
        x = np.array([1.0, np.nan, 1.0, 2.0])
        out = utils.normalize_to_probability(x)
        # nansum of finite entries is 4 -> finite entries scaled by 1/4
        assert np.isclose(np.nansum(out), 1.0)
        assert np.isclose(out[0], 0.25)

    def test_2d(self):
        x = np.ones((3, 4))
        out = utils.normalize_to_probability(x)
        assert np.isclose(np.nansum(out), 1.0)
        assert np.allclose(out, 1.0 / 12)


class TestApplyNoAnimBoundary:

    def test_fills_gaps_between_arms(self):
        x_bins = np.arange(10)
        arm_coords = [[0, 2], [5, 7]]
        img = np.ones(10)
        out = utils.apply_no_anim_boundary(x_bins, arm_coords, img, 0)

        # bins 3,4 (gap) and 8,9 (after last arm) are "no animal"
        zeroed = set(np.where(out == 0)[0].tolist())
        assert zeroed == {3, 4, 8, 9}
        # interior arm bins untouched
        for b in (0, 1, 2, 5, 6, 7):
            assert out[b] == 1

    def test_fill_value_nan(self):
        x_bins = np.arange(10)
        arm_coords = [[0, 2], [5, 7]]
        img = np.ones(10)
        out = utils.apply_no_anim_boundary(x_bins, arm_coords, img, np.nan)
        assert np.isnan(out[3]) and np.isnan(out[4])
        assert np.isnan(out[8]) and np.isnan(out[9])

    def test_mutates_in_place(self):
        x_bins = np.arange(10)
        arm_coords = [[0, 2], [5, 7]]
        img = np.ones(10)
        out = utils.apply_no_anim_boundary(x_bins, arm_coords, img, 0)
        assert out is img  # documented in-place mutation

    def test_2d_zeros_rows_and_columns(self):
        x_bins = np.arange(10)
        arm_coords = [[0, 2], [5, 7]]
        img = np.ones((10, 10))
        out = utils.apply_no_anim_boundary(x_bins, arm_coords, img, 0)
        # gap rows and columns are fully zeroed
        assert np.all(out[3, :] == 0)
        assert np.all(out[:, 4] == 0)
        # an interior cell remains
        assert out[1, 6] == 1


class TestEstimateNewStats:

    def test_matches_numpy_mean_and_var(self):
        rng = np.random.default_rng(1)
        data = rng.normal(5.0, 2.0, size=500)

        mean = 0.0
        M2 = 0.0
        count = 0
        for v in data:
            mean, M2, count = utils.estimate_new_stats(v, mean, M2, count)

        assert count == len(data)
        assert np.isclose(mean, np.mean(data))
        # M2 / count is the population variance
        assert np.isclose(M2 / count, np.var(data))

    def test_vectorized_inputs(self):
        # estimate_new_stats works element-wise on arrays too
        mean = np.zeros(3)
        M2 = np.zeros(3)
        count = 0
        samples = [np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])]
        for s in samples:
            mean, M2, count = utils.estimate_new_stats(s, mean, M2, count)
        assert np.allclose(mean, [2.0, 2.0, 2.0])
        assert count == 2
