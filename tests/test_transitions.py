"""Tests for realtime_decoder_gpu.transitions."""

import numpy as np
import pytest

from realtime_decoder_gpu import transitions


class TestSungodTransitionMatrix:

    def test_shape_and_rows_sum_to_one(self):
        n = 20
        pos_bins = np.arange(n)
        arm_coords = np.array([[0, n - 1]])  # full coverage
        tm = transitions.sungod_transition_matrix(pos_bins, arm_coords, bias=0.01)

        assert tm.shape == (n, n)
        assert np.allclose(tm.sum(axis=1), 1.0)

    def test_no_nan_and_nonnegative(self):
        n = 15
        pos_bins = np.arange(n)
        arm_coords = np.array([[0, 4], [6, 10], [12, 14]])
        tm = transitions.sungod_transition_matrix(pos_bins, arm_coords, bias=0.01)

        assert not np.any(np.isnan(tm))
        assert np.all(tm >= 0)

    def test_gap_columns_are_zero(self):
        n = 15
        pos_bins = np.arange(n)
        arm_coords = np.array([[0, 4], [6, 10], [12, 14]])
        tm = transitions.sungod_transition_matrix(pos_bins, arm_coords, bias=0.01)
        # bin 5 and 11 are gaps -> no probability mass into them
        assert np.allclose(tm[:, 5], 0.0)
        assert np.allclose(tm[:, 11], 0.0)


class TestRandomWalk:

    def test_rows_sum_to_one_full_arm(self):
        # single arm, every bin valid
        arm_coords = np.array([[0, 19]])
        tm = transitions.random_walk(arm_coords, cm_per_bin=5.0, sigma=10.0)
        assert tm.shape == (20, 20)
        assert np.allclose(tm.sum(axis=1), 1.0)

    def test_peak_on_diagonal(self):
        # the gaussian random walk should peak at staying in place
        arm_coords = np.array([[0, 19]])
        tm = transitions.random_walk(arm_coords, cm_per_bin=5.0, sigma=10.0)
        for i in range(20):
            assert np.argmax(tm[i]) == i

    def test_symmetric_decay(self):
        arm_coords = np.array([[0, 19]])
        tm = transitions.random_walk(arm_coords, cm_per_bin=5.0, sigma=10.0)
        # within the arm interior, neighbours are symmetric around the diagonal
        i = 10
        assert np.isclose(tm[i, i - 1], tm[i, i + 1], rtol=1e-6)


class TestUniform:

    def test_uniform_full_coverage(self):
        arm_coords = np.array([[0, 9]])
        tm = transitions.uniform(arm_coords, cm_per_bin=5.0, sigma=10.0)
        assert tm.shape == (10, 10)
        assert np.allclose(tm, 1.0 / 10)

    def test_gap_bins_zeroed(self):
        arm_coords = np.array([[0, 3], [6, 9]])
        tm = transitions.uniform(arm_coords, cm_per_bin=5.0, sigma=10.0)
        # bins 4,5 are interior gaps
        assert np.allclose(tm[4], 0.0)
        assert np.allclose(tm[:, 5], 0.0)
        # valid rows still sum to one
        assert np.isclose(tm[0].sum(), 1.0)


class TestIdentity:

    def test_is_identity_for_full_coverage(self):
        arm_coords = np.array([[0, 9]])
        tm = transitions.identity(arm_coords, cm_per_bin=5.0, sigma=10.0)
        assert np.allclose(tm, np.identity(10))

    def test_gap_rows_zeroed(self):
        arm_coords = np.array([[0, 3], [6, 9]])
        tm = transitions.identity(arm_coords, cm_per_bin=5.0, sigma=10.0)
        assert np.allclose(tm[4], 0.0)
        assert np.allclose(tm[5], 0.0)
        assert tm[0, 0] == 1.0


class TestStrongDiagonalDiscrete:

    def test_structure(self):
        n = 3
        diag = 0.98
        tm = transitions.strong_diagonal_discrete(n, diag)
        assert tm.shape == (n, n)
        assert np.allclose(np.diag(tm), diag)
        off = (1 - diag) / (n - 1)
        assert np.isclose(tm[0, 1], off)
        assert np.isclose(tm[1, 0], off)

    def test_rows_sum_to_one(self):
        for n in (2, 3, 5):
            tm = transitions.strong_diagonal_discrete(n, 0.9)
            assert np.allclose(tm.sum(axis=1), 1.0)


def test_registries_expose_expected_keys():
    assert set(transitions.CONTINUOUS_TRANSITIONS) >= {
        "random_walk", "uniform", "identity"
    }
    assert "strong_diagonal" in transitions.DISCRETE_TRANSITIONS
