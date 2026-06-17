"""Tests for realtime_decoder_gpu.position."""

import types

import numpy as np
import pytest

from realtime_decoder_gpu import position


class TestPositionBinStruct:

    def test_edges_centers_delta(self):
        pbs = position.PositionBinStruct(0, 10, 10)
        assert len(pbs.pos_bin_edges) == 11
        assert len(pbs.pos_bin_centers) == 10
        assert np.isclose(pbs.pos_bin_delta, 1.0)
        assert np.isclose(pbs.pos_bin_centers[0], 0.5)

    def test_get_bin_basic(self):
        pbs = position.PositionBinStruct(0, 10, 10)
        assert pbs.get_bin(0.0) == 0
        assert pbs.get_bin(0.5) == 0
        assert pbs.get_bin(1.0) == 1
        assert pbs.get_bin(9.9) == 9

    def test_get_bin_with_nonunit_delta(self):
        pbs = position.PositionBinStruct(0, 20, 10)  # delta = 2
        assert np.isclose(pbs.pos_bin_delta, 2.0)
        assert pbs.get_bin(0.0) == 0
        assert pbs.get_bin(3.0) == 1
        assert pbs.get_bin(19.0) == 9

    def test_get_bin_with_offset_lower_bound(self):
        pbs = position.PositionBinStruct(5, 15, 10)  # delta = 1, lower = 5
        assert pbs.get_bin(5.0) == 0
        assert pbs.get_bin(10.0) == 5


class TestKinematicsEstimator:

    def _make(self, filt=None):
        if filt is None:
            filt = [1.0]
        return position.KinematicsEstimator(
            scale_factor=1, dt=1.0,
            xfilter=filt, yfilter=filt, speedfilter=filt,
        )

    def test_first_datapoint_returns_zero_speed(self):
        ke = self._make()
        x, y, s = ke.compute_kinematics(3.0, 4.0)
        assert x == 3.0 and y == 4.0 and s == 0

    def test_speed_is_euclidean_over_dt(self):
        ke = self._make()
        ke.compute_kinematics(0.0, 0.0)  # seed
        x, y, s = ke.compute_kinematics(3.0, 4.0, smooth_x=True, smooth_y=True)
        # moved (3,4) in dt=1 -> speed 5
        assert np.isclose(s, 5.0)

    def test_no_smoothing_passes_position_through(self):
        ke = self._make()
        ke.compute_kinematics(0.0, 0.0)
        x, y, s = ke.compute_kinematics(2.0, 0.0)
        assert x == 2.0 and y == 0.0
        assert np.isclose(s, 2.0)

    def test_fir_smoothing_averages(self):
        # two-tap averaging filter
        ke = self._make(filt=[0.5, 0.5])
        ke.compute_kinematics(0.0, 0.0)
        # buffer seeded with the first smoothed value; feed a step input
        x1, _, _ = ke.compute_kinematics(10.0, 0.0, smooth_x=True)
        # smoothing should produce a value between old and new
        assert 0.0 <= x1 <= 10.0


class TestTrodesPositionMapper:

    def test_maps_segment_position_to_bin(self):
        # two arms, each 5 bins wide
        arm_ids = [0, 1]
        arm_coords = [[0, 4], [5, 9]]
        mapper = position.TrodesPositionMapper(arm_ids, arm_coords)

        # segment 0 -> arm 0 (bins 0..4)
        pt = types.SimpleNamespace(segment=0, position=0.0)
        assert mapper.map_position(pt) == 0

        pt = types.SimpleNamespace(segment=0, position=0.99)
        assert mapper.map_position(pt) == 4

        # segment 1 -> arm 1 (bins 5..9)
        pt = types.SimpleNamespace(segment=1, position=0.0)
        assert mapper.map_position(pt) == 5

    def test_last_bin_inclusive_upper_edge(self):
        arm_ids = [0]
        arm_coords = [[0, 4]]
        mapper = position.TrodesPositionMapper(arm_ids, arm_coords)
        pt = types.SimpleNamespace(segment=0, position=1.0)  # exactly upper edge
        assert mapper.map_position(pt) == 4

    def test_midpoint_maps_to_middle_bin(self):
        arm_ids = [0]
        arm_coords = [[0, 9]]  # 10 bins
        mapper = position.TrodesPositionMapper(arm_ids, arm_coords)
        pt = types.SimpleNamespace(segment=0, position=0.5)
        assert mapper.map_position(pt) == 5
