"""Tests for the GPU-accelerated encoder (GPUEncoder).

On a machine without CuPy these exercise the NumPy fallback path; with
CuPy installed the very same assertions validate the fused CUDA kernel.
The numerical reference is a line-for-line port of the original CPU
``Encoder.get_joint_prob``.
"""

import os

import numpy as np
import pytest

from realtime_decoder_gpu import encoder_process
from realtime_decoder_gpu.encoder_process import GPUEncoder
from realtime_decoder_gpu.position import PositionBinStruct

from .conftest import make_encoder_config
from .reference import reference_joint_prob


def _make_encoder(**kwargs):
    num_bins = kwargs.pop("num_bins", 20)
    mark_dim = kwargs.pop("mark_dim", 4)
    cfg = make_encoder_config(num_bins=num_bins, mark_dim=mark_dim, **kwargs)
    pbs = PositionBinStruct(0, num_bins, num_bins)
    return GPUEncoder(cfg, trode=1, pos_bin_struct=pbs), cfg, pbs


def _train(encoder, n=80, seed=0, num_bins=20, mark_dim=4):
    """Drive marks + occupancy through the public API."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        pos = int(rng.integers(0, num_bins))
        encoder.update_position(pos, update_occupancy=True)
        encoder.add_new_mark(rng.normal(100.0, 25.0, size=mark_dim))
    return rng


class TestBasics:

    def test_empty_model_returns_none(self):
        enc, _, _ = _make_encoder()
        assert enc.get_joint_prob(np.array([100.0, 100.0, 100.0, 100.0])) is None

    def test_histogram_is_normalized(self):
        enc, cfg, pbs = _make_encoder()
        _train(enc)
        jp = enc.get_joint_prob(np.array([100.0, 95.0, 105.0, 100.0]))
        assert jp is not None
        # with pos_bin_delta == 1 the histogram integrates to 1
        assert np.isclose(np.sum(jp.hist), 1.0, atol=1e-6)
        assert np.all(jp.hist >= 0)
        assert len(jp.hist) == cfg["encoder"]["position"]["num_bins"]

    def test_add_new_mark_increments_below_bufsize(self):
        enc, _, _ = _make_encoder()
        assert enc._mark_idx == 0
        enc.update_position(5, update_occupancy=True)
        enc.add_new_mark(np.array([1.0, 2.0, 3.0, 4.0]))
        assert enc._mark_idx == 1
        assert np.allclose(enc._marks_host[0], [1.0, 2.0, 3.0, 4.0])
        assert enc._positions_host[0] == 5

    def test_occupancy_increments_correct_bin(self):
        enc, _, _ = _make_encoder()
        enc.update_position(7, update_occupancy=True)
        enc.update_position(7, update_occupancy=True)
        assert enc._occupancy_host[7] == 2

    def test_occupancy_not_updated_when_flag_false(self):
        enc, _, _ = _make_encoder()
        enc.update_position(7, update_occupancy=False)
        assert enc._occupancy_host[7] == 0
        assert enc._position == 7


class TestParityWithReference:

    @pytest.mark.parametrize("seed", [0, 1, 7, 42])
    def test_unfiltered_matches_reference(self, seed):
        num_bins, mark_dim = 20, 4
        enc, cfg, pbs = _make_encoder(num_bins=num_bins, mark_dim=mark_dim)
        _train(enc, n=120, seed=seed, num_bins=num_bins, mark_dim=mark_dim)

        query = np.array([110.0, 90.0, 100.0, 95.0])
        jp = enc.get_joint_prob(query)
        assert jp is not None

        n = min(enc._mark_idx, enc._marks_host.shape[0])
        ref_hist, ref_nearby = reference_joint_prob(
            enc._marks_host[:n], enc._positions_host[:n],
            enc._occupancy_host, query, enc._k1, enc._k2,
            pbs.pos_bin_edges, pbs.pos_bin_delta,
        )
        assert np.allclose(jp.hist, ref_hist, atol=1e-9, rtol=1e-7)
        assert jp.nearby_spikes == ref_nearby

    def test_filtered_matches_reference(self):
        num_bins, mark_dim = 20, 4
        enc, cfg, pbs = _make_encoder(
            num_bins=num_bins, mark_dim=mark_dim,
            use_filter=True, kernel_std=20.0, n_std=3, n_marks_min=1,
        )
        _train(enc, n=150, seed=3, num_bins=num_bins, mark_dim=mark_dim)

        query = np.array([100.0, 100.0, 100.0, 100.0])
        jp = enc.get_joint_prob(query)

        n = min(enc._mark_idx, enc._marks_host.shape[0])
        ref_hist, ref_nearby = reference_joint_prob(
            enc._marks_host[:n], enc._positions_host[:n],
            enc._occupancy_host, query, enc._k1, enc._k2,
            pbs.pos_bin_edges, pbs.pos_bin_delta,
            use_filter=True, std=20.0, n_std=3, n_marks_min=1,
        )

        if ref_hist is None:
            assert jp is None
        else:
            assert jp is not None
            assert np.allclose(jp.hist, ref_hist, atol=1e-9, rtol=1e-7)


class TestFilter:

    def test_returns_none_when_too_few_nearby(self):
        # tiny kernel + tight cube + high minimum => filter rejects
        enc, _, _ = _make_encoder(
            use_filter=True, kernel_std=0.5, n_std=1, n_marks_min=1000,
        )
        _train(enc, n=50)
        # query far from any trained mark
        jp = enc.get_joint_prob(np.array([1e6, 1e6, 1e6, 1e6]))
        assert jp is None


class TestSaveLoad:

    def test_save_and_reload_round_trip(self, tmp_path):
        num_bins, mark_dim = 20, 4
        enc, cfg, pbs = _make_encoder(num_bins=num_bins, mark_dim=mark_dim,
                                      output_dir=str(tmp_path))
        _train(enc, n=60, seed=9, num_bins=num_bins, mark_dim=mark_dim)
        enc.save()

        expected = tmp_path / "test_trode_1.encoder.npz"
        assert expected.exists()

        # build a preloaded encoder pointing at the same dir
        cfg2 = make_encoder_config(num_bins=num_bins, mark_dim=mark_dim,
                                   output_dir=str(tmp_path))
        cfg2["preloaded_model"] = True
        enc2 = GPUEncoder(cfg2, trode=1, pos_bin_struct=pbs)

        assert enc2._mark_idx == enc._mark_idx
        assert np.allclose(enc2._marks_host, enc._marks_host)
        assert np.allclose(enc2._positions_host, enc._positions_host)
        np.testing.assert_array_equal(
            np.nan_to_num(enc2._occupancy_host),
            np.nan_to_num(enc._occupancy_host),
        )

    def test_reloaded_model_reproduces_histogram(self, tmp_path):
        num_bins, mark_dim = 20, 4
        enc, cfg, pbs = _make_encoder(num_bins=num_bins, mark_dim=mark_dim,
                                      output_dir=str(tmp_path))
        _train(enc, n=60, seed=11, num_bins=num_bins, mark_dim=mark_dim)
        query = np.array([100.0, 100.0, 100.0, 100.0])
        jp1 = enc.get_joint_prob(query)
        enc.save()

        cfg2 = make_encoder_config(num_bins=num_bins, mark_dim=mark_dim,
                                   output_dir=str(tmp_path))
        cfg2["preloaded_model"] = True
        enc2 = GPUEncoder(cfg2, trode=1, pos_bin_struct=pbs)
        jp2 = enc2.get_joint_prob(query)

        assert np.allclose(jp1.hist, jp2.hist, atol=1e-9)


@pytest.mark.skipif(
    not encoder_process._CUPY_AVAILABLE, reason="GPU path requires CuPy"
)
class TestGPUMatchesCPUReference:
    """When CuPy is present, the fused kernel must match the CPU reference."""

    def test_gpu_kernel_matches_reference(self):
        num_bins, mark_dim = 20, 4
        enc, cfg, pbs = _make_encoder(num_bins=num_bins, mark_dim=mark_dim)
        _train(enc, n=120, seed=5, num_bins=num_bins, mark_dim=mark_dim)

        # choose a query that lands marks safely inside bins (positions are
        # integers placed at bin centers -> no bin-edge ambiguity)
        query = np.array([100.0, 100.0, 100.0, 100.0])
        jp = enc.get_joint_prob(query)

        n = min(enc._mark_idx, enc._marks_host.shape[0])
        ref_hist, _ = reference_joint_prob(
            enc._marks_host[:n], enc._positions_host[:n],
            enc._occupancy_host, query, enc._k1, enc._k2,
            pbs.pos_bin_edges, pbs.pos_bin_delta,
        )
        assert np.allclose(jp.hist, ref_hist, atol=1e-6, rtol=1e-5)
