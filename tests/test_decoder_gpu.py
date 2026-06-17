"""Tests for the GPU-accelerated decoder (GPUClusterlessDecoder).

Validates both algorithms (``clusterless_decoder`` and
``clusterless_classifier``) against pure-NumPy reference implementations
that mirror the original CPU code.  The classifier parity test is the
regression guard for the einsum that replaced the original nested state
loops.
"""

import numpy as np
import pytest

from realtime_decoder_gpu import decoder_process
from realtime_decoder_gpu.decoder_process import GPUClusterlessDecoder
from realtime_decoder_gpu.position import PositionBinStruct

from .conftest import make_decoder_config
from .reference import (
    to_cpu,
    reference_likelihood,
    reference_posterior_decoder,
    reference_posterior_classifier,
)


NUM_BINS = 20
TRODES = [1, 2]


def _make_decoder(algorithm="clusterless_decoder", **kwargs):
    cfg = make_decoder_config(
        algorithm=algorithm, num_bins=NUM_BINS, trodes=TRODES, **kwargs
    )
    pbs = PositionBinStruct(0, NUM_BINS, NUM_BINS)
    return GPUClusterlessDecoder(0, cfg, pbs), cfg, pbs


def _seed_occupancy(dec, seed=0, n=60):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        dec.update_position(int(rng.integers(0, NUM_BINS)), update_occupancy=True)
    return rng


def _make_spike_arr(rng, eg_pos_pairs):
    """Build a (k, num_bins+5) spike array with random mark histograms."""
    arr = np.zeros((len(eg_pos_pairs), NUM_BINS + 5))
    for i, (eg, pos) in enumerate(eg_pos_pairs):
        arr[i, 0] = 1000 + i          # timestamp
        arr[i, 1] = eg                # elec_grp_id
        arr[i, 2] = pos               # position
        arr[i, 3] = 1                 # cred_int
        arr[i, 4] = 0                 # used flag
        hist = rng.random(NUM_BINS) + 0.01
        arr[i, 5:] = hist / hist.sum()
    return arr


class TestConstruction:

    def test_decoder_initial_posterior_uniform_and_normalized(self):
        dec, cfg, _ = _make_decoder()
        post = to_cpu(dec._posterior_gpu)
        assert post.shape == (1, NUM_BINS)
        assert np.isclose(np.nansum(post), 1.0)

    def test_classifier_initial_posterior_shape(self):
        dec, cfg, _ = _make_decoder(
            algorithm="clusterless_classifier",
            state_labels=["continuous", "fragmented"],
        )
        post = to_cpu(dec._posterior_gpu)
        assert post.shape == (2, NUM_BINS)
        assert np.isclose(np.nansum(post), 1.0)

    def test_add_observation_raises(self):
        dec, _, _ = _make_decoder()
        with pytest.raises(ValueError):
            dec.add_observation()

    def test_firing_rate_initialised_per_trode(self):
        dec, _, _ = _make_decoder()
        assert set(dec._firing_rate.keys()) == set(TRODES)
        for fr in dec._firing_rate.values():
            assert fr.shape == (NUM_BINS,)


class TestPosteriorProperties:

    def test_posterior_normalized_with_spikes(self):
        dec, _, _ = _make_decoder()
        rng = _seed_occupancy(dec, seed=1)
        spikes = _make_spike_arr(rng, [(1, 5), (2, 8), (1, 12)])
        post, lk = dec.compute_posterior(spikes)
        assert np.isclose(np.nansum(post), 1.0)
        assert np.isclose(np.sum(lk), 1.0)
        assert post.shape == (1, NUM_BINS)

    def test_no_spike_case_returns_valid_posterior(self):
        dec, _, _ = _make_decoder()
        _seed_occupancy(dec, seed=2)
        empty = np.atleast_2d(np.zeros((0, NUM_BINS + 5)))
        post, lk = dec.compute_posterior(empty)
        assert np.isclose(np.nansum(post), 1.0)
        assert post.shape == (1, NUM_BINS)

    def test_firing_rate_updates_on_spike(self):
        dec, _, _ = _make_decoder()
        _seed_occupancy(dec, seed=3)
        before = dec._firing_rate[1][5]
        rng = np.random.default_rng(0)
        spikes = _make_spike_arr(rng, [(1, 5)])
        dec.compute_posterior(spikes)
        assert dec._firing_rate[1][5] == before + 1


class TestParityClusterlessDecoder:

    @pytest.mark.parametrize("seed", [0, 1, 5, 13])
    def test_matches_reference_with_spikes(self, seed):
        dec, cfg, pbs = _make_decoder()
        rng = _seed_occupancy(dec, seed=seed)

        # capture pre-call state
        prev = to_cpu(dec._posterior_gpu).copy()
        occ = dec._occupancy_host.copy()
        transmat = to_cpu(dec._transmat_gpu).copy()
        fr_before = {eg: fr.copy() for eg, fr in dec._firing_rate.items()}
        dt = dec._dt

        spikes = _make_spike_arr(rng, [(1, 4), (2, 9), (2, 15)])

        post, lk = dec.compute_posterior(spikes)

        # build reference: replicate the firing-rate increments
        fr_after = {eg: fr.copy() for eg, fr in fr_before.items()}
        spike_hists = []
        for row in spikes:
            eg = int(row[1])
            b = pbs.get_bin(row[2])
            fr_after[eg][b] += 1
            spike_hists.append(row[5:].copy())

        ref_lk = reference_likelihood(occ, fr_after, dt, spike_hists)
        ref_post = reference_posterior_decoder(prev, ref_lk, transmat)

        assert np.allclose(lk, ref_lk, atol=1e-10, rtol=1e-8)
        assert np.allclose(post, ref_post, atol=1e-10, rtol=1e-8)

    def test_matches_reference_no_spikes(self):
        dec, cfg, pbs = _make_decoder()
        _seed_occupancy(dec, seed=4)

        prev = to_cpu(dec._posterior_gpu).copy()
        occ = dec._occupancy_host.copy()
        transmat = to_cpu(dec._transmat_gpu).copy()
        fr_before = {eg: fr.copy() for eg, fr in dec._firing_rate.items()}
        dt = dec._dt

        empty = np.atleast_2d(np.zeros((0, NUM_BINS + 5)))
        post, lk = dec.compute_posterior(empty)

        ref_lk = reference_likelihood(occ, fr_before, dt, [])
        ref_post = reference_posterior_decoder(prev, ref_lk, transmat)

        assert np.allclose(lk, ref_lk, atol=1e-10, rtol=1e-8)
        assert np.allclose(post, ref_post, atol=1e-10, rtol=1e-8)


class TestParityClusterlessClassifier:

    @pytest.mark.parametrize("seed", [0, 2, 6])
    def test_matches_nested_loop_reference(self, seed):
        dec, cfg, pbs = _make_decoder(
            algorithm="clusterless_classifier",
            state_labels=["continuous", "fragmented"],
        )
        rng = _seed_occupancy(dec, seed=seed)

        prev = to_cpu(dec._posterior_gpu).copy()
        occ = dec._occupancy_host.copy()
        D = to_cpu(dec._discrete_transition_gpu).copy()
        C = to_cpu(dec._continuous_transition_gpu).copy()
        fr_before = {eg: fr.copy() for eg, fr in dec._firing_rate.items()}
        dt = dec._dt

        spikes = _make_spike_arr(rng, [(1, 3), (2, 11)])
        post, lk = dec.compute_posterior(spikes)

        fr_after = {eg: fr.copy() for eg, fr in fr_before.items()}
        spike_hists = []
        for row in spikes:
            eg = int(row[1])
            b = pbs.get_bin(row[2])
            fr_after[eg][b] += 1
            spike_hists.append(row[5:].copy())

        ref_lk = reference_likelihood(occ, fr_after, dt, spike_hists)
        ref_post = reference_posterior_classifier(prev, ref_lk, D, C)

        assert post.shape == (2, NUM_BINS)
        assert np.allclose(lk, ref_lk, atol=1e-10, rtol=1e-8)
        assert np.allclose(post, ref_post, atol=1e-10, rtol=1e-8)


class TestEinsumRegression:
    """Direct guard for the classifier contraction with distinct S != B.

    The original buggy einsum ('ij,ijkl->ikl') silently required the
    number of bins to equal the number of states; this pins the correct
    contraction against an explicit loop for non-square dims.
    """

    def test_einsum_equals_explicit_loops(self):
        rng = np.random.default_rng(0)
        S, B = 3, 7
        D = rng.random((S, S))
        P = rng.random((S, B))
        C = rng.random((S, S, B, B))

        # explicit nested loops (the original semantics)
        prior_loop = np.zeros((S, B))
        for k in range(S):
            for k1 in range(S):
                prior_loop[k] += D[k1, k] * P[k1] @ C[k1, k]

        # vectorised form used in the decoder
        prior_einsum = np.einsum("ab,am,abmn->bn", D, P, C)

        assert np.allclose(prior_loop, prior_einsum, atol=1e-12)


class TestOccupancyAndSave:

    def test_update_position_increments_occupancy(self):
        dec, _, _ = _make_decoder()
        occ = dec.update_position(6, update_occupancy=True)
        assert occ[6] == 2.0  # occupancy initialised to ones, +1

    def test_save_occupancy_round_trip(self, tmp_path):
        dec, cfg, pbs = _make_decoder(output_dir=str(tmp_path))
        _seed_occupancy(dec, seed=7)
        dec.save_occupancy()
        expected = tmp_path / "test_decoder_rank_0.occupancy.npz"
        assert expected.exists()

        cfg2 = make_decoder_config(
            num_bins=NUM_BINS, trodes=TRODES, output_dir=str(tmp_path)
        )
        cfg2["preloaded_model"] = True
        dec2 = GPUClusterlessDecoder(0, cfg2, PositionBinStruct(0, NUM_BINS, NUM_BINS))
        np.testing.assert_array_equal(
            np.nan_to_num(dec2._occupancy_host),
            np.nan_to_num(dec._occupancy_host),
        )


@pytest.mark.skipif(
    not decoder_process._CUPY_AVAILABLE, reason="GPU path requires CuPy"
)
class TestGPUMatchesReference:
    """When CuPy is present, the on-device math must match the CPU reference."""

    def test_classifier_gpu_matches_reference(self):
        dec, cfg, pbs = _make_decoder(
            algorithm="clusterless_classifier",
            state_labels=["continuous", "fragmented"],
        )
        rng = _seed_occupancy(dec, seed=8)

        prev = to_cpu(dec._posterior_gpu).copy()
        occ = dec._occupancy_host.copy()
        D = to_cpu(dec._discrete_transition_gpu).copy()
        C = to_cpu(dec._continuous_transition_gpu).copy()
        fr_before = {eg: fr.copy() for eg, fr in dec._firing_rate.items()}
        dt = dec._dt

        spikes = _make_spike_arr(rng, [(1, 3), (2, 11)])
        post, lk = dec.compute_posterior(spikes)

        fr_after = {eg: fr.copy() for eg, fr in fr_before.items()}
        spike_hists = []
        for row in spikes:
            eg = int(row[1])
            b = pbs.get_bin(row[2])
            fr_after[eg][b] += 1
            spike_hists.append(row[5:].copy())

        ref_lk = reference_likelihood(occ, fr_after, dt, spike_hists)
        ref_post = reference_posterior_classifier(prev, ref_lk, D, C)

        assert np.allclose(post, ref_post, atol=1e-6, rtol=1e-5)
