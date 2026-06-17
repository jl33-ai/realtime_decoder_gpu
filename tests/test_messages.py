"""Tests for realtime_decoder_gpu.messages dtype construction."""

import numpy as np
import pytest

from realtime_decoder_gpu import messages
from .conftest import make_decoder_config


def test_spike_pos_joint_prob_dtype():
    cfg = {"encoder": {"position": {"num_bins": 32}}}
    dt = messages.get_dtype("SpikePosJointProb", config=cfg)
    assert dt["hist"].shape == (32,)
    assert "timestamp" in dt.names
    assert "elec_grp_id" in dt.names


def test_posterior_dtype_shapes():
    cfg = make_decoder_config(
        algorithm="clusterless_classifier", num_bins=25,
        state_labels=["a", "b", "c"],
    )
    cfg["decoder"]["cred_int_bufsize"] = 7
    dt = messages.get_dtype("Posterior", config=cfg)
    assert dt["posterior"].shape == (3, 25)
    assert dt["likelihood"].shape == (25,)
    assert dt["enc_cred_intervals"].shape == (7,)
    assert dt["enc_argmaxes"].shape == (7,)


def test_velocity_position_dtype():
    dt = messages.get_dtype("VelocityPosition")
    for field in ("rank", "timestamp", "raw_x", "raw_y", "velocity", "mapped_pos"):
        assert field in dt.names


def test_dropped_spikes_dtype():
    dt = messages.get_dtype("DroppedSpikes")
    assert "rank" in dt.names and "pct" in dt.names


def test_ripples_dtype():
    dt = messages.get_dtype("Ripples")
    assert "ripple_type" in dt.names
    assert "datapoint_zscore" in dt.names


def test_unknown_message_type_raises():
    with pytest.raises(ValueError):
        messages.get_dtype("NotARealMessage")


def test_mpi_message_tags_unique():
    tags = list(messages.MPIMessageTag)
    values = [int(t) for t in tags]
    assert len(values) == len(set(values))
