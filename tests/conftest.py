"""Shared pytest fixtures and import shims for the realtime_decoder_gpu suite.

The encoder/decoder modules import ``mpi4py`` at module load time, but the
compute classes under test (``GPUEncoder``, ``GPUClusterlessDecoder``) never
actually touch MPI.  To keep the suite runnable on machines without an MPI
runtime (and without a GPU), we install a tiny fake ``mpi4py`` into
``sys.modules`` *before* the package is imported.

When CuPy is available the same tests automatically exercise the real GPU
code paths; when it is absent they exercise the NumPy fallback.  Either way
the numerical reference assertions are identical.
"""

import sys
import types

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fake mpi4py — installed at collection time, before any package import
# ---------------------------------------------------------------------------

def _install_fake_mpi4py():
    if "mpi4py" in sys.modules:
        return

    mpi4py = types.ModuleType("mpi4py")
    MPI = types.ModuleType("mpi4py.MPI")

    class _Comm:
        pass

    class _Status:
        pass

    MPI.Comm = _Comm
    MPI.Status = _Status
    MPI.ANY_SOURCE = -2
    MPI.ANY_TAG = -1

    mpi4py.MPI = MPI
    sys.modules["mpi4py"] = mpi4py
    sys.modules["mpi4py.MPI"] = MPI


_install_fake_mpi4py()


# ---------------------------------------------------------------------------
# CuPy availability helper (re-exported for skip markers)
# ---------------------------------------------------------------------------

try:
    import cupy  # noqa: F401
    CUPY_AVAILABLE = True
except Exception:
    CUPY_AVAILABLE = False

requires_cupy = pytest.mark.skipif(
    not CUPY_AVAILABLE, reason="CuPy not installed; GPU-only test"
)


# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------

def make_encoder_config(
    *,
    num_bins=20,
    mark_dim=4,
    bufsize=1000,
    kernel_std=20.0,
    use_filter=False,
    n_std=3,
    n_marks_min=1,
    arm_coords=None,
    use_channel_dist_from_max_amp=2,
    output_dir="/tmp",
):
    """Build a minimal config dict that ``GPUEncoder`` understands."""
    if arm_coords is None:
        # one contiguous arm spanning every bin → no NaN gaps
        arm_coords = [[0, num_bins - 1]]

    return {
        "preloaded_model": False,
        "frozen_model": False,
        "encoder": {
            "bufsize": bufsize,
            "mark_dim": mark_dim,
            "spk_amp": 0,
            "vel_thresh": 0.0,
            "num_pos_points": 1000,
            "use_channel_dist_from_max_amp": use_channel_dist_from_max_amp,
            "mark_kernel": {
                "std": kernel_std,
                "use_filter": use_filter,
                "n_std": n_std,
                "n_marks_min": n_marks_min,
            },
            "position": {
                "lower": 0,
                "upper": num_bins,
                "num_bins": num_bins,
                "arm_coords": arm_coords,
                "arm_ids": [0],
            },
        },
        "cred_interval": {"val": 0.5, "max_num": 10},
        "display": {"encoder": {"occupancy": 100000}},
        "files": {
            "output_dir": output_dir,
            "prefix": "test",
            "timing_postfix": "timing",
            "saved_model_dir": output_dir,
            "saved_model_prefix": "test",
        },
    }


def make_decoder_config(
    *,
    algorithm="clusterless_decoder",
    num_bins=20,
    state_labels=None,
    arm_coords=None,
    transmat_bias=0.01,
    tbin_samples=150,
    spikes_rate=30000,
    rank=0,
    trodes=None,
    output_dir="/tmp",
):
    """Build a minimal config dict that ``GPUClusterlessDecoder`` understands."""
    if arm_coords is None:
        arm_coords = [[0, num_bins - 1]]
    if trodes is None:
        trodes = [1, 2]

    if state_labels is None:
        if algorithm == "clusterless_classifier":
            state_labels = ["continuous", "fragmented"]
        else:
            state_labels = ["state"]

    cfg = {
        "preloaded_model": False,
        "frozen_model": False,
        "algorithm": algorithm,
        "decoder_assignment": {rank: trodes},
        "sampling_rate": {"spikes": spikes_rate},
        "decoder": {
            "time_bin": {"samples": tbin_samples},
            "occupancy": 100000,
        },
        "display": {"decoder": {"occupancy": 100000}},
        "encoder": {
            "position": {
                "lower": 0,
                "upper": num_bins,
                "num_bins": num_bins,
                "arm_coords": arm_coords,
                "arm_ids": [0],
            },
        },
        "files": {
            "output_dir": output_dir,
            "prefix": "test",
            "timing_postfix": "timing",
            "saved_model_dir": output_dir,
            "saved_model_prefix": "test",
        },
    }

    if algorithm == "clusterless_decoder":
        cfg["clusterless_decoder"] = {
            "state_labels": state_labels,
            "transmat_bias": transmat_bias,
        }
    else:
        n = len(state_labels)
        cfg["clusterless_classifier"] = {
            "state_labels": state_labels,
            "discrete_transition": {
                "type": ["strong_diagonal"],
                "diagonal": 0.98,
            },
            "continuous_transition": {
                "type": [["random_walk"] * n for _ in range(n)],
                "cm_per_bin": 5.0,
                "gaussian_std": 10.0,
            },
        }

    return cfg


@pytest.fixture
def encoder_config():
    return make_encoder_config()


@pytest.fixture
def decoder_config():
    return make_decoder_config()
