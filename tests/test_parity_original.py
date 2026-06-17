"""End-to-end equivalence tests against the original CPU realtime_decoder.

If the original repository is importable (it lives next to this one at
``../realtime_decoder``), drive the original ``Encoder`` and the GPU port's
``GPUEncoder`` with identical inputs and assert their outputs match.  This is
the strongest correctness guarantee: it pins the GPU port to the reference
implementation it was derived from.

Skipped automatically when the original package cannot be imported.
"""

import importlib
import os
import sys

import numpy as np
import pytest

from realtime_decoder_gpu.encoder_process import GPUEncoder
from realtime_decoder_gpu.position import PositionBinStruct

from .conftest import make_encoder_config


def _load_original():
    """Try to import the original realtime_decoder.encoder_process.Encoder."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "..", "realtime_decoder"),
        "/Users/justinlee/repos/realtime_decoder",
    ]
    for path in candidates:
        path = os.path.abspath(path)
        init = os.path.join(path, "realtime_decoder", "__init__.py")
        if os.path.exists(init):
            if path not in sys.path:
                sys.path.insert(0, path)
            try:
                mod = importlib.import_module("realtime_decoder.encoder_process")
                return mod.Encoder
            except Exception:
                return None
    return None


OriginalEncoder = _load_original()

requires_original = pytest.mark.skipif(
    OriginalEncoder is None,
    reason="original realtime_decoder package not importable",
)


@requires_original
class TestEncoderParityWithOriginal:

    def _drive_both(self, *, use_filter, seed, num_bins=20, mark_dim=4, n=120):
        cfg = make_encoder_config(
            num_bins=num_bins, mark_dim=mark_dim, use_filter=use_filter,
            kernel_std=20.0, n_std=3, n_marks_min=1,
        )
        pbs_gpu = PositionBinStruct(0, num_bins, num_bins)
        pbs_orig = PositionBinStruct(0, num_bins, num_bins)

        gpu = GPUEncoder(cfg, trode=1, pos_bin_struct=pbs_gpu)
        orig = OriginalEncoder(cfg, trode=1, pos_bin_struct=pbs_orig)

        rng = np.random.default_rng(seed)
        for _ in range(n):
            pos = int(rng.integers(0, num_bins))
            mark = rng.normal(100.0, 25.0, size=mark_dim)
            gpu.update_position(pos, update_occupancy=True)
            orig.update_position(pos, update_occupancy=True)
            gpu.add_new_mark(mark)
            orig.add_new_mark(mark)
        return gpu, orig

    @pytest.mark.parametrize("seed", [0, 1, 42])
    def test_unfiltered_histograms_match(self, seed):
        gpu, orig = self._drive_both(use_filter=False, seed=seed)
        query = np.array([105.0, 95.0, 100.0, 110.0])
        jp_gpu = gpu.get_joint_prob(query)
        jp_orig = orig.get_joint_prob(query)
        assert jp_gpu is not None and jp_orig is not None
        assert np.allclose(jp_gpu.hist, jp_orig.hist, atol=1e-9, rtol=1e-7)

    def test_filtered_histograms_match(self):
        gpu, orig = self._drive_both(use_filter=True, seed=5)
        query = np.array([100.0, 100.0, 100.0, 100.0])
        jp_gpu = gpu.get_joint_prob(query)
        jp_orig = orig.get_joint_prob(query)

        if jp_orig is None:
            assert jp_gpu is None
        else:
            assert jp_gpu is not None
            assert np.allclose(jp_gpu.hist, jp_orig.hist, atol=1e-9, rtol=1e-7)
            assert jp_gpu.nearby_spikes == jp_orig.nearby_spikes

    def test_empty_model_both_return_none(self):
        gpu, orig = self._drive_both(use_filter=False, seed=0, n=0)
        q = np.array([100.0, 100.0, 100.0, 100.0])
        assert gpu.get_joint_prob(q) is None
        assert orig.get_joint_prob(q) is None
