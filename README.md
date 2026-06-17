# realtime_decoder_gpu

GPU-accelerated port of [`realtime_decoder`](https://github.com/jl33-ai/realtime_decoder),
a real-time clusterless Bayesian position decoder for closed-loop
neuroscience experiments.

The package is a drop-in replacement: the MPI process structure, message
formats, binary-record layout, and config files are unchanged. Only the two
computational bottlenecks were rewritten to run on the GPU via
[CuPy](https://cupy.dev/), with a transparent NumPy fallback when CuPy is not
installed.

## What runs on the GPU

### Encoder — `GPUEncoder` (`encoder_process.py`)
- The marks buffer, positions, and occupancy live on the device.
- A single fused CUDA kernel (`kde_weighted_hist` / `kde_weighted_hist_filtered`,
  compiled with `cp.RawModule`) computes the mark-space Gaussian KDE **and** the
  weighted position histogram in one pass, using `atomicAdd` per bin — no
  intermediate distance/weight arrays.
- Only the final `num_bins`-length histogram is copied back to the host for MPI
  transmission.

### Decoder — `GPUClusterlessDecoder` (`decoder_process.py`)
- Transition matrix, posterior, likelihood, occupancy, and per-electrode firing
  rates stay on the device across time bins.
- The `clusterless_classifier` state update is expressed as a single `einsum`
  (`'ab,am,abmn->bn'`) in place of the original nested Python loops over states.
- Only the `(num_states × num_bins)` posterior and `num_bins` likelihood are
  copied back to the host per time bin.

If `import cupy` fails the modules log a warning and fall back to NumPy, so the
code is runnable (and testable) on any machine.

## Installation

```bash
pip install -e .            # CPU fallback (numpy, scipy, mpi4py, ghostipy)
pip install -e ".[gpu]"     # adds cupy-cuda12x — match your CUDA version
```

## Tests

The suite lives in [`tests/`](tests/) and runs without a GPU or an MPI runtime
(a minimal `mpi4py` stub is installed in `conftest.py`; the compute classes
never touch MPI).

```bash
pip install pytest
python -m pytest
```

What's covered:

| File | Focus |
|------|-------|
| `test_utils.py` | normalization, no-animal-boundary fill, online mean/variance |
| `test_transitions.py` | sungod / random-walk / uniform / identity / strong-diagonal matrices |
| `test_position.py` | position binning, kinematics/FIR smoothing, Trodes position mapping |
| `test_messages.py` | MPI message dtype shapes |
| `test_encoder_gpu.py` | KDE histogram, mark filtering, occupancy, save/load, **parity vs. a NumPy reference** |
| `test_decoder_gpu.py` | likelihood + posterior for both algorithms, **parity vs. reference**, einsum regression guard |
| `test_parity_original.py` | **end-to-end equivalence** vs. the original `realtime_decoder` (auto-skipped if it isn't importable) |

The parity tests pin the GPU port to the reference math: the same numerical
assertions validate the NumPy fallback here and the fused CUDA kernel / on-device
`einsum` when CuPy is present (those GPU-only checks are skipped without a GPU).
