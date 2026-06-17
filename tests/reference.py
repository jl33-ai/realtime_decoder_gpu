"""Pure-NumPy reference implementations of the decoder math.

These deliberately mirror the *original* (CPU) ``realtime_decoder``
algorithms line-for-line.  The GPU port must agree with them to floating
tolerance regardless of whether it ran on the GPU or the NumPy fallback.
"""

import numpy as np


def to_cpu(arr):
    """Return a NumPy view of an array that may live on the GPU."""
    try:
        import cupy as cp
        if isinstance(arr, cp.ndarray):
            return cp.asnumpy(arr)
    except Exception:
        pass
    return np.asarray(arr)


def reference_joint_prob(
    marks, positions, occupancy, query, k1, k2,
    pos_bin_edges, pos_bin_delta,
    *, use_filter=False, std=1.0, n_std=3, n_marks_min=1,
):
    """Mirror of ``Encoder.get_joint_prob`` from the original codebase."""
    n = marks.shape[0]
    in_range = np.ones(n, dtype=bool)

    if use_filter:
        for ii in range(marks.shape[1]):
            in_range = np.logical_and(
                np.logical_and(
                    marks[:, ii] > query[ii] - n_std * std,
                    marks[:, ii] < query[ii] + n_std * std,
                ),
                in_range,
            )
        if np.sum(in_range) < n_marks_min:
            return None, int(np.sum(in_range))

    sq_dist = np.sum(np.square(marks - query), axis=1)
    weights = k1 * np.exp(sq_dist * k2)

    hist, _ = np.histogram(positions, bins=pos_bin_edges, weights=weights)
    hist = hist.astype(np.float64)
    hist += 1e-7
    hist /= (occupancy / np.nansum(occupancy))
    hist[~np.isfinite(hist)] = 0.0
    hist /= np.sum(hist) * pos_bin_delta

    return hist, int(np.sum(in_range))


def reference_likelihood(occupancy, firing_rate_after, dt, spike_hists):
    """Mirror of the likelihood section of ``compute_posterior``.

    ``firing_rate_after`` is the per-electrode firing rate dict *after*
    the in-bin spikes have been added.  ``spike_hists`` is a list of the
    per-spike mark histograms (one (num_bins,) array each).
    """
    lk = np.ones_like(occupancy, dtype=np.float64)
    norm_occ = occupancy / np.nansum(occupancy)

    for fr in firing_rate_after.values():
        norm_fr = fr / fr.sum()
        lk_no_spike = np.exp(-dt * norm_fr / norm_occ)
        lk = lk * lk_no_spike
        lk = lk / np.nansum(lk)
        lk[~np.isfinite(lk)] = 0.0

    for hist in spike_hists:
        lk = lk * hist
        lk = lk / lk.sum()

    return lk


def reference_posterior_decoder(prev_post, likelihood, transmat):
    """Mirror of the ``clusterless_decoder`` posterior update."""
    post = likelihood[None, :] * (prev_post @ transmat)
    return post / np.nansum(post)


def reference_posterior_classifier(prev_post, likelihood, discrete, continuous):
    """Explicit nested-loop mirror of the ``clusterless_classifier`` update."""
    num_states, num_bins = prev_post.shape
    prior = np.zeros((num_states, num_bins))
    for k in range(num_states):
        for k1 in range(num_states):
            prior[k] += (
                discrete[k1, k] * prev_post[k1] @ continuous[k1, k]
            )
    post = prior * likelihood
    return post / np.nansum(post)
