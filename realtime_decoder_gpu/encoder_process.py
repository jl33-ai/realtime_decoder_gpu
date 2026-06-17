import os
import glob
import time
import fcntl
import numpy as np

try:
    import cupy as cp
    _CUPY_AVAILABLE = True
except ImportError:
    _CUPY_AVAILABLE = False
    cp = np  # fallback so type annotations still work

from mpi4py import MPI
from typing import Sequence, List

from realtime_decoder_gpu import (
    base, utils, position, datatypes, messages, binary_record, taskstate
)

####################################################################################
# CUDA kernel for KDE + weighted histogram in a single pass
####################################################################################

_KDE_HIST_KERNEL = r"""
extern "C" __global__ void kde_weighted_hist(
    const double* __restrict__ marks,     // (N, D) row-major
    const double* __restrict__ query,     // (D,)
    const float*  __restrict__ positions, // (N,)
    double* __restrict__ hist,            // (B,) must be zero-initialised
    const double k1,
    const double k2,
    const double bin_lo,
    const double inv_bin_width,           // 1.0 / bin_width
    const int N,
    const int D,
    const int B
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const double* mi = marks + (long long)i * D;
    double sq = 0.0;
    for (int d = 0; d < D; d++) {
        double diff = mi[d] - query[d];
        sq += diff * diff;
    }
    double w = k1 * exp(sq * k2);

    int bin = (int)((positions[i] - bin_lo) * inv_bin_width);
    if (bin >= 0 && bin < B) {
        atomicAdd(&hist[bin], w);
    }
}

extern "C" __global__ void kde_weighted_hist_filtered(
    const double* __restrict__ marks,     // (N, D) row-major
    const double* __restrict__ query,     // (D,)
    const float*  __restrict__ positions, // (N,)
    const double* __restrict__ filt_lo,   // (D,)
    const double* __restrict__ filt_hi,   // (D,)
    double* __restrict__ hist,            // (B,) must be zero-initialised
    int*   __restrict__ nearby_count,     // scalar, must be zero-initialised
    const double k1,
    const double k2,
    const double bin_lo,
    const double inv_bin_width,
    const int N,
    const int D,
    const int B
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const double* mi = marks + (long long)i * D;

    for (int d = 0; d < D; d++) {
        if (mi[d] <= filt_lo[d] || mi[d] >= filt_hi[d]) return;
    }
    atomicAdd(nearby_count, 1);

    double sq = 0.0;
    for (int d = 0; d < D; d++) {
        double diff = mi[d] - query[d];
        sq += diff * diff;
    }
    double w = k1 * exp(sq * k2);

    int bin = (int)((positions[i] - bin_lo) * inv_bin_width);
    if (bin >= 0 && bin < B) {
        atomicAdd(&hist[bin], w);
    }
}
"""

_kde_module = None  # compiled lazily on first use


def _get_kde_module():
    global _kde_module
    if _kde_module is None and _CUPY_AVAILABLE:
        _kde_module = cp.RawModule(code=_KDE_HIST_KERNEL)
    return _kde_module


####################################################################################
# Data classes
####################################################################################

class EncoderJointProbEstimate(object):

    def __init__(self, nearby_spikes, weights, positions, hist):
        self.nearby_spikes = nearby_spikes
        self.weights = weights
        self.positions = positions
        self.hist = hist


####################################################################################
# Interfaces
####################################################################################

class EncoderMPISendInterface(base.StandardMPISendInterface):

    def __init__(self, comm, rank, config):
        super().__init__(comm, rank, config)

    def send_joint_prob(self, dest, msg):
        self.comm.Send(
            buf=msg.tobytes(),
            dest=dest,
            tag=messages.MPIMessageTag.SPIKE_DECODE_DATA
        )


####################################################################################
# GPU Encoder
####################################################################################

class GPUEncoder(base.LoggingClass):
    """GPU-accelerated encoding model using CuPy.

    The marks buffer and all KDE computation live on the GPU device.
    Only the final histogram (num_bins floats) is transferred back to
    the host for MPI transmission.
    """

    _BLOCK_SIZE = 256  # CUDA threads per block

    def __init__(self, config, trode, pos_bin_struct):
        super().__init__()
        self._config = config
        self._trode = trode
        self._pos_bin_struct = pos_bin_struct

        if not _CUPY_AVAILABLE:
            self.class_log.warning(
                "CuPy not available — falling back to CPU (NumPy) for encoder"
            )

        sigma = config['encoder']['mark_kernel']['std']
        self._k1 = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        self._k2 = -0.5 / (sigma ** 2)

        self._position = 0

        self._pos_bins = np.arange(config['encoder']['position']['num_bins'])
        self._arm_coords = np.array(config['encoder']['position']['arm_coords'])

        N = config['encoder']['bufsize']
        dim = config['encoder']['mark_dim']
        num_bins = config['encoder']['position']['num_bins']

        if config['preloaded_model']:
            self._load_model()
        else:
            # Host arrays (source of truth for save/load)
            self._marks_host = np.zeros((N, dim), dtype=np.float64)
            self._positions_host = np.zeros(N, dtype=np.float32)
            self._mark_idx = 0
            self._occupancy_host = np.zeros(num_bins, dtype=np.float64)
            self._occupancy_ct = 0
            self._temp_idx = 0

        # Allocate GPU buffers
        self._num_bins = num_bins
        self._bin_lo = float(pos_bin_struct.pos_bin_edges[0])
        self._bin_width = float(pos_bin_struct.pos_bin_delta)

        if _CUPY_AVAILABLE:
            self._marks_gpu = cp.asarray(self._marks_host)
            self._positions_gpu = cp.asarray(self._positions_host)
            self._occupancy_gpu = cp.asarray(self._occupancy_host)
            self._pos_bin_edges_gpu = cp.asarray(
                pos_bin_struct.pos_bin_edges, dtype=cp.float64
            )
            # Pre-allocate histogram and filter bounds buffers
            self._hist_gpu = cp.zeros(num_bins, dtype=cp.float64)
            self._nearby_count_gpu = cp.zeros(1, dtype=cp.int32)
        else:
            # Alias CPU arrays so the rest of the code is uniform
            self._marks_gpu = self._marks_host
            self._positions_gpu = self._positions_host
            self._occupancy_gpu = self._occupancy_host

        self._init_params()

    # ------------------------------------------------------------------
    # Model persistence
    # ------------------------------------------------------------------

    def _load_model(self):
        fname = os.path.join(
            self._config['files']['saved_model_dir'],
            f"{self._config['files']['saved_model_prefix']}*trode_{self._trode}.encoder.npz"
        )
        files = glob.glob(fname)

        if not files:
            raise ValueError("Could not load encoding model successfully!")
        if len(files) != 1:
            raise ValueError(
                f"Found multiple encoders in {self._config['files']['saved_model_dir']}. "
                "Make sure there is only one."
            )

        with np.load(files[0]) as f:
            self._marks_host = f['marks'].copy()
            self._positions_host = f['positions'].copy()
            self._mark_idx = int(f['mark_idx'][0])
            self._occupancy_host = f['occupancy'].copy()
            self._occupancy_ct = int(f['occupancy_ct'][0])

        self._temp_idx = 0
        self.class_log.info(f"Loaded encoding model from {files[0]}")

    def _init_params(self):
        self.p = {}
        self.p['mark_dim'] = self._config['encoder']['mark_dim']
        self.p['use_channel_dist_from_max_amp'] = self._config['encoder']['use_channel_dist_from_max_amp']
        self.p['use_filter'] = self._config['encoder']['mark_kernel']['use_filter']
        self.p['filter_std'] = self._config['encoder']['mark_kernel']['std']
        self.p['filter_n_std'] = self._config['encoder']['mark_kernel']['n_std']
        self.p['n_marks_min'] = self._config['encoder']['mark_kernel']['n_marks_min']
        self.p['num_occupancy_points'] = self._config['display']['encoder']['occupancy']

    # ------------------------------------------------------------------
    # Mark accumulation
    # ------------------------------------------------------------------

    def add_new_mark(self, mark):
        N = self._marks_host.shape[0]
        if self._mark_idx < N:
            idx = self._mark_idx % N
            self._marks_host[idx] = mark
            self._positions_host[idx] = self._position
            if _CUPY_AVAILABLE:
                self._marks_gpu[idx] = cp.asarray(mark)
                self._positions_gpu[idx] = float(self._position)
            self._mark_idx += 1
        else:
            if self._mark_idx % 2 == 0:
                idx = self._mark_idx % N
                self._marks_host[idx] = mark
                self._positions_host[idx] = self._position
                if _CUPY_AVAILABLE:
                    self._marks_gpu[idx] = cp.asarray(mark)
                    self._positions_gpu[idx] = float(self._position)
            self._mark_idx += 3

    # ------------------------------------------------------------------
    # GPU KDE — the hot path
    # ------------------------------------------------------------------

    def get_joint_prob(self, mark):
        """Estimate joint mark-position probability for an observed mark.

        All heavy arithmetic runs on the GPU; only the normalised
        histogram (num_bins floats) comes back to the host.
        """
        if self._mark_idx == 0:
            return None

        n = min(self._mark_idx, self._marks_gpu.shape[0])

        if _CUPY_AVAILABLE:
            return self._get_joint_prob_gpu(mark, n)
        else:
            return self._get_joint_prob_cpu(mark, n)

    def _get_joint_prob_gpu(self, mark, n):
        """CuPy + optional custom CUDA kernel implementation."""
        query_gpu = cp.asarray(mark, dtype=cp.float64)

        use_filter = self.p['use_filter']
        std = self.p['filter_std']
        n_std = self.p['filter_n_std']
        n_marks_min = self.p['n_marks_min']

        mod = _get_kde_module()

        marks_slice = self._marks_gpu[:n]          # (n, D) view
        positions_slice = self._positions_gpu[:n]  # (n,) view

        # Zero the output buffers
        self._hist_gpu.fill(0.0)
        self._nearby_count_gpu.fill(0)

        threads = self._BLOCK_SIZE
        blocks = (n + threads - 1) // threads
        D = int(marks_slice.shape[1])
        B = self._num_bins

        if use_filter:
            filt_lo_gpu = query_gpu - n_std * std
            filt_hi_gpu = query_gpu + n_std * std

            kernel = mod.get_function('kde_weighted_hist_filtered')
            kernel(
                (blocks,), (threads,),
                (
                    marks_slice,
                    query_gpu,
                    positions_slice,
                    filt_lo_gpu,
                    filt_hi_gpu,
                    self._hist_gpu,
                    self._nearby_count_gpu,
                    np.float64(self._k1),
                    np.float64(self._k2),
                    np.float64(self._bin_lo),
                    np.float64(1.0 / self._bin_width),
                    np.int32(n),
                    np.int32(D),
                    np.int32(B),
                )
            )
            nearby_spikes = int(self._nearby_count_gpu[0])
            if nearby_spikes < n_marks_min:
                return None
        else:
            kernel = mod.get_function('kde_weighted_hist')
            kernel(
                (blocks,), (threads,),
                (
                    marks_slice,
                    query_gpu,
                    positions_slice,
                    self._hist_gpu,
                    np.float64(self._k1),
                    np.float64(self._k2),
                    np.float64(self._bin_lo),
                    np.float64(1.0 / self._bin_width),
                    np.int32(n),
                    np.int32(D),
                    np.int32(B),
                )
            )
            nearby_spikes = n

        # Normalise on GPU
        hist = self._hist_gpu + 1e-7

        occ_sum = cp.nansum(self._occupancy_gpu)
        occ_norm = self._occupancy_gpu / occ_sum
        hist = hist / occ_norm
        hist[~cp.isfinite(hist)] = 0.0
        hist_sum = cp.sum(hist)
        hist = hist / (hist_sum * self._pos_bin_struct.pos_bin_delta)

        # Single host transfer
        hist_cpu = cp.asnumpy(hist)

        return EncoderJointProbEstimate(nearby_spikes, None, None, hist_cpu)

    def _get_joint_prob_cpu(self, mark, n):
        """Pure-NumPy fallback (mirrors original Encoder.get_joint_prob)."""
        in_range = np.ones(n, dtype=bool)

        if self.p['use_filter']:
            std = self.p['filter_std']
            n_std = self.p['filter_n_std']
            for ii in range(self._marks_host.shape[1]):
                in_range = np.logical_and(
                    np.logical_and(
                        self._marks_host[:n, ii] > mark[ii] - n_std * std,
                        self._marks_host[:n, ii] < mark[ii] + n_std * std,
                    ),
                    in_range,
                )
            if np.sum(in_range) < self.p['n_marks_min']:
                return None

        sq_dist = np.sum(np.square(self._marks_host[:n] - mark), axis=1)
        weights = self._k1 * np.exp(sq_dist * self._k2)
        positions = self._positions_host[:n]

        hist, _ = np.histogram(
            a=positions,
            bins=self._pos_bin_struct.pos_bin_edges,
            weights=weights,
        )
        hist = hist.astype(np.float64)
        hist += 1e-7

        hist /= (self._occupancy_host / np.nansum(self._occupancy_host))
        hist[~np.isfinite(hist)] = 0.0
        hist /= np.sum(hist) * self._pos_bin_struct.pos_bin_delta

        return EncoderJointProbEstimate(int(np.sum(in_range)), None, None, hist)

    # ------------------------------------------------------------------
    # Position / occupancy
    # ------------------------------------------------------------------

    def update_position(self, pos, update_occupancy: bool):
        self._position = pos

        if update_occupancy:
            bin_idx = self._pos_bin_struct.get_bin(self._position)
            self._occupancy_host[bin_idx] += 1
            utils.apply_no_anim_boundary(
                self._pos_bins, self._arm_coords, self._occupancy_host, np.nan
            )
            if _CUPY_AVAILABLE:
                # Sync the one modified bin and boundary nans
                self._occupancy_gpu[bin_idx] = self._occupancy_host[bin_idx]
                # Boundary nans change rarely; full sync is fine here
                cp.copyto(self._occupancy_gpu, cp.asarray(self._occupancy_host))
            self._occupancy_ct += 1

            if self._occupancy_ct % self.p['num_occupancy_points'] == 0:
                print(f"Number of encoder occupancy points: {self._occupancy_ct}")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self):
        filename = os.path.join(
            self._config['files']['output_dir'],
            f"{self._config['files']['prefix']}_"
            f"trode_{self._trode}.encoder.npz"
        )
        np.savez(
            filename,
            marks=self._marks_host,
            positions=self._positions_host,
            mark_idx=np.atleast_1d(self._mark_idx),
            occupancy=self._occupancy_host,
            occupancy_ct=np.atleast_1d(self._occupancy_ct),
        )
        self.class_log.info(f"Saved encoding model to {filename}")


####################################################################################
# EncoderManager — unchanged logic, uses GPUEncoder
####################################################################################

class EncoderManager(base.BinaryRecordBase, base.MessageHandler):

    def __init__(self, rank, config, send_interface, spikes_interface,
                 pos_interface, pos_mapper):

        n_bins = config['encoder']['position']['num_bins']
        dig = len(str(n_bins))
        n_mark_dims = config['encoder']['mark_dim']

        super().__init__(
            rank=rank,
            rec_ids=[
                binary_record.RecordIDs.ENCODER_QUERY,
                binary_record.RecordIDs.ENCODER_OUTPUT,
                binary_record.RecordIDs.POS_INFO,
            ],
            rec_labels=[
                ['timestamp', 'elec_grp_id', 'weight', 'position'],
                ['timestamp', 'elec_grp_id', 'position', 'velocity',
                 'encode_spike', 'cred_int', 'decoder_rank',
                 'nearby_spikes', 'sent_to_decoder',
                 'vel_thresh', 'frozen_model', 'task_state'] +
                [f'mark_dim_{d}' for d in range(n_mark_dims)] +
                [f'x{v:0{dig}d}' for v in range(n_bins)],
                ['timestamp', 'x', 'y', 'x2', 'y2', 'segment',
                 'position', 'smooth_x', 'smooth_y', 'vel', 'mapped_pos'],
            ],
            rec_formats=[
                'qidd',
                'qidd?qqq?d?i' + 'd' * n_mark_dims + 'd' * n_bins,
                'qddddiddddd',
            ],
            send_interface=send_interface,
            manager_label='state',
        )

        self._config = config
        self._spikes_interface = spikes_interface
        self._pos_interface = pos_interface

        if not isinstance(pos_mapper, base.PositionMapper):
            raise TypeError(f"Invalid 'pos_mapper' type {type(pos_mapper)}")
        self._pos_mapper = pos_mapper

        self._kinestimator = position.KinematicsEstimator(
            scale_factor=config['kinematics']['scale_factor'],
            dt=1 / config['sampling_rate']['position'],
            xfilter=config['kinematics']['smoothing_filter'],
            yfilter=config['kinematics']['smoothing_filter'],
            speedfilter=config['kinematics']['smoothing_filter'],
        )

        self._spike_msg = np.zeros(
            (1,), dtype=messages.get_dtype("SpikePosJointProb", config=config)
        )

        self._spk_counters = {}
        self._encoders = {}
        self._dead_channels = {}
        self._decoder_map = {}
        self._times = {}
        self._times_ind = {}

        self._task_state = 1
        self._task_state_handler = taskstate.TaskStateHandler(self._config)
        self._save_early = True

        self._pos_counter = 0
        self._current_pos = 0
        self._current_vel = 0
        self._pos_timestamp = -1

        self._init_params()

    def handle_message(self, msg, mpi_status):
        if isinstance(msg, messages.TrodeSelection):
            self._set_up_trodes(msg.trodes)
        elif isinstance(msg, messages.BinaryRecordCreate):
            self.set_record_writer_from_message(msg)
        elif isinstance(msg, messages.StartRecordMessage):
            self.class_log.info("Starting records")
            self.start_record_writing()
        elif isinstance(msg, messages.ActivateDataStreams):
            self.class_log.info("Activating datastreams")
            self._spikes_interface.activate()
            self._pos_interface.activate()
        elif isinstance(msg, messages.TerminateSignal):
            self.class_log.info(f"Got terminate signal from rank {mpi_status.source}")
            raise StopIteration()
        elif isinstance(msg, messages.VerifyStillAlive):
            self.send_interface.send_alive_message()
        elif isinstance(msg, messages.GuiEncodingModelParameters):
            self._update_gui_params(msg)
        else:
            self._class_log.warning(
                f"Received message of type {type(msg)} "
                f"from source: {mpi_status.source}, tag: {mpi_status.tag}, ignoring"
            )

    def next_iter(self):
        spike_msg = self._spikes_interface.__next__()
        if spike_msg is not None:
            self._process_spike(spike_msg)

        pos_msg = self._pos_interface.__next__()
        if pos_msg is not None:
            self._process_pos(pos_msg)

    def _init_params(self):
        self.p = {}
        self.p['num_bins'] = self._config['encoder']['position']['num_bins']
        self.p['spk_amp'] = self._config['encoder']['spk_amp']
        self.p['preloaded_model'] = self._config['preloaded_model']
        self.p['frozen_model'] = self._config['frozen_model']
        self.p['smooth_x'] = self._config['kinematics']['smooth_x']
        self.p['smooth_y'] = self._config['kinematics']['smooth_y']
        self.p['smooth_speed'] = self._config['kinematics']['smooth_speed']
        self.p['vel_thresh'] = self._config['encoder']['vel_thresh']
        self.p['cred_interval'] = self._config['cred_interval']['val']
        self.p['timings_bufsize'] = self._config['encoder']['timings_bufsize']
        self.p['num_encoding_disp'] = self._config['display']['encoder']['encoding_spikes']
        self.p['num_total_disp'] = self._config['display']['encoder']['total_spikes']
        self.p['num_pos_disp'] = self._config['display']['encoder']['position']
        self.p['num_pos_points'] = self._config['encoder']['num_pos_points']
        self.p['use_channel_dist_from_max_amp'] = self._config['encoder']['use_channel_dist_from_max_amp']

    def _update_gui_params(self, gui_msg):
        self.class_log.info("Updating GUI encoder parameters")
        self.p['vel_thresh'] = gui_msg.encoding_velocity_threshold
        self.p['frozen_model'] = gui_msg.freeze_model

    def _init_timings(self, trode):
        dt = np.dtype([
            ('elec_grp_id', '=i4'), ('timestamp', '=i8'),
            ('t_send_data', '=i8'), ('t_recv_data', '=i8'),
            ('t_start_kde', '=i8'), ('t_end_kde', '=i8'),
            ('t_start_enc_send', '=i8'), ('t_end_enc_send', '=i8'),
        ])
        self._times[trode] = np.zeros(self.p['timings_bufsize'], dtype=dt)
        self._times_ind[trode] = 0

    def _process_spike(self, spike_msg):
        spike_timestamp = spike_msg.timestamp
        elec_grp_id = spike_msg.elec_grp_id

        if elec_grp_id in self._dead_channels:
            spike_msg.data[self._dead_channels[elec_grp_id]] = 0

        mark_vec = self._compute_mark(spike_msg)

        if max(mark_vec) > self.p['spk_amp']:
            t_start_kde = time.time_ns()
            joint_prob_obj = self._encoders[elec_grp_id].get_joint_prob(mark_vec)
            t_end_kde = time.time_ns()

            encoding_spike = self._is_training_epoch()
            decoder_rank = self._decoder_map[elec_grp_id]

            if joint_prob_obj is not None:
                spxx = np.sort(joint_prob_obj.hist)[::-1]
                cred_int = np.searchsorted(np.cumsum(spxx), self.p['cred_interval']) + 1

                self._spike_msg[0]['timestamp'] = spike_timestamp
                self._spike_msg[0]['elec_grp_id'] = elec_grp_id
                self._spike_msg[0]['current_pos'] = self._current_pos
                self._spike_msg[0]['cred_int'] = cred_int
                self._spike_msg[0]['hist'] = joint_prob_obj.hist
                self._spike_msg[0]['send_time'] = time.time_ns()
                t_start_enc_send = self._spike_msg['send_time']
                self.send_interface.send_joint_prob(decoder_rank, self._spike_msg)
                t_end_enc_send = time.time_ns()

                self._record_timings(
                    elec_grp_id, spike_timestamp,
                    spike_msg.t_send_data, spike_msg.t_recv_data,
                    t_start_kde, t_end_kde,
                    t_start_enc_send, t_end_enc_send,
                )

                self.write_record(
                    binary_record.RecordIDs.ENCODER_OUTPUT,
                    spike_timestamp, elec_grp_id,
                    self._current_pos, self._current_vel,
                    encoding_spike, cred_int,
                    decoder_rank, True,
                    self.p['vel_thresh'], self.p['frozen_model'],
                    self._task_state,
                    joint_prob_obj.nearby_spikes,
                    *mark_vec, *joint_prob_obj.hist,
                )
            else:
                self.write_record(
                    binary_record.RecordIDs.ENCODER_OUTPUT,
                    spike_timestamp, elec_grp_id,
                    self._current_pos, self._current_vel,
                    encoding_spike, -1,
                    decoder_rank, False,
                    self.p['vel_thresh'], self.p['frozen_model'],
                    self._task_state, -1,
                    *mark_vec, *np.zeros(self.p['num_bins']),
                )

            if encoding_spike:
                self._encoders[elec_grp_id].add_new_mark(mark_vec)
                if self._encoders[elec_grp_id]._mark_idx % 1000 == 0:
                    self.class_log.info(
                        f"num spikes in {elec_grp_id} is {self._encoders[elec_grp_id]._mark_idx}"
                    )
                self._spk_counters[elec_grp_id]['encoding'] += 1
                if self._spk_counters[elec_grp_id]['encoding'] % self.p['num_encoding_disp'] == 0:
                    self.class_log.info(
                        f"Added {self._spk_counters[elec_grp_id]['encoding']} "
                        f"spikes to encoding model of nTrode {elec_grp_id}"
                    )

        self._spk_counters[elec_grp_id]['total'] += 1
        if self._spk_counters[elec_grp_id]['total'] % self.p['num_total_disp'] == 0:
            self.class_log.info(
                f"Received {self._spk_counters[elec_grp_id]['total']} "
                f"total spikes from ntrode {elec_grp_id}"
            )

    def _process_pos(self, pos_msg):
        if pos_msg.timestamp <= self._pos_timestamp:
            self.class_log.warning(
                f"Duplicate or backwards timestamp. "
                f"New: {pos_msg.timestamp}, Most recent: {self._pos_timestamp}"
            )
            return

        self._pos_timestamp = pos_msg.timestamp

        if self._pos_counter % self.p['num_pos_points'] == 0:
            self._task_state = self._task_state_handler.get_task_state(
                self._pos_timestamp
            )

        xmid = (pos_msg.x + pos_msg.x2) / 2
        ymid = (pos_msg.y + pos_msg.y2) / 2
        _1, _2, self._current_vel = self._kinestimator.compute_kinematics(
            xmid, ymid,
            smooth_x=self.p['smooth_x'],
            smooth_y=self.p['smooth_y'],
            smooth_speed=self.p['smooth_speed'],
        )

        self._current_pos = self._pos_mapper.map_position(pos_msg)

        update_occupancy = self._is_training_epoch()
        for encoder in self._encoders.values():
            encoder.update_position(self._current_pos, update_occupancy)
            if self._task_state != 1 and self._save_early:
                encoder.save()
                self._save_early = False

        self._pos_counter += 1
        if self._pos_counter % self.p['num_pos_disp'] == 0:
            self.class_log.debug(f"Received {self._pos_counter} pos points")

    def _get_peak_amplitude_relevant_channels(self, features):
        distance = self.p['use_channel_dist_from_max_amp']
        modified = np.zeros(features.shape)
        if features.ndim == 1:
            peak = np.argmax(np.abs(features))
            lo = max(0, peak - distance)
            hi = min(features.shape[0], peak + distance + 1)
            modified[lo:hi] = features[lo:hi]
        elif features.ndim == 2:
            for i in range(features.shape[0]):
                peak = np.argmax(np.abs(features[i]))
                lo = max(0, peak - distance)
                hi = min(features.shape[1], peak + distance + 1)
                modified[i, lo:hi] = features[i, lo:hi]
        return modified

    def _compute_mark(self, datapoint):
        spike_data = np.atleast_2d(datapoint.data)
        channel_peaks = np.max(spike_data, axis=1)
        peak_channel_ind = np.argmax(channel_peaks)
        t_ind = np.argmax(spike_data[peak_channel_ind])
        amp_mark = spike_data[:, t_ind]

        if amp_mark.shape[0] > 2 * self.p['use_channel_dist_from_max_amp'] + 1:
            amp_mark = self._get_peak_amplitude_relevant_channels(features=amp_mark)
        return amp_mark

    def _is_training_epoch(self):
        return (
            abs(self._current_vel) >= self.p['vel_thresh'] and
            self._task_state == 1 and
            not self.p['frozen_model']
        )

    def _record_timings(
        self, trode, timestamp,
        t_send_data, t_recv_data,
        t_start_kde, t_end_kde,
        t_start_enc_send, t_end_enc_send,
    ):
        ind = self._times_ind[trode]
        if ind == len(self._times[trode]):
            self._times[trode] = np.hstack((
                self._times[trode],
                np.zeros(self.p['timings_bufsize'], dtype=self._times[trode].dtype),
            ))
        tarr = self._times[trode]
        tarr[ind]['elec_grp_id'] = trode
        tarr[ind]['timestamp'] = timestamp
        tarr[ind]['t_send_data'] = t_send_data
        tarr[ind]['t_recv_data'] = t_recv_data
        tarr[ind]['t_start_kde'] = t_start_kde
        tarr[ind]['t_end_kde'] = t_end_kde
        tarr[ind]['t_start_enc_send'] = t_start_enc_send
        tarr[ind]['t_end_enc_send'] = t_end_enc_send
        self._times_ind[trode] += 1

    def _save_timings(self):
        for trode in self._times:
            filename = os.path.join(
                self._config['files']['output_dir'],
                f"{self._config['files']['prefix']}_encoder_trode_{trode}."
                f"{self._config['files']['timing_postfix']}.npz"
            )
            ind = self._times_ind[trode]
            np.savez(filename, timings=self._times[trode][:ind])
            self.class_log.info(f"Wrote timings file for trode {trode} to {filename}")

    def _set_up_trodes(self, trodes: List[int]):
        for trode in trodes:
            self._spikes_interface.register_datatype_channel(trode)

            self._encoders[trode] = GPUEncoder(
                self._config,
                trode,
                position.PositionBinStruct(
                    self._config['encoder']['position']['lower'],
                    self._config['encoder']['position']['upper'],
                    self._config['encoder']['position']['num_bins'],
                ),
            )

            self._spk_counters[trode] = {'total': 0, 'encoding': 0}

            try:
                self._dead_channels[trode] = self._config['encoder']['dead_channels'][trode]
                self.class_log.info(f"Set dead channels for trode {trode}")
            except KeyError:
                pass

            for dec_rank, dec_trodes in self._config['decoder_assignment'].items():
                if trode in dec_trodes:
                    self._decoder_map[trode] = dec_rank

            self._init_timings(trode)

    def finalize(self):
        for key in self._spk_counters:
            self.class_log.info(
                f"Got {self._spk_counters[key]} spikes for electrode group {key}"
            )
            self._encoders[key].save()
        self._save_timings()
        self._spikes_interface.deactivate()
        self._pos_interface.deactivate()
        self.stop_record_writing()


####################################################################################
# Process
####################################################################################

class EncoderProcess(base.RealtimeProcess):

    def __init__(self, comm, rank, config, spikes_interface, pos_interface, pos_mapper):
        super().__init__(comm, rank, config)
        try:
            self._encoder_manager = EncoderManager(
                rank, config, EncoderMPISendInterface(comm, rank, config),
                spikes_interface, pos_interface, pos_mapper,
            )
        except Exception:
            self.class_log.exception("Exception in init!")

        self._mpi_recv = base.StandardMPIRecvInterface(
            comm, rank, config, messages.MPIMessageTag.COMMAND_MESSAGE,
            self._encoder_manager,
        )
        self._gui_recv = base.StandardMPIRecvInterface(
            comm, rank, config, messages.MPIMessageTag.GUI_PARAMETERS,
            self._encoder_manager,
        )

    def main_loop(self):
        try:
            self._encoder_manager.setup_mpi()
            while True:
                self._mpi_recv.receive()
                self._gui_recv.receive()
                self._encoder_manager.next_iter()
        except StopIteration:
            self.class_log.info("Exiting normally")
        except Exception:
            self.class_log.exception("Encoder process exception occurred!")

        self._encoder_manager.finalize()
        self.class_log.info("Exited main loop")
