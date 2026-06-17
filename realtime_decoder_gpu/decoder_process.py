import os
import time
import glob
import numpy as np

try:
    import cupy as cp
    _CUPY_AVAILABLE = True
except ImportError:
    _CUPY_AVAILABLE = False
    cp = np

from realtime_decoder_gpu import (
    base, utils, position, messages, transitions,
    binary_record, taskstate
)

####################################################################################
# Interfaces  (identical to original — MPI stays on CPU)
####################################################################################

class DecoderMPISendInterface(base.StandardMPISendInterface):

    def __init__(self, comm, rank, config):
        super().__init__(comm, rank, config)

    def send_posterior(self, dest, msg):
        self.comm.Send(
            buf=msg.tobytes(), dest=dest,
            tag=messages.MPIMessageTag.POSTERIOR,
        )

    def send_velocity_position(self, dest, msg):
        self.comm.Send(
            msg.tobytes(), dest=dest,
            tag=messages.MPIMessageTag.VEL_POS,
        )

    def send_dropped_spikes(self, dest, msg):
        self.comm.Send(
            msg.tobytes(), dest=dest,
            tag=messages.MPIMessageTag.DROPPED_SPIKES,
        )


class SpikeRecvInterface(base.MPIRecvInterface):

    def __init__(self, comm, rank, config):
        super().__init__(comm, rank, config)
        self._msg_dtype = messages.get_dtype("SpikePosJointProb", config=config)
        self._msg_buffer = bytearray(self._msg_dtype.itemsize)
        self._req = self.comm.Irecv(
            buf=self._msg_buffer,
            tag=messages.MPIMessageTag.SPIKE_DECODE_DATA,
        )

    def receive(self):
        rdy = self._req.Test()
        if rdy:
            msg = np.frombuffer(self._msg_buffer, dtype=self._msg_dtype).copy()
            self._req = self.comm.Irecv(
                buf=self._msg_buffer,
                tag=messages.MPIMessageTag.SPIKE_DECODE_DATA,
            )
            return msg
        return None


class LFPTimeInterface(base.MPIRecvInterface):

    def __init__(self, comm, rank, config):
        super().__init__(comm, rank, config)
        self._req = self.comm.irecv(
            source=self.config['rank']['ripples'][0],
            tag=messages.MPIMessageTag.LFP_TIMESTAMP,
        )

    def receive(self):
        rdy, msg = self._req.test()
        if rdy:
            self._req = self.comm.irecv(
                source=self.config['rank']['ripples'][0],
                tag=messages.MPIMessageTag.LFP_TIMESTAMP,
            )
            return msg
        return None


####################################################################################
# GPU-accelerated ClusterlessDecoder
####################################################################################

class GPUClusterlessDecoder(base.Decoder):
    """GPU-accelerated clusterless decoder.

    All arrays that participate in the hot-path (posterior update)
    are kept on the GPU.  Only the final posterior/likelihood arrays
    (~2 × num_bins floats) are transferred back to the host per time bin.
    """

    def __init__(self, rank, config, pos_bin_struct):
        super().__init__()
        self._rank = rank
        self._config = config
        self._pos_bin_struct = pos_bin_struct

        if not _CUPY_AVAILABLE:
            self.class_log.warning(
                "CuPy not available — falling back to CPU (NumPy) for decoder"
            )

        self._position = 0

        num_bins = config['encoder']['position']['num_bins']
        algorithm = config['algorithm']
        num_states = len(config[algorithm]['state_labels'])

        # Host copies (for save/load and MPI messages)
        post_host = utils.normalize_to_probability(np.ones((num_states, num_bins)))
        lk_host = utils.normalize_to_probability(np.ones(num_bins))

        self._pos_bins = np.arange(num_bins)
        self._arm_coords = np.array(config['encoder']['position']['arm_coords'])

        self._init_transitions()

        if config['preloaded_model']:
            self._load_model()
        else:
            self._occupancy_host = np.ones(num_bins, dtype=np.float64)
            self._occupancy_ct = 0

        self._firing_rate = {
            eg: np.ones(num_bins, dtype=np.float64)
            for eg in config['decoder_assignment'][rank]
        }

        self._dt = (
            config['decoder']['time_bin']['samples'] /
            config['sampling_rate']['spikes']
        )

        # ------------------------------------------------------------------
        # Move everything to GPU
        # ------------------------------------------------------------------
        if _CUPY_AVAILABLE:
            self._posterior_gpu = cp.asarray(post_host)
            self._likelihood_gpu = cp.asarray(lk_host)
            self._occupancy_gpu = cp.asarray(self._occupancy_host)
            self._firing_rate_gpu = {
                eg: cp.asarray(fr)
                for eg, fr in self._firing_rate.items()
            }

            algorithm = config['algorithm']
            if algorithm == 'clusterless_decoder':
                self._transmat_gpu = cp.asarray(self._transmat)
            elif algorithm == 'clusterless_classifier':
                self._discrete_transition_gpu = cp.asarray(
                    self._discrete_state_transition
                )
                self._continuous_transition_gpu = cp.asarray(
                    self._continuous_state_transition
                )
        else:
            self._posterior_gpu = post_host
            self._likelihood_gpu = lk_host
            self._occupancy_gpu = self._occupancy_host
            self._firing_rate_gpu = self._firing_rate
            if config['algorithm'] == 'clusterless_decoder':
                self._transmat_gpu = self._transmat
            elif config['algorithm'] == 'clusterless_classifier':
                self._discrete_transition_gpu = self._discrete_state_transition
                self._continuous_transition_gpu = self._continuous_state_transition

        self._init_params()

    # ------------------------------------------------------------------
    # Model persistence
    # ------------------------------------------------------------------

    def _load_model(self):
        fname = os.path.join(
            self._config['files']['saved_model_dir'],
            f"{self._config['files']['saved_model_prefix']}"
            f"*decoder_rank_{self._rank}.occupancy.npz"
        )
        files = glob.glob(fname)
        if not files:
            raise ValueError("Could not load decoder occupancy successfully!")
        if len(files) != 1:
            raise ValueError(
                f"Found multiple occupancy files {files} in "
                f"{self._config['files']['saved_model_dir']}. "
                "Make sure there is only one."
            )
        with np.load(files[0]) as f:
            self._occupancy_host = f['occupancy'].copy()
            self._occupancy_ct = int(f['occupancy_ct'][0])
        self.class_log.info(f"Loaded occupancy from {files[0]}")

    def _init_transitions(self):
        algorithm = self._config['algorithm']
        if algorithm == 'clusterless_decoder':
            self._transmat = transitions.sungod_transition_matrix(
                self._pos_bins, self._arm_coords,
                self._config['clusterless_decoder']['transmat_bias'],
            )
        elif algorithm == 'clusterless_classifier':
            num_bins = self._config['encoder']['position']['num_bins']
            num_states = len(self._config[algorithm]['state_labels'])

            dtt = self._config[algorithm]['discrete_transition']['type'][0]
            diag = self._config[algorithm]['discrete_transition']['diagonal']
            self._discrete_state_transition = transitions.DISCRETE_TRANSITIONS[dtt](
                num_states, diag
            )

            ctt = self._config[algorithm]['continuous_transition']['type']
            cm_per_bin = self._config[algorithm]['continuous_transition']['cm_per_bin']
            sigma = self._config[algorithm]['continuous_transition']['gaussian_std']

            self._continuous_state_transition = np.zeros(
                (num_states, num_states, num_bins, num_bins)
            )
            for r, row in enumerate(ctt):
                for c, ttype in enumerate(row):
                    self._continuous_state_transition[r, c] = (
                        transitions.CONTINUOUS_TRANSITIONS[ttype](
                            self._arm_coords, cm_per_bin, sigma
                        )
                    )
        else:
            raise NotImplementedError(
                f"Cannot set up model for algorithm {algorithm}"
            )

    def _init_params(self):
        self.p = {}
        self.p['algorithm'] = self._config['algorithm']
        self.p['num_occupancy_disp'] = self._config['display']['decoder']['occupancy']

    # ------------------------------------------------------------------
    # GPU posterior computation — the hot path
    # ------------------------------------------------------------------

    def compute_posterior(self, spike_arr):
        """Compute posterior and likelihood for one LFP time bin on GPU."""

        xp = cp if _CUPY_AVAILABLE else np

        # Update firing rates on GPU (sparse updates from spike positions)
        if spike_arr.shape[0] > 0:
            for data in spike_arr:
                eg = int(data[1])
                pos = data[2]
                bin_idx = self._pos_bin_struct.get_bin(pos)
                if _CUPY_AVAILABLE:
                    self._firing_rate_gpu[eg][bin_idx] += 1
                # Host copy. In the NumPy fallback this *is* the compute array
                # (aliased in __init__), so guard the GPU update above to avoid
                # incrementing the same bin twice.
                self._firing_rate[eg][bin_idx] += 1

        # ------ no-spike likelihood ------
        occ_sum = xp.nansum(self._occupancy_gpu)
        norm_occ = self._occupancy_gpu / occ_sum

        lk = xp.ones_like(self._occupancy_gpu)
        for eg, fr_gpu in self._firing_rate_gpu.items():
            fr_sum = fr_gpu.sum()
            norm_fr = fr_gpu / fr_sum
            lk_no_spike = xp.exp(-self._dt * norm_fr / norm_occ)
            lk = lk * lk_no_spike
            lk_sum = xp.nansum(lk)
            lk = lk / lk_sum
            lk[~xp.isfinite(lk)] = 0.0

        # ------ spike likelihood ------
        if spike_arr.shape[0] > 0:
            for data in spike_arr:
                hist_gpu = xp.asarray(data[5:], dtype=xp.float64)
                lk = lk * hist_gpu
                lk_sum = lk.sum()
                lk = lk / lk_sum

        self._likelihood_gpu = lk
        prev_post = self._posterior_gpu

        # ------ transition + update ------
        if self.p['algorithm'] == 'clusterless_decoder':
            # prior = prev_posterior @ transmat   shape: (num_states, num_bins)
            prior = prev_post @ self._transmat_gpu
            new_post = self._likelihood_gpu[None, :] * prior
            total = xp.nansum(new_post)
            new_post = new_post / total

        elif self.p['algorithm'] == 'clusterless_classifier':
            # Vectorised form of the original nested state loops:
            #   prior[k] = sum_{k1} D[k1, k] * (prev[k1] @ C[k1, k])
            # With a=k1 (prev state), b=k (next state), m=prev bin, n=next bin:
            #   prior[b, n] = sum_{a, m} D[a, b] * prev[a, m] * C[a, b, m, n]
            prior = xp.einsum(
                'ab,am,abmn->bn',
                self._discrete_transition_gpu,
                prev_post,
                self._continuous_transition_gpu,
            )
            new_post = prior * self._likelihood_gpu[None, :]
            total = xp.nansum(new_post)
            new_post = new_post / total

        self._posterior_gpu = new_post

        # Transfer results back to host for MPI send
        if _CUPY_AVAILABLE:
            posterior_cpu = cp.asnumpy(new_post)
            likelihood_cpu = cp.asnumpy(self._likelihood_gpu)
        else:
            posterior_cpu = new_post
            likelihood_cpu = self._likelihood_gpu

        return posterior_cpu, likelihood_cpu

    def add_observation(self):
        raise ValueError(
            "add_observation() should not be called for this type of decoder"
        )

    def update_position(self, pos, update_occupancy: bool):
        self._position = pos

        if update_occupancy:
            bin_idx = self._pos_bin_struct.get_bin(self._position)
            self._occupancy_host[bin_idx] += 1
            utils.apply_no_anim_boundary(
                self._pos_bins, self._arm_coords, self._occupancy_host, np.nan
            )
            if _CUPY_AVAILABLE:
                cp.copyto(self._occupancy_gpu, cp.asarray(self._occupancy_host))
            else:
                self._occupancy_gpu = self._occupancy_host

            self._occupancy_ct += 1
            if self._occupancy_ct % self.p['num_occupancy_disp'] == 0:
                print(f"Number of decoder occupancy points: {self._occupancy_ct}")

        return self._occupancy_host

    def save_occupancy(self):
        filename = os.path.join(
            self._config['files']['output_dir'],
            f"{self._config['files']['prefix']}_"
            f"decoder_rank_{self._rank}.occupancy.npz"
        )
        np.savez(
            filename,
            occupancy=self._occupancy_host,
            occupancy_ct=np.atleast_1d(self._occupancy_ct),
        )
        self.class_log.info(f"Saved occupancy to {filename}")


####################################################################################
# DecoderManager — identical logic to original, uses GPUClusterlessDecoder
####################################################################################

class DecoderManager(base.BinaryRecordBase, base.MessageHandler):

    def __init__(
        self, rank, config, send_interface, spike_interface,
        pos_interface, lfp_interface, pos_mapper,
    ):
        algorithm = config['algorithm']
        if algorithm not in ('clusterless_decoder', 'clusterless_classifier'):
            raise ValueError(f"Unknown algorithm '{algorithm}'")
        state_labels = config[algorithm]['state_labels']

        num_bins = config['encoder']['position']['num_bins']
        dig = len(str(num_bins))
        n_arms = len(config['encoder']['position']['arm_coords'])

        pos_labels = [f'x{v:0{dig}d}_{l}' for l in state_labels for v in range(num_bins)]
        arm_labels = [f'arm{a}' for a in range(n_arms)]
        likelihood_labels = [f'x{v:0{dig}d}' for v in range(num_bins)]
        occupancy_labels = likelihood_labels

        super().__init__(
            rank=rank,
            rec_ids=[
                binary_record.RecordIDs.DECODER_OUTPUT,
                binary_record.RecordIDs.LIKELIHOOD_OUTPUT,
                binary_record.RecordIDs.DECODER_MISSED_SPIKES,
                binary_record.RecordIDs.OCCUPANCY,
            ],
            rec_labels=[
                ['timestamp', 'bin_timestamp_l', 'bin_timestamp_r', 'velocity',
                 'mapped_pos', 'raw_x', 'raw_y', 'raw_x2', 'raw_y2', 'x', 'y',
                 'spike_count', 'task_state', 'cred_int_post', 'cred_int_lk',
                 'dec_rank', 'dropped_spikes', 'duplicated_spikes',
                 'vel_thresh', 'frozen_model'] + pos_labels + state_labels,
                ['timestamp', 'bin_timestamp_l', 'bin_timestamp_r',
                 'mapped_pos', 'spike_count', 'dec_rank',
                 'vel_thresh', 'frozen_model'] + likelihood_labels,
                ['timestamp', 'elec_grp_id', 'real_bin', 'late_bin'],
                ['timestamp', 'raw_x', 'raw_y', 'raw_x2', 'raw_y2', 'x', 'y',
                 'segment', 'pos_on_seg', 'mapped_pos', 'velocity', 'dec_rank',
                 'vel_thresh', 'frozen_model'] + occupancy_labels,
            ],
            rec_formats=[
                'qqqddddddddqqqqqqqd?' + 'd' * len(pos_labels) + 'd' * len(state_labels),
                'qqqdqqd?' + 'd' * len(likelihood_labels),
                'qiii',
                'qddddddqdddqd?' + 'd' * len(occupancy_labels),
            ],
            send_interface=send_interface,
            manager_label='state',
        )

        self._config = config
        self._spike_interface = spike_interface
        self._pos_interface = pos_interface
        self._lfp_interface = lfp_interface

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

        self._posterior_msg = np.zeros(
            (1,), dtype=messages.get_dtype("Posterior", config=config)
        )
        self._vel_pos_msg = np.zeros(
            (1,), dtype=messages.get_dtype("VelocityPosition")
        )
        self._dropped_spikes_msg = np.zeros(
            (1,), dtype=messages.get_dtype("DroppedSpikes")
        )

        self._init_decoder()

        self._spike_buf = np.zeros(
            (config['decoder']['bufsize'], num_bins + 5)
        )
        self._sb_ind = 0
        self._dropped_spikes = 0
        self._duplicate_spikes = 0

        self._task_state = 1
        self._task_state_handler = taskstate.TaskStateHandler(config)
        self._save_early = True
        self._spike_msg_ct = 0

        self._pos_ct = 0
        self._pos_timestamp = -1
        self._current_pos = 0
        self._current_vel = 0
        self._raw_x = self._raw_y = self._raw_x2 = self._raw_y2 = 0
        self._x = self._y = 0

        self._times = {}
        self._times_ind = {}

        self._init_params()
        self._init_timings()
        self._set_up_trodes()

    # ------------------------------------------------------------------

    def next_iter(self):
        spike_msg = self._spike_interface.receive()
        if spike_msg is not None:
            self._process_spike(spike_msg)

        timestamp = self._lfp_interface.receive()
        if timestamp is not None:
            self._process_lfp_timestamp(timestamp)

        pos_msg = self._pos_interface.__next__()
        if pos_msg is not None:
            self._process_pos(pos_msg)

    def handle_message(self, msg, mpi_status):
        if isinstance(msg, messages.BinaryRecordCreate):
            self.set_record_writer_from_message(msg)
        elif isinstance(msg, messages.StartRecordMessage):
            self.class_log.info("Starting records")
            self.start_record_writing()
        elif isinstance(msg, messages.ActivateDataStreams):
            self.class_log.info("Activating datastreams")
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

    def _update_gui_params(self, gui_msg):
        self.class_log.info("Updating GUI decoder parameters")
        self.p['vel_thresh'] = gui_msg.encoding_velocity_threshold
        self.p['frozen_model'] = gui_msg.freeze_model

    def _init_decoder(self):
        config = self._config
        if config['algorithm'] in ('clusterless_decoder', 'clusterless_classifier'):
            self._decoder = GPUClusterlessDecoder(
                self.rank, config,
                position.PositionBinStruct(
                    config['encoder']['position']['lower'],
                    config['encoder']['position']['upper'],
                    config['encoder']['position']['num_bins'],
                ),
            )

    def _set_up_trodes(self):
        for trode in self._config['decoder_assignment'][self.rank]:
            self._init_timings(trode=trode)

    def _init_timings(self, *, trode=None):
        if trode is None:
            dt = np.dtype([
                ('decoder_rank', '=i4'),
                ('bin_timestamp_l', '=i8'),
                ('bin_timestamp_r', '=i8'),
                ('t_start_post', '=i8'),
                ('t_end_post', '=i8'),
            ])
            self._times['posterior'] = np.zeros(self.p['timings_bufsize'], dtype=dt)
            self._times_ind['posterior'] = 0
        else:
            dt = np.dtype([
                ('elec_grp_id', '=i4'),
                ('timestamp', '=i8'),
                ('t_decoder', '=i8'),
            ])
            self._times[trode] = np.zeros(self.p['timings_bufsize'], dtype=dt)
            self._times_ind[trode] = 0

    def _init_params(self):
        self.p = {}
        self.p['algorithm'] = self._config['algorithm']
        self.p['preloaded_model'] = self._config['preloaded_model']
        self.p['frozen_model'] = self._config['frozen_model']
        self.p['kinematics_sf'] = self._config['kinematics']['scale_factor']
        self.p['smooth_x'] = self._config['kinematics']['smooth_x']
        self.p['smooth_y'] = self._config['kinematics']['smooth_y']
        self.p['smooth_speed'] = self._config['kinematics']['smooth_speed']
        self.p['vel_thresh'] = self._config['encoder']['vel_thresh']
        self.p['cred_interval'] = self._config['cred_interval']['val']
        self.p['cred_int_max'] = self._config['cred_interval']['max_num']
        self.p['cred_int_bufsize'] = self._config['decoder']['cred_int_bufsize']
        self.p['timings_bufsize'] = self._config['decoder']['timings_bufsize']
        self.p['num_pos_points'] = self._config['decoder']['num_pos_points']
        self.p['num_spikes_disp'] = self._config['display']['decoder']['total_spikes']
        self.p['tbin_samples'] = self._config['decoder']['time_bin']['samples']
        self.p['tbin_delay_samples'] = self._config['decoder']['time_bin']['delay_samples']
        self.p['first_decoder_rank'] = self._config['rank']['decoders'][0]

    def _process_spike(self, spike_msg):
        self._record_timings(
            spike_msg[0]['elec_grp_id'],
            spike_msg[0]['timestamp'],
            time.time_ns(),
        )

        self._spike_buf[self._sb_ind, 0] = spike_msg[0]['timestamp']
        self._spike_buf[self._sb_ind, 1] = spike_msg[0]['elec_grp_id']
        self._spike_buf[self._sb_ind, 2] = spike_msg[0]['current_pos']
        self._spike_buf[self._sb_ind, 3] = spike_msg[0]['cred_int']
        self._spike_buf[self._sb_ind, 4] = 0
        self._spike_buf[self._sb_ind, 5:] = spike_msg[0]['hist']
        self._sb_ind = (self._sb_ind + 1) % self._spike_buf.shape[0]
        self._spike_msg_ct += 1

        if self._sb_ind == 0:
            x = self._spike_buf.shape[0] - np.sum(self._spike_buf[:, 4])
            self._dropped_spikes += int(x)
            pct = self._dropped_spikes / self._spike_msg_ct * 100
            self.class_log.info(
                f"Dropped spikes: {self._dropped_spikes}, "
                f"Total: {self._spike_msg_ct}, ({pct:.4f} %)"
            )
            self._dropped_spikes_msg[0]['rank'] = self.rank
            self._dropped_spikes_msg[0]['pct'] = pct
            self.send_interface.send_dropped_spikes(
                self._config['rank']['gui'][0], self._dropped_spikes_msg
            )

        if self._spike_msg_ct % self.p['num_spikes_disp'] == 0:
            self.class_log.info(f"Received {self._spike_msg_ct} spikes so far")

    def _process_pos(self, pos_msg):
        if pos_msg.timestamp <= self._pos_timestamp:
            self.class_log.warning(
                f"Duplicate or backwards timestamp. "
                f"New: {pos_msg.timestamp}, Most recent: {self._pos_timestamp}"
            )
            return

        self._pos_timestamp = pos_msg.timestamp

        if self._pos_ct % self.p['num_pos_points'] == 0:
            self._task_state = self._task_state_handler.get_task_state(
                self._pos_timestamp
            )

        xmid = (pos_msg.x + pos_msg.x2) / 2
        ymid = (pos_msg.y + pos_msg.y2) / 2
        xv, yv, self._current_vel = self._kinestimator.compute_kinematics(
            xmid, ymid,
            smooth_x=self.p['smooth_x'],
            smooth_y=self.p['smooth_y'],
            smooth_speed=self.p['smooth_speed'],
        )

        self._x = xv / self.p['kinematics_sf']
        self._y = yv / self.p['kinematics_sf']
        self._current_pos = self._pos_mapper.map_position(pos_msg)
        self._raw_x = pos_msg.x
        self._raw_y = pos_msg.y
        self._raw_x2 = pos_msg.x2
        self._raw_y2 = pos_msg.y2

        update_occupancy = self._is_training_epoch()
        occupancy = self._decoder.update_position(self._current_pos, update_occupancy)

        if self._task_state != 1 and self._save_early:
            self._decoder.save_occupancy()
            self._save_early = False

        self.write_record(
            binary_record.RecordIDs.OCCUPANCY,
            pos_msg.timestamp, pos_msg.x, pos_msg.y,
            pos_msg.x2, pos_msg.y2,
            self._x, self._y,
            pos_msg.segment,
            pos_msg.position, self._current_pos,
            self._current_vel, self.rank,
            self.p['vel_thresh'], self.p['frozen_model'],
            *occupancy,
        )

        if self.rank == self.p['first_decoder_rank']:
            self._vel_pos_msg[0]['rank'] = self.rank
            self._vel_pos_msg[0]['timestamp'] = pos_msg.timestamp
            self._vel_pos_msg[0]['segment'] = pos_msg.segment
            self._vel_pos_msg[0]['raw_x'] = pos_msg.x
            self._vel_pos_msg[0]['raw_y'] = pos_msg.y
            self._vel_pos_msg[0]['raw_x2'] = pos_msg.x2
            self._vel_pos_msg[0]['raw_y2'] = pos_msg.y2
            self._vel_pos_msg[0]['mapped_pos'] = self._current_pos
            self._vel_pos_msg[0]['velocity'] = self._current_vel
            self.send_interface.send_velocity_position(
                self._config['rank']['supervisor'][0], self._vel_pos_msg
            )

        self._pos_ct += 1

    def _record_timings(self, trode, timestamp, t_decoder):
        ind = self._times_ind[trode]
        if ind == len(self._times[trode]):
            self._times[trode] = np.hstack((
                self._times[trode],
                np.zeros(self.p['timings_bufsize'], dtype=self._times[trode].dtype),
            ))
        tarr = self._times[trode]
        tarr[ind]['elec_grp_id'] = trode
        tarr[ind]['timestamp'] = timestamp
        tarr[ind]['t_decoder'] = t_decoder
        self._times_ind[trode] += 1

    def _time_posterior(self, bin_timestamp_l, bin_timestamp_r, t_start, t_end):
        ind = self._times_ind['posterior']
        if ind == len(self._times['posterior']):
            self._times['posterior'] = np.hstack((
                self._times['posterior'],
                np.zeros(self.p['timings_bufsize'], dtype=self._times['posterior'].dtype),
            ))
        tarr = self._times['posterior']
        tarr[ind]['decoder_rank'] = self.rank
        tarr[ind]['bin_timestamp_l'] = bin_timestamp_l
        tarr[ind]['bin_timestamp_r'] = bin_timestamp_r
        tarr[ind]['t_start_post'] = t_start
        tarr[ind]['t_end_post'] = t_end
        self._times_ind['posterior'] += 1

    def _save_timings(self):
        filename = os.path.join(
            self._config['files']['output_dir'],
            f"{self._config['files']['prefix']}_decoder_rank_{self.rank}."
            f"{self._config['files']['timing_postfix']}.npz"
        )
        ind = self._times_ind['posterior']
        np.savez(filename, timings=self._times['posterior'][:ind])
        self.class_log.info(f"Wrote timings file for decoder rank {self.rank} to {filename}")
        self._times.pop('posterior')
        self._times_ind.pop('posterior')

        for trode in self._times:
            filename = os.path.join(
                self._config['files']['output_dir'],
                f"{self._config['files']['prefix']}_decoder_trode_{trode}."
                f"{self._config['files']['timing_postfix']}.npz"
            )
            ind = self._times_ind[trode]
            np.savez(filename, timings=self._times[trode][:ind])
            self.class_log.info(f"Wrote timings file for trode {trode} to {filename}")

    def _is_training_epoch(self):
        return (
            abs(self._current_vel) >= self.p['vel_thresh'] and
            self._task_state == 1 and
            not self.p['frozen_model']
        )

    def _process_lfp_timestamp(self, timestamp):
        enc_cred_intervals = np.zeros(self.p['cred_int_bufsize'], dtype=int)
        enc_argmaxes = np.zeros(self.p['cred_int_bufsize'], dtype=int)

        lb = int(timestamp - self.p['tbin_delay_samples'] - self.p['tbin_samples'])
        ub = int(timestamp - self.p['tbin_delay_samples'])

        mask = np.logical_and(
            self._spike_buf[:, 0] >= lb,
            self._spike_buf[:, 0] < ub,
        )

        if np.sum(mask) > 0:
            self._spike_buf[mask, 4] = 1
            spikes_before = np.atleast_2d(self._spike_buf[mask])

            unique_inds = self._get_unique(spikes_before[:, 0])
            spikes_after = np.atleast_2d(spikes_before[unique_inds])

            num_before = len(spikes_before)
            num_after = len(spikes_after)
            if num_before != num_after:
                self._duplicate_spikes += (num_before - num_after)

            if num_after > 0:
                order = np.argsort(spikes_after[:, 0])
                ordered = spikes_after[order]
                for ii, data in enumerate(ordered):
                    if data[3] <= self.p['cred_int_max']:
                        enc_cred_intervals[ii % self.p['cred_int_bufsize']] = int(data[1])
                        enc_argmaxes[ii % self.p['cred_int_bufsize']] = int(np.argmax(data[5:]))

            spikes_in_bin_count = num_after
            t0 = time.time_ns()
            posterior, likelihood = self._decoder.compute_posterior(spikes_after)
            t1 = time.time_ns()
            self._time_posterior(lb, ub, t0, t1)
        else:
            spikes_in_bin_count = 0
            t0 = time.time_ns()
            posterior, likelihood = self._decoder.compute_posterior(
                np.atleast_2d(self._spike_buf[mask])
            )
            t1 = time.time_ns()
            self._time_posterior(lb, ub, t0, t1)

        cred_int_post, cred_int_lk = self._compute_credible_interval(
            posterior, likelihood
        )

        self._posterior_msg[0]['rank'] = self.rank
        self._posterior_msg[0]['lfp_timestamp'] = timestamp
        self._posterior_msg[0]['bin_timestamp_l'] = lb
        self._posterior_msg[0]['bin_timestamp_r'] = ub
        self._posterior_msg[0]['posterior'] = posterior
        self._posterior_msg[0]['likelihood'] = likelihood
        self._posterior_msg[0]['velocity'] = self._current_vel
        self._posterior_msg[0]['cred_int_post'] = cred_int_post
        self._posterior_msg[0]['cred_int_lk'] = cred_int_lk
        self._posterior_msg[0]['enc_cred_intervals'] = enc_cred_intervals
        self._posterior_msg[0]['enc_argmaxes'] = enc_argmaxes
        self._posterior_msg[0]['spike_count'] = spikes_in_bin_count
        self.send_interface.send_posterior(
            self._config['rank']['supervisor'][0], self._posterior_msg
        )
        self.send_interface.send_posterior(
            self._config['rank']['gui'][0], self._posterior_msg
        )

        if self.p['algorithm'] == 'clusterless_classifier':
            state_prob = posterior.sum(axis=1)
        else:
            state_prob = np.ones(1)

        self.write_record(
            binary_record.RecordIDs.LIKELIHOOD_OUTPUT,
            timestamp, lb, ub, self._current_pos, spikes_in_bin_count,
            self.rank, self.p['vel_thresh'], self.p['frozen_model'],
            *likelihood,
        )
        self.write_record(
            binary_record.RecordIDs.DECODER_OUTPUT,
            timestamp, lb, ub,
            self._current_vel, self._current_pos,
            self._raw_x, self._raw_y, self._raw_x2, self._raw_y2,
            self._x, self._y, spikes_in_bin_count, self._task_state,
            cred_int_post, cred_int_lk, self.rank,
            self._dropped_spikes, self._duplicate_spikes,
            self.p['vel_thresh'], self.p['frozen_model'],
            *posterior.flatten(), *state_prob,
        )

    def _get_unique(self, spike_times):
        _, inds, counts = np.unique(spike_times, return_index=True, return_counts=True)
        return np.atleast_1d(inds[np.argwhere(counts < 3).squeeze()])

    def _compute_credible_interval(self, posterior, likelihood):
        post = posterior.sum(axis=0)
        cs_post = np.cumsum(np.sort(post)[::-1])
        cred_int_post = np.searchsorted(cs_post, self.p['cred_interval']) + 1

        cs_lk = np.cumsum(np.sort(likelihood)[::-1])
        cred_int_lk = np.searchsorted(cs_lk, self.p['cred_interval']) + 1

        return cred_int_post, cred_int_lk

    def finalize(self):
        self._save_timings()
        self._pos_interface.deactivate()
        self._decoder.save_occupancy()
        self.stop_record_writing()


####################################################################################
# Process
####################################################################################

class DecoderProcess(base.RealtimeProcess):

    def __init__(self, comm, rank, config, pos_interface, pos_mapper):
        super().__init__(comm, rank, config)
        try:
            self._decoder_manager = DecoderManager(
                rank, config, DecoderMPISendInterface(comm, rank, config),
                SpikeRecvInterface(comm, rank, config), pos_interface,
                LFPTimeInterface(comm, rank, config), pos_mapper,
            )
        except Exception:
            self.class_log.exception("Exception in init!")

        self._mpi_recv = base.StandardMPIRecvInterface(
            comm, rank, config, messages.MPIMessageTag.COMMAND_MESSAGE,
            self._decoder_manager,
        )
        self._gui_recv = base.StandardMPIRecvInterface(
            comm, rank, config, messages.MPIMessageTag.GUI_PARAMETERS,
            self._decoder_manager,
        )

    def main_loop(self):
        try:
            self._decoder_manager.setup_mpi()
            while True:
                self._mpi_recv.receive()
                self._gui_recv.receive()
                self._decoder_manager.next_iter()
        except StopIteration:
            self.class_log.info("Exiting normally")
        except Exception:
            self.class_log.exception("Decoder process exception occurred!")

        self._decoder_manager.finalize()
        self.class_log.info("Exited main loop")
