import logging
import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Sequence, Iterable
from numbers import Number
from collections.abc import Sequence as AbcSequence
from functools import wraps

import numpy as np
from numpy.typing import NDArray

from .analogue_filter import AnalogueFilter
from .channel_data import MarkerOutput, SampledOutput
from .event_distributor import EventDistributor, TriggerEvent, FeedbackEvent
from .q1configuration import Q1Configuration


logger = logging.getLogger(__name__)

MockDataEntry = float | complex | Sequence[float]


def clip_sum(a: NDArray, b: NDArray) -> NDArray:
    """Clip sum to int16 on overflow instead of default wrapping ."""
    return (a + b).clip(-32768, 32767).astype(np.int16)


def clip_product(a: NDArray, b: NDArray) -> NDArray:
    """Clip product to int16 on overflow instead of default wrapping ."""
    return ((a * b) >> 15).clip(-32768, 32767).astype(np.int16)


class RealTimeError(Exception):
    """Raised when the RT core cannot execute an instruction"""


@dataclass
class QcodesSettings:
    awg_offs: np.ndarray = field(default_factory=lambda: np.zeros(2, int))
    awg_gain: np.ndarray = field(default_factory=lambda: np.full(2, 32767, int))
    relative_phase: float | None = None
    phase_shift: float = 0
    frequency: float | None = None


@dataclass
class Settings:
    marker: int = 0
    # Note gain and offs: use int to avoid casting to int32 in the operations
    awg_offs: np.ndarray = field(default_factory=lambda: np.zeros(2, int))
    awg_gain: np.ndarray = field(default_factory=lambda: np.full(2, 32767, int))
    reset_phase: bool = False
    relative_phase: float | None = None
    phase_shift: float = 0
    frequency: float | None = None


@dataclass
class AcqConf:
    length: int = 0  # max 16 ms
    rotation: float = 0.0  # deg.
    threshold: float = 0.0
    trigger_en: bool = False
    trigger_addr: int = 0
    trigger_invert: bool = False


@dataclass
class AcqIntegration:
    start: int
    stop: int
    weight0: int | None = None
    weight1: int | None = None


@dataclass
class FeedbackQueueEntry:
    core_time: int
    event_id: int
    value: int


@dataclass
class FeedbackIQConfig:
    event_id: int = 0
    shift: int = 0


@dataclass
class FeedbackTbConfig:
    event_id: int = 0
    write_combine: int = 0
    bit_pos: int = 0
    length: int = 1
    valid: int = 1


@dataclass
class FeedbackComConfig:
    write_combine: int = 0
    bit_pos: int = 0
    length: int = 0


def _phase2float(phase_uint32):
    # phase in rotations, i.e. unit = 2 pi rad
    phase = phase_uint32/1e9
    return phase


def _freq2Hz(freq_uint32):
    # freq in Hz
    # convert uint to int32 if value > 2**31
    res = np.int32(freq_uint32) / 4
    return res


def float2int16array(value):
    if np.any(np.abs(value) > 1.0):
        # TODO do not raise exception, but set error on cluster
        raise Exception(f"data out of range ({np.min(value):.4f}, {np.max(value):.4f})")
    # Scale to 16 bit value, but store in 32 bit to avoid
    # overflow on later operations.
    return np.array(value*2**15).astype(np.int32)


def check_conditional(clear_latched_settings=False):
    def _check_conditional(func):
        @wraps(func)
        def func_wrapper(self, *args, **kwargs):
            if self.condition_enabled:
                self._process_events()
                logger.debug(f"Check condition {func.__name__}: {not self.skip_rt} ({self.name}: {self.time})")
                if self.skip_rt:
                    if clear_latched_settings:
                        self._clear_latched_settings()

                    self._else_wait()
                else:
                    func(self, *args, **kwargs)
            else:
                func(self, *args, **kwargs)
        return func_wrapper
    return _check_conditional


class Renderer:
    _analogue_filter: AnalogueFilter | None = None

    def __init__(self, name: str, event_distributor: EventDistributor):
        self.name = name
        self._event_distributor = event_distributor
        self._max_render_time = 2_000_000
        self.wavedict_float = {}
        self.wavedict = {}
        self.acq_weights = {}
        self.acquisitions = {}
        self.ttl_acq_auto_bin_incr_en = False
        self.nco_frequency = 0.0
        self.real_mode_en = False
        self.mod_en_awg = False
        self.mixer_gain_ratio = 1.0
        self.mixer_phase_offset_degree = 0.0
        self.delete_acquisition_data_all()
        self.enabled_paths: list[bool] = [False, False]
        self.trace_enabled: bool = False
        self._skip_wait_sync: bool = True
        self.qcodes_settings = QcodesSettings()
        self.reset()
        self.acq_trigger_value: bool | None = None
        self.forced_condition_value: int | None = None
        self.threshold_count = np.full(15, 0, dtype=np.uint16)
        self.threshold_invert = np.zeros(15, dtype=bool)
        self.acq_conf = AcqConf()

    def reset(self):
        self.next_settings = Settings()
        self.settings = Settings()
        self.time = 0
        self.no_render_till_sync = self._skip_wait_sync
        self.t_sync = 0
        self.nco_frequency = self.qcodes_settings.frequency or 0.0
        # Qblox sequencer has 3 different phase registers
        self.nco_phase_offset = 0.0
        self.relative_phase = 0.0
        self.delta_phase = 0.0
        # combined q1asm and qcodes.
        self.awg_offs = self.qcodes_settings.awg_offs.copy()
        self.awg_gain = self.qcodes_settings.awg_gain.copy()
        self.wave_start = 0
        self.waves_end = (0, 0)
        self.waves = (None, None)
        self.out0 = []
        self.out1 = []
        self.acq_integrations: list[AcqIntegration] = []
        self.marker_out = [list() for _ in range(4)]  # a list per marker
        self.acq_times = {i: [] for i in self.acquisitions}
        self.acq_buffer = AcqBuffer()
        self.acq_ttl_start = None
        self.fb_iq_conf = FeedbackIQConfig()
        self.fb_tb_conf = FeedbackTbConfig()
        self.fb_com_conf = FeedbackComConfig()
        self.mock_data = {}
        self.errors = set()
        self.latch_enabled = False
        self.latch_regs = np.zeros(15, dtype=np.uint16)
        self.thresholded_triggers = np.zeros(15, dtype=np.uint16)
        self.condition_enabled = False
        self.skip_rt = False
        self.else_wait = 0
        self.feedback_queue: list[FeedbackQueueEntry] = []
        self._trace(f"---Reset {self.name}---")

    @property
    def skip_wait_sync(self):
        return self._skip_wait_sync

    @skip_wait_sync.setter
    def skip_wait_sync(self, value):
        self._skip_wait_sync = value
        self.no_render_till_sync = self._skip_wait_sync
        self.t_sync = 0

    def gain_awg_path(self, gain, path):
        self.qcodes_settings.awg_gain[path] = gain

    def offset_awg_path(self, offset, path):
        self.qcodes_settings.awg_offs[path] = offset

    def set_nco_frequency(self, value):
        self.qcodes_settings.frequency = value

    def enable_paths(self, enabled_paths):
        self.enabled_paths = enabled_paths

    def set_waveforms(self, wavedict):
        self.wavedict_float = wavedict
        self.wavedict = {
            key: float2int16array(value)
            for key, value in wavedict.items()
        }
        # TODO do not raise exception, but set error on cluster
        max_index = max(wavedict.keys(), default=0)
        if max_index > Q1Configuration.MAX_NUM_WAVEFORMS:
            raise Exception(f"Too many waveforms: {max_index} > {Q1Configuration.MAX_NUM_WAVEFORMS}")
        size = sum(len(data) for data in wavedict.values())
        if size > Q1Configuration.WAVEFORM_MEM_SIZE:
            raise Exception(f"Too much waveform data: {size} > {Q1Configuration.WAVEFORM_MEM_SIZE}")

    def set_weights(self, weightsdict):
        self.acq_weights = weightsdict
        # TODO do not raise exception, but set error on cluster
        max_index = max(weightsdict.keys(), default=0)
        if max_index > Q1Configuration.MAX_NUM_WEIGHTS:
            raise Exception(f"Too many acquisition weights: {max_index} > {Q1Configuration.MAX_NUM_WEIGHTS}")

        size = sum(len(data) for data in weightsdict.values())
        if size > Q1Configuration.WEIGHTS_MEM_SIZE:
            raise Exception(f"Too much weights data {size} > {Q1Configuration.WEIGHTS_MEM_SIZE}")

    def set_acquisitions(self, acquisitions):
        self.acquisitions = acquisitions
        self.delete_acquisition_data_all()

    def set_trigger_count_threshold(self, addr, count):
        self.threshold_count[addr-1] = count

    def set_trigger_threshold_invert(self, addr, invert):
        self.threshold_invert[addr-1] = invert

    def get_trigger_count_threshold(self, addr):
        return self.threshold_count[addr-1]

    def get_trigger_threshold_invert(self, addr):
        return self.threshold_invert[addr-1]

    def set_integratrion_length_acq(self, value):
        self.acq_conf.length = value

    def set_thresholded_acq_rotation(self, value):
        self.acq_conf.rotation = value

    def set_thresholded_acq_threshold(self, value):
        self.acq_conf.threshold = value

    def set_thresholded_acq_trigger_en(self, value):
        self.acq_conf.trigger_en = value

    def set_thresholded_acq_trigger_addr(self, value):
        self.acq_conf.trigger_addr = value

    def set_thresholded_acq_trigger_invert(self, value):
        self.acq_conf.trigger_invert = value

    def set_ttl_acq_auto_bin_incr_en(self, value):
        self.ttl_acq_auto_bin_incr_en = value

    def set_mrk(self, value):
        self.next_settings.marker = value

    def set_freq(self, freq):
        self.next_settings.frequency = _freq2Hz(freq)

    def reset_ph(self):
        self.next_settings.reset_phase = True

    def set_ph(self, phase):
        self.next_settings.relative_phase = _phase2float(phase)

    def set_ph_delta(self, phase_delta):
        self.next_settings.phase_shift = _phase2float(phase_delta)

    def set_awg_gain(self, gain0, gain1):
        self.next_settings.awg_gain[:] = gain0, gain1

    def set_awg_offs(self, offset0, offset1):
        self.next_settings.awg_offs[:] = offset0, offset1

    @check_conditional(clear_latched_settings=True)
    def upd_param(self, wait_after):
        self._update_settings()
        self._render(wait_after)

    @check_conditional(clear_latched_settings=True)
    def play(self, wave0, wave1, wait_after):
        self._update_settings()
        if self.trace_enabled:
            self._trace(f'Play {wave0} {wave1}')
        if wave0 not in self.wavedict:
            self._error('AWG WAVE PLAYBACK INDEX INVALID PATH 0')
        elif wave1 not in self.wavedict:
            self._error('AWG WAVE PLAYBACK INDEX INVALID PATH 1')
        else:
            self.wave_start = self.time
            self.waves = (self.wavedict[wave0], self.wavedict[wave1])
            self.waves_end = (self.time + len(self.waves[0]),
                              self.time + len(self.waves[1]))
        self._render(wait_after)

    @check_conditional(clear_latched_settings=True)
    def acquire(self, acq_index, bin_index, wait_after):
        self._update_settings()
        if self.trace_enabled:
            self._trace(f'Acquire {acq_index} {bin_index} ({self.acq_conf.length} ns)')
        self._add_acquisition(acq_index, bin_index, self.acq_conf.length)
        self._render(wait_after)

    @check_conditional(clear_latched_settings=True)
    def acquire_weighted(self, acq_index, bin_index, weight0, weight1, wait_after):
        self._update_settings()
        if self.trace_enabled:
            self._trace(f'AcquireWeighted {acq_index} {bin_index} {weight0} {weight1}')
        if weight0 not in self.acq_weights:
            self._error('ACQ WEIGHT PLAYBACK INDEX INVALID PATH 0')
        elif weight1 not in self.acq_weights:
            self._error('ACQ WEIGHT PLAYBACK INDEX INVALID PATH 1')
        else:
            duration = max(
                len(self.acq_weights[weight0]),
                len(self.acq_weights[weight1])
            )
            self._add_acquisition(acq_index, bin_index, duration, weight0, weight1)
        self._render(wait_after)

    @check_conditional(clear_latched_settings=True)
    def acquire_ttl(self, acq_index, bin_index, enable, wait_after):
        self._update_settings()
        if self.trace_enabled:
            self._trace(f'Acquire TTL {acq_index} {bin_index} {enable}')
        if enable:
            if self.acq_ttl_start is not None:
                logger.error(f"{self.name}: ACQ TTL already enabled")
                self._error("SEQUENCE PROCESSOR RT EXEC ILLEGAL INSTRUCTION")
                return
            self.acq_ttl_start = self.time
            self.acq_ttl_acq_index = acq_index
            self.act_ttl_bin_index = bin_index
        else:
            if self.acq_ttl_start is None:
                logger.error(f"{self.name}: ACQ TTL not enabled")
                self._error("SEQUENCE PROCESSOR RT EXEC ILLEGAL INSTRUCTION")
                return
            # FIXME: use mock data. Generate events when time is incremented in _reader.
            # Use arguments from enable
            self._add_acquisition_ttl(
                self.acq_ttl_acq_index,
                self.act_ttl_bin_index,
                self.acq_ttl_start, self.time)
            self.acq_ttl_start = None
        self._render(wait_after)

    @check_conditional()
    def wait(self, time):
        if self.trace_enabled:
            self._trace(f'Wait {time}')
        self._render(time)

    def wait_sync(self, wait_after):
        self._trace(f"wait_sync {wait_after}")
        new_time = self._event_distributor.wait_sync_sequencer(self.name, self.time)
        self._trace(f"-- wait_sync waited: {new_time - self.time} + {wait_after}")
        sync_time = new_time - self.time
        self._render(wait_after, extra_time=sync_time)
        self.no_render_till_sync = False
        self.t_sync = self.time

    def set_cond(self, enable, mask, op, else_wait):
        # Update triggers
        self._process_events()
        op_names = ["OR", "NOR", "AND", "NAND", "XOR", "XNOR"]
        logger.debug(f'set_cond {enable}, {mask}, {op} ({op_names[op]}), {else_wait}')
        self.condition_enabled = enable
        self.else_wait = else_wait
        if not enable:
            self._trace('Cond disabled')
            self.condition_enabled = False
            self.skip_rt = False
            return

        self.condition_op = op
        # use numpy uint8 arrays to get array of bits
        self.condition_mask = np.unpackbits([np.uint8(mask >> 8), np.uint8(mask & 0xFF)])[:0:-1]
        self._evaluate_condition()

    def _else_wait(self, *args, **kwargs):
        self._render(self.else_wait)

    def set_latch_en(self, enable, wait_after):
        if self.trace_enabled:
            self._trace(f'Latch {"on" if enable else "off"}')
        self._process_events()
        self.latch_enabled = enable
        self._render(wait_after)

    def latch_rst(self, wait):
        if self.trace_enabled:
            self._trace(f'Latch reset {wait}')
        self._process_events()
        self.latch_regs[:] = 0
        self._update_trigger_thresholds()
        self._render(wait)

    def fb_acq_iq_id(self, event_id, wait_after):
        self.fb_iq_conf.event_id = event_id
        self._render(wait_after)

    def fb_acq_iq_shift(self, rshift, wait_after):
        self.fb_iq_conf.shift = rshift
        self._render(wait_after)

    def fb_acq_tb_id(self, event_id, wait_after):
        self.fb_tb_conf.event_id = event_id
        self._render(wait_after)

    def fb_acq_tb_cfg(self, write_combine, bit_pos, length, wait_after):
        self.fb_tb_conf.write_combine = write_combine
        self.fb_tb_conf.bit_pos = bit_pos
        self.fb_tb_conf.length = length
        self._render(wait_after)

    def fb_acq_tb_valid(self, valid, wait_after):
        self.fb_tb_conf.valid = valid
        self._render(wait_after)

    # def fb_acq_tb_extra(self, valid, data, wait_after):
    #     ... # Not implemented

    # def fb_acq_tb_mock(self, enable, valid, data, wait_after):
    #     ... # Not implemented
    #     self._render(wait_after)

    def fb_com_data(self, event_id, data, wait_after):
        conf = self.fb_com_conf
        n_ints = max(1, math.ceil(conf.length/4))
        event_data = [0]*n_ints
        i, shift = divmod(conf.bit_pos, 32)
        event_data[i] = (data << shift) & 0xFFFF_FFFF
        if shift > 0 and i < n_ints-1:
            event_data[i+1] = (data & 0xFFFF_FFFF) >> (32 - shift)
        self._event_distributor.fb_send(self.name, self.time, event_id, event_data, "q1", conf.write_combine)
        self._render(wait_after)

    def fb_com_cfg(self, write_combine, bit_pos, length, wait_after):
        self.fb_com_conf.write_combine = write_combine
        self.fb_com_conf.bit_pos = bit_pos
        self.fb_com_conf.length = length
        self._render(wait_after)

    # def fb_com_extra(self, valid, data, wait_after):
    #     ... # Not implemented

    def fb_event_pop(self) -> FeedbackQueueEntry | None:
        self._trace("fb_event_pop")
        self._process_events()
        try:
            self._trace(f"fb_event_pop {self.feedback_queue[0]}")
            return self.feedback_queue.pop(0)
        except IndexError:
            # self._event_distributor._print(self.name)
            self._trace("fb_event_pop->None")
            return None

    def sim_trigger(self, addr, value):
        self._process_trigger(TriggerEvent(self.time, 0, int(addr), int(value)))

    @property
    def max_render_time(self):
        return self._max_render_time

    @max_render_time.setter
    def max_render_time(self, value):
        self._max_render_time = int(value)

    def _error(self, msg, stop: bool = True):
        logger.error(f'{self.name}: {msg}')
        self.errors.add(msg)
        if stop:
            raise RealTimeError(msg)

    def _update_settings(self):
        new = self.next_settings
        old = self.settings

        if self.trace_enabled:
            msg = []
            if not np.array_equal(new.awg_gain, old.awg_gain):
                msg.append(f'awg_gain {new.awg_gain}')
            if not np.array_equal(new.awg_offs, old.awg_offs):
                msg.append(f'awg_offset {new.awg_offs}')
            if new.reset_phase:
                msg.append('reset_phase')
            if new.relative_phase is not None:
                msg.append(f'relative phase {new.relative_phase}')
            if new.phase_shift != 0.0:
                msg.append(f'add delta phase {new.phase_shift}')
            if new.marker != old.marker:
                msg.append(f'marker {new.marker:04b}')
            if len(msg) > 0:
                self._trace('Update: ' + '; '.join(msg))

        if new.reset_phase:
            self.nco_phase_offset = (-self.time * self.nco_frequency * 1e-9) % 1
            new.reset_phase = False
            # reset also resets the 2 other phase registers.
            self.relative_phase = 0.0
            self.delta_phase = 0.0
        if new.relative_phase is not None:
            self.relative_phase = new.relative_phase
            new.relative_phase = None
        if new.frequency is not None:
            phase = (self.nco_phase_offset + self.time * self.nco_frequency * 1e-9) % 1
            new_phase_offset = phase - (self.time * new.frequency * 1e-9) % 1
            self.nco_phase_offset = new_phase_offset
            self.nco_frequency = new.frequency
            new.frequency = None
        self.delta_phase += new.phase_shift
        new.phase_shift = 0.0
        if new.marker != old.marker:
            self._render_marker(old.marker, new.marker)
        if np.any(new.awg_offs != old.awg_offs):
            self.awg_offs = clip_sum(new.awg_offs, self.qcodes_settings.awg_offs)
        if np.any(new.awg_gain != old.awg_gain):
            self.awg_gain = clip_product(new.awg_gain, self.qcodes_settings.awg_gain)

        # copy marker, offset and gain
        self.settings = deepcopy(self.next_settings)

    def _clear_latched_settings(self): # ???
        pending = self.next_settings
        pending.reset_phase = False
        pending.phase_shift = 0.0
        pending.relative_phase = None
        pending.frequency = None

    def _render_marker(self, old_marker, new_marker):
        if self.no_render_till_sync:
            return
        for i in range(4):
            m = 1 << i
            m_old = (old_marker & m) != 0
            m_new = (new_marker & m) != 0
            if m_new != m_old:
                t = self.time - self.t_sync
                t_max = self.max_render_time - self.t_sync
                marker_out = self.marker_out[i]
                if self.time < t_max:
                    marker_out += [[t, m_old], [t, m_new]]
                elif marker_out[-1][0] < t_max:
                    # add final marker step
                    marker_out += [[t_max, m_old], [t_max, 0]]

    def _render(self, wait_time: int, extra_time: int = 0):
        if wait_time < 4:
            logger.error(f'{self.name}: wait_time ({wait_time} ns) must be >= 4 ns')
            self._error('SEQUENCE PROCESSOR RT EXEC ILLEGAL INSTRUCTION')
        if wait_time > 65535:
            logger.error(f'{self.name}: wait_time ({wait_time} ns) must be < 65535 ns')
            self._error('SEQUENCE PROCESSOR RT EXEC ILLEGAL INSTRUCTION')

        # extra time is added by sequencer synchronization.
        time = wait_time + extra_time

        t_start = self.time
        t_end = t_start + int(time)
        self.time = t_end

        if self.no_render_till_sync:
            return

        # stop rendering when there is too much data
        if t_start > self.max_render_time:
            return
        if t_end > self.max_render_time:
            t_end = int(self.max_render_time)

        t_render = t_end - t_start

        path = np.zeros((2, t_render), dtype=np.int16)
        path[:] = self.awg_offs[:, None]

        for i in range(2):
            if self.waves_end[i] > t_start:
                end = min(self.waves_end[i], t_end)
                data = self.waves[i][t_start-self.wave_start:end-self.wave_start]
                n = len(data)
                path[i][:n] = clip_sum(path[i][:n], (self.awg_gain[i] * data) >> 15)

        if self.mod_en_awg:
            t = np.arange(t_start, t_end)
            phase_offset = self.relative_phase + self.delta_phase
            phase = 2*np.pi*(phase_offset + self.nco_phase_offset + self.nco_frequency * 1e-9 * t)
            nco = np.exp(1j*phase)
            # Multiplication factor as specified when modulating.
            # Note: also in real mode applied to both paths.
            path = (path * np.sqrt(.5)).astype(np.int16)
            if not self.real_mode_en:
                data0 = nco.real*path[0] - nco.imag*path[1]
                if self.mixer_phase_offset_degree != 0.0:
                    phase_offset = self.mixer_phase_offset_degree/180*np.pi
                    nco *= np.exp(1j*phase_offset)
                data1 = nco.imag*path[0] + nco.real*path[1]
                if self.mixer_gain_ratio > 1.0:
                    data0 *= 1/self.mixer_gain_ratio
                if self.mixer_gain_ratio < 1.0:
                    data1 *= self.mixer_gain_ratio
                data0 = data0.astype(np.int16)
                data1 = data1.astype(np.int16)
            else:
                data0 = nco.real*path[0]
                data0 = data0.astype(np.int16) + path[1]
                data1 = None
        else:
            data0 = path[0]
            data1 = path[1]

        self.out0.append(data0)
        self.out1.append(data1)

    def _process_events(self):
        while event := self._event_distributor.get_event(self.name, self.time):
            logger.debug(f"Event: {event}  ({self.name}: {self.time})")
            if isinstance(event, FeedbackEvent):
                self._process_feedback_event(event)
            elif isinstance(event, TriggerEvent):
                self._process_trigger(event)
            else:
                raise Exception(f"Unknown event type {event}")

    def _process_feedback_event(self, fb_event: FeedbackEvent):
        for value in fb_event.values:
            self.feedback_queue.append(FeedbackQueueEntry(fb_event.event_core_time, fb_event.event_id, value))

    def _process_trigger(self, trigger: TriggerEvent):
        if not self.latch_enabled:
            return
        index = trigger.address-1
        self.latch_regs[index] += trigger.state
        self._trace(f'Latch reg {index} {trigger.state:+d} -> {self.latch_regs[index]}')

        if trigger.state:
            self._update_trigger_thresholds()

    def _update_trigger_thresholds(self):
        self.thresholded_triggers = (self.latch_regs >= self.threshold_count) ^ self.threshold_invert
        if self.condition_enabled:
            self._evaluate_condition()

    def _evaluate_condition(self):
        """
        Evaluate condition.
        This is done when conditions are being enabled and when triggers are received when condition is enabled.
        """
        state = self.thresholded_triggers & self.condition_mask
        op = self.condition_op

        if self.forced_condition_value is not None:
            # forced condition value is 1 bit
            state = self.forced_condition_value == 1
            match = state if op in [0, 2, 4] else not state
            logger.debug(f"Forced condition: {match} ({self.name}: {self.time})")
            self._trace(f'Cond {match} {state}')
            self.skip_rt = not match
            return

        bits_set = np.sum(state)
        bits_mask = np.sum(self.condition_mask)
        if op == 0:  # OR
            match = bits_set != 0
        elif op == 1:  # NOR
            match = bits_set == 0
        elif op == 2:  # AND
            match = bits_set == bits_mask
        elif op == 3:  # NAND
            match = bits_set != bits_mask
        elif op == 4:  # XOR
            match = (bits_set % 2) == 1
        elif op == 5:  # XNOR
            match = (bits_set % 2) == 0
        else:
            raise Exception(f'Unknown operator {op}')
        # logger.debug(f'latches:     {self.latch_regs}')
        # logger.debug(f'thresholded: {self.thresholded_triggers}')
        # logger.debug(f'mask:        {self.condition_mask}')
        # logger.debug(f'state:       {state}')
        # logger.debug(f'cond:        {match}')
        self._trace(f'Cond {match} {state}')
        self.skip_rt = not match
        logger.debug(f"Evaluate condition: {match} ({self.name}: {self.time})")

    def _get_acq_data(self, acq_index, default):
        mock_data_iter = self.mock_data.get(acq_index, None)
        if mock_data_iter is None:
            return (default, default)
        else:
            try:
                value = next(mock_data_iter)
                if isinstance(value, complex):
                    return (value.real, value.imag)
                if isinstance(value, Number):
                    return (value, value)
                if isinstance(value, (AbcSequence, np.ndarray)):
                    return (value[0], value[1])
                raise ValueError(f"Incompatible mock data {value}")
            except StopIteration:
                logger.error(f'{self.name}: OUT OF MOCK DATA')
                return (0, 0)

    def delete_acquisition_data_all(self):
        self.acq_count = {}
        self.acq_data = {}
        self.acq_thresholded = {}
        for index in self.acquisitions:
            self.delete_acquisition_data(index)

    def delete_acquisition_data(self, index):
        num_bins = self.acquisitions[index]
        self.acq_count[index] = np.zeros(num_bins, dtype=int)
        self.acq_data[index] = np.full((num_bins, 2), np.nan)
        self.acq_thresholded[index] = np.full(num_bins, np.nan)

    def _add_acquisition(self, acq_index: int, bin_index: int, duration: int,
                         weight0: int | None = None,
                         weight1: int | None = None):
        t = self.time
        t_end = t + duration
        if acq_index not in self.acquisitions:
            self._error('ACQ INDEX INVALID')
            return
        self.acq_times[acq_index].append((t - self.t_sync, bin_index))
        self.acq_integrations.append(AcqIntegration(t-self.t_sync, t_end-self.t_sync, weight0, weight1))
        bin_size = self.acquisitions[acq_index]
        if bin_index >= bin_size:
            self._error('ACQ BIN INDEX INVALID')
        if not self.acq_buffer.add(t):
            self._error('ACQ BINNING FIFO ERROR', stop=False)
            return
        acq_conf = self.acq_conf
        value = self._get_acq_data(acq_index, t/1e6)
        angle = acq_conf.rotation/180*np.pi
        rot_value = value[0]*np.cos(angle) + value[1]*np.sin(angle)
        state = rot_value >= acq_conf.threshold
        self._trace(f'Acq result {state}, {rot_value}, {acq_conf.threshold}')

        if self.acq_count[acq_index][bin_index] == 0:
            self.acq_data[acq_index][bin_index] = value
            self.acq_thresholded[acq_index][bin_index] = state
        else:
            self.acq_data[acq_index][bin_index] += value
            self.acq_thresholded[acq_index][bin_index] += state
        self.acq_count[acq_index][bin_index] += 1

        if acq_conf.trigger_en:
            if self.acq_trigger_value is None:
                trigger_state = state ^ acq_conf.trigger_invert
            else:
                trigger_state = self.acq_trigger_value

            self._event_distributor.emit_trigger(self.name, t_end, acq_conf.trigger_addr, trigger_state)
            self._trace(f'Trigger {acq_conf.trigger_addr} {t_end} {trigger_state}')

        # Always sent after fixed integration time!
        event_time = self.time + self.acq_conf.length
        # TB is sent before IQ.
        fb_tb_conf = self.fb_tb_conf
        if fb_tb_conf.event_id > 0:
            data = state + (fb_tb_conf.valid << 1)
            n_ints = max(1, math.ceil(fb_tb_conf.length/4))
            event_data = [0]*n_ints
            i, shift = divmod(fb_tb_conf.bit_pos, 32)
            event_data[i] = (data << shift) & 0xFFFF_FFFF
            if shift > 0 and i + 1 < n_ints:
                event_data[i+1] = (data & 0xFFFF_FFFF) >> (32 - shift)
            self._event_distributor.fb_send(self.name, event_time, fb_tb_conf.event_id, event_data, "tb",
                                            fb_tb_conf.write_combine)
        fb_iq_conf = self.fb_iq_conf
        if fb_iq_conf.event_id > 0:
            shift = fb_iq_conf.shift
            iq_values = [(int(v * 2**12) >> shift) & 0xFFFF_FFFF for v in value]
            event_data = iq_values
            self._event_distributor.fb_send(self.name, event_time, fb_iq_conf.event_id, event_data, "iq", False)

    def _add_acquisition_ttl(self, acq_index, bin_index, start, stop):
        if acq_index not in self.acquisitions:
            self._error('ACQ INDEX INVALID')
        self.acq_times[acq_index].append((start - self.t_sync, bin_index))
        self.acq_integrations.append(AcqIntegration(start-self.t_sync, stop-self.t_sync))
        bin_size = self.acquisitions[acq_index]
        if bin_index >= bin_size:
            self._error('ACQ BIN INDEX INVALID')
            return
        # FIXME: This is not correct. Every ttl trigger should be accounted.
        if not self.acq_buffer.add(start):
            self._error('ACQ BINNING FIFO ERROR', stop=False)
            return
        # TODO: add mock data
        # Just add 5 counts for every ttl acquisition
        n = 5
        bin_offset = 0
        for i in range(n):
            if bin_index + bin_offset < bin_size:
                self.acq_count[acq_index][bin_index+bin_offset] += 1
            # TODO set acq_data.
            if self.ttl_acq_auto_bin_incr_en:
                bin_offset += 1
        acq_conf = self.acq_conf
        if acq_conf.trigger_en:
            t_end = stop
            if self.acq_trigger_value is None:
                # Always generate a trigger
                trigger_state = True
            else:
                trigger_state = self.acq_trigger_value
            # TODO: use mock data to generate multiple triggers in interval.
            self._event_distributor.emit_trigger(self.name, t_end, acq_conf.trigger_addr, trigger_state)
            self._trace(f'Trigger {acq_conf.trigger_addr} {t_end} {trigger_state}')

    def _trace(self, msg):
        if self.trace_enabled:
            print(f'{self.time:-6} {msg}')

    def get_output(self, v_max, t_min=None, t_max=None,
                   analogue_filter=False, output_frequency=4e9):
        def time_window(out, t_min, t_max):
            if t_max is not None:
                out = out[:t_max]
            if t_min is not None:
                out = out[t_min:]
            return out

        if analogue_filter:
            _filter = self._get_analogue_filter(output_frequency)

        scaling = v_max/2**15
        t_end = self.time - self.t_sync
        if t_end > self.max_render_time:
            max_ms = self.max_render_time / 1e6
            t_end = self.max_render_time
            print(f'{self.name}: Rendering truncated at {max_ms:3.1f} ms. Total time: {self.time/1e6:4.1f} ms')

        t_min = t_min if t_min is not None else 0
        t_max = min(t_max, t_end) if t_max is not None else t_end
        t_min = int(t_min + 0.5)
        t_max = int(t_max + 0.5)

        output = {}

        for i, enabled in enumerate(self.enabled_paths):
            if not enabled:
                continue
            label = "IQ"[i]
            out = [self.out0, self.out1][i]
            if len(out) > 0:
                out = scaling * np.concatenate(out)
            else:
                out = np.zeros(1)
            out = time_window(out, t_min, t_max)
            if analogue_filter:
                sr = _filter.sr
                out = _filter.apply_filter(out)
            else:
                sr = 1
            output[label] = SampledOutput(t_min, t_max, sr, out)

        for i, m_list in enumerate(self.marker_out):
            if len(m_list) == 0:
                continue
            label = f'M{i+1}'
            points = [[0, 0]]
            points += m_list
            points.append([t_end, 0])
            output[label] = MarkerOutput(t_min, t_max, points)
        return output

    @classmethod
    def _get_analogue_filter(cls, output_frequency):
        if cls._analogue_filter is None or cls._analogue_filter.output_frequency != output_frequency:
            cls._analogue_filter = AnalogueFilter("QCM", output_frequency=output_frequency)
        return cls._analogue_filter

    def set_mock_data(self, acq_index, data: Iterable[Sequence[float]]):
        self.mock_data[acq_index] = iter(data)

    def get_acquisition_data(self):
        return (self.acq_count, self.acq_data, self.acq_thresholded)

    def get_acquisition_list(self):
        return self.acq_times

    def get_acquisition_windows(self) -> list[tuple[NDArray, NDArray, NDArray]]:
        """Return acquisition integration windows.

        Returns:
            list with (time, I-window, Q-window)
        """
        windows = []
        for acq_int in self.acq_integrations:
            # Add 0,0 before and after window
            t = np.arange(acq_int.start-1, acq_int.stop+1)
            i = np.zeros(len(t))
            q = np.zeros(len(t))
            if acq_int.weight0 is not None:
                w0 = self.acq_weights[acq_int.weight0]
                w1 = self.acq_weights[acq_int.weight1]
                i[1: len(w0)+1] = w0
                q[1: len(w1)+1] = w1
            else:
                i[1: -1] = 1
                q[1: -1] = 1
            windows.append((t, i, q))
        return windows


class AcqBuffer:
    def __init__(self):
        self.buffer = []
        self.write_ready = 0

    def add(self, time):
        b = self.buffer
        while len(b) and self.write_ready <= time:
            acq = b.pop(0)
            write_start = max(acq, self.write_ready)
            self.write_ready = write_start + 300 # TODO @@@ update for v1.0.0
        overflow = len(b) > 7
        if not overflow:
            b.append(time)
        return not overflow
