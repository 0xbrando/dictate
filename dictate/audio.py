from __future__ import annotations

import io
import logging
import math
import queue
import struct
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from dictate import smart_mic

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from dictate.config import AudioConfig, ToneConfig, VADConfig

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_PRE_ROLL_SAMPLES = 4000
FADE_DURATION_SECONDS = 0.008
MIN_CHUNK_DURATION_SECONDS = 0.20
INT16_MAX = 32767.0
RMS_EPSILON = 1e-12
AUDIO_CLIP_MIN = -1.0
AUDIO_CLIP_MAX = 1.0
FIRST_CHANNEL_INDEX = 0
# A stalled driver must not hold up the shortcut listener indefinitely.
RELEASE_DRAIN_TIMEOUT_S = 0.18
FINISH_WORD_S = 0.20
FINISH_WORD_TIMEOUT_S = 0.25


@dataclass
class AudioDevice:
    index: int
    name: str
    is_default: bool = False

    def __str__(self) -> str:
        marker = " (DEFAULT)" if self.is_default else ""
        return f"[{self.index}] {self.name}{marker}"


def list_input_devices() -> list[AudioDevice]:
    with smart_mic.device_lock:
        devices = sd.query_devices()
        default_input = sd.default.device[FIRST_CHANNEL_INDEX]

    input_devices = []
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:  # type: ignore[index]
            input_devices.append(
                AudioDevice(
                    index=i,
                    name=dev["name"],  # type: ignore[index]
                    is_default=(i == default_input),
                )
            )
    return input_devices


def get_device_name(device_id: int | None) -> str:
    if device_id is not None:
        info = sd.query_devices(device_id)
        return info["name"]  # type: ignore[index,return-value]

    default_id = sd.default.device[FIRST_CHANNEL_INDEX]
    if default_id < 0:
        return "(no input device found)"
    info = sd.query_devices(default_id)
    return info["name"]  # type: ignore[index,return-value]


_tone_lock = threading.Lock()
_tone_player = None


def _device_property(default_device: int, selector: int) -> int:
    import CoreAudio as ca

    value = ca.kAudioObjectSystemObject
    for key in (default_device, selector):
        address = ca.AudioObjectPropertyAddress(key, ca.kAudioObjectPropertyScopeGlobal, 0)
        status, size, data = ca.AudioObjectGetPropertyData(value, address, 0, b"", 4, None)
        if status or size != 4:
            raise ValueError("Unavailable audio property")
        value = int.from_bytes(data, "little")
    return value


def _output_active() -> bool:
    try:
        import CoreAudio as ca
        return bool(_device_property(ca.kAudioHardwarePropertyDefaultOutputDevice,
                                     ca.kAudioDevicePropertyDeviceIsRunningSomewhere))
    except (ImportError, AttributeError, TypeError, ValueError, OSError):
        return False


def _bluetooth_device(*, input_device: bool) -> bool:
    """Read the current default transport without starting an audio stream."""
    try:
        import CoreAudio as ca
        selector = (ca.kAudioHardwarePropertyDefaultInputDevice if input_device
                    else ca.kAudioHardwarePropertyDefaultOutputDevice)
        transport = _device_property(selector, ca.kAudioDevicePropertyTransportType)
        return transport in (ca.kAudioDeviceTransportTypeBluetooth,
                             ca.kAudioDeviceTransportTypeBluetoothLE)
    except (ImportError, AttributeError, TypeError, ValueError, OSError):
        return False


def bluetooth_input() -> bool:
    return _bluetooth_device(input_device=True)


def _bluetooth_output() -> bool:
    return _bluetooth_device(input_device=False)


def _play_cue(tone: "NDArray", sample_rate: int) -> None:
    """Mix the cue through macOS without opening a PortAudio output stream."""
    if _bluetooth_output():
        return
    import objc
    from AVFoundation import AVAudioPlayer
    from Foundation import NSData

    global _tone_player
    with objc.autorelease_pool(), io.BytesIO() as buf:
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, sample_rate, 0, "NONE", "NONE"))
            wav.writeframes((np.clip(tone, -1, 1) * INT16_MAX).astype("<i2").tobytes())
        data = NSData.dataWithBytes_length_(buf.getvalue(), buf.tell())
        player, _ = AVAudioPlayer.alloc().initWithData_error_(data, None)
        if player and player.play():
            _tone_player = player  # Keep the asynchronous player alive through the cue.


def play_tone(
    config: "ToneConfig",
    frequency_hz: int,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> None:
    if not config.enabled:
        return

    sr = sample_rate
    style = getattr(config, "style", "simple")
    vol = config.volume

    synthesizers = {
        "soft_pop": _synth_soft_pop,
        "chime": _synth_chime,
        "warm": _synth_warm,
        "click": _synth_click,
        "marimba": _synth_marimba,
    }

    synth = synthesizers.get(style)
    if synth is not None:
        tone = synth(frequency_hz, vol, sr)
    else:
        tone = _synth_simple(frequency_hz, config.duration_s, vol, sr)

    def _play() -> None:
        if not _tone_lock.acquire(blocking=False):
            return  # another tone in progress — skip rather than queue
        try:
            # Check before creating our player. Adjust only the cue, never the output device.
            softer = style == "soft_pop" and _output_active()
            _play_cue(tone * 0.32 if softer else tone, sr)
        except Exception:
            logger.debug("Tone playback failed, skipping (cosmetic)")
        finally:
            _tone_lock.release()

    threading.Thread(target=_play, daemon=True).start()


def _synth_simple(freq: int, duration_s: float, vol: float, sr: int) -> "NDArray":
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    tone = np.sin(2.0 * np.pi * freq * t) * vol
    fade = max(1, int(FADE_DURATION_SECONDS * sr))
    if fade * 2 < n:
        w = np.ones(n, dtype=np.float32)
        w[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
        w[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
        tone *= w
    return tone


def _synth_soft_pop(freq: int, vol: float, sr: int) -> "NDArray":
    n = int(sr * 0.06)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.exp(-t * 60)
    tone = np.sin(2.0 * np.pi * freq * t) * env * vol
    fade_in = min(int(sr * 0.002), n)
    tone[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)
    return tone


def _synth_chime(freq: int, vol: float, sr: int) -> "NDArray":
    n = int(sr * 0.10)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.exp(-t * 25)
    tone = (
        np.sin(2.0 * np.pi * freq * t) * 0.7
        + np.sin(2.0 * np.pi * freq * 2 * t) * 0.2
        + np.sin(2.0 * np.pi * freq * 3 * t) * 0.1
    ) * env * vol * 0.8
    fade_in = min(int(sr * 0.003), n)
    tone[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)
    return tone


def _synth_warm(freq: int, vol: float, sr: int) -> "NDArray":
    n = int(sr * 0.08)
    t = np.arange(n, dtype=np.float32) / sr
    attack = min(int(sr * 0.004), n)
    env = np.exp(-t * 30)
    env[:attack] *= np.linspace(0, 1, attack, dtype=np.float32)
    tone = (
        np.sin(2.0 * np.pi * freq * t) * 0.55
        + np.sin(2.0 * np.pi * freq * 2.0 * t) * 0.25
        + np.sin(2.0 * np.pi * freq * 3.0 * t) * 0.12
        + np.sin(2.0 * np.pi * freq * 4.0 * t) * 0.08
    ) * env * vol * 0.8
    return tone


def _synth_click(freq: int, vol: float, sr: int) -> "NDArray":
    n = int(sr * 0.015)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.exp(-t * 250)
    rng = np.random.default_rng(42)
    noise = rng.uniform(-1, 1, n).astype(np.float32)
    tone = (
        np.sin(2.0 * np.pi * freq * t) * 0.6 + noise * 0.4
    ) * env * vol * 0.5
    return tone


def _synth_marimba(freq: int, vol: float, sr: int) -> "NDArray":
    n = int(sr * 0.10)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.exp(-t * 25)
    attack = min(int(sr * 0.002), n)
    env[:attack] *= np.linspace(0, 1, attack, dtype=np.float32)
    tone = (
        np.sin(2.0 * np.pi * freq * t) * 0.6
        + np.sin(2.0 * np.pi * freq * 3.98 * t) * 0.15
        + np.sin(2.0 * np.pi * freq * 2.01 * t) * 0.2
        + np.sin(2.0 * np.pi * freq * 9.1 * t) * 0.05
    ) * env * vol * 0.8
    return tone


@dataclass
class VADState:
    in_speech: bool = False
    last_speech_time: float = 0.0
    pre_roll: deque = field(default_factory=lambda: deque(maxlen=DEFAULT_PRE_ROLL_SAMPLES))
    current_chunk: list["NDArray[np.float32]"] = field(default_factory=list)

    def reset(self, pre_roll_samples: int) -> None:
        self.in_speech = False
        self.last_speech_time = 0.0
        self.pre_roll = deque(maxlen=pre_roll_samples)
        self.current_chunk = []


def _selected_buffer_frames(device: int) -> int:
    """PortAudio indexes and Core Audio IDs differ. Require a unique exact match."""
    import CoreAudio as ca

    name = sd.query_devices(device)["name"]
    if not isinstance(name, str) or not name:
        return 0

    def read(obj, selector, capacity):
        address = ca.AudioObjectPropertyAddress(selector, ca.kAudioObjectPropertyScopeGlobal, 0)
        status, size, data = ca.AudioObjectGetPropertyData(obj, address, 0, b"", capacity, None)
        return data[:size] if not status and 0 < size <= capacity else b""

    ids = read(ca.kAudioObjectSystemObject, ca.kAudioHardwarePropertyDevices, 4096)
    if len(ids) % 4:
        return 0
    matches = [obj for obj, in struct.iter_unpack("=I", ids)
               if read(obj, ca.kAudioDevicePropertyDeviceName, 1024).rstrip(b"\0") == name.encode()]
    if len(matches) != 1:
        return 0
    data = read(matches[0], ca.kAudioDevicePropertyBufferFrameSize, 4)
    return int.from_bytes(data, "little") if len(data) == 4 else 0


def _input_buffer(device: int | None) -> dict[str, int]:
    """Match the actual input's current Core Audio buffer on each open."""
    try:
        import CoreAudio as ca

        if device is not None and device != sd.default.device[0]:
            frames = _selected_buffer_frames(device)
        else:
            frames = _device_property(ca.kAudioHardwarePropertyDefaultInputDevice,
                                      ca.kAudioDevicePropertyBufferFrameSize)
        if 32 <= frames <= 2048:
            # PortAudio rounds the host buffer up to a multiple of the callback size.
            return {"blocksize": frames, "latency": 0}
    except (ImportError, AttributeError, TypeError, ValueError, OSError, IndexError, sd.PortAudioError):
        logger.debug("Could not read the mic buffer, using configured block size")
    return {}


class AudioCapture:
    def __init__(
        self,
        audio_config: "AudioConfig",
        vad_config: "VADConfig",
        on_chunk_ready: Callable[["NDArray[np.int16]"], None],
    ) -> None:
        self._audio_config = audio_config
        self._vad_config = vad_config
        self._on_chunk_ready = on_chunk_ready

        self._input_rate = audio_config.sample_rate
        self._tail_deadline: float | None = None
        self._last_adc_end: float | None = None
        self._drain_reason = "timeout"
        self._stream: sd.InputStream | None = None
        self._recording = False
        self._recording_started_at = 0.0
        self._current_rms: float = 0.0
        # Silence finalization re-enters the capture lock from the packet worker.
        self._lock = threading.RLock()
        self._stopping = False
        self._release_time: float | None = None
        self._drained = threading.Event()
        self._packets: queue.SimpleQueue = queue.SimpleQueue()
        self._processor: threading.Thread | None = None

        pre_roll_samples = int(vad_config.pre_roll_s * audio_config.sample_rate)
        self._vad = VADState(pre_roll=deque(maxlen=pre_roll_samples))

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def current_rms(self) -> float:
        return self._current_rms

    @property
    def recording_duration(self) -> float:
        if not self._recording:
            return 0.0
        return time.time() - self._recording_started_at

    def start(self, *, mic: smart_mic.Mic | None = None) -> None:
        with self._lock:
            if self._recording or self._stopping:
                return
            self._recording = True
            self._last_adc_end = None
            self._input_rate = self._audio_config.sample_rate
            self._drain_reason = "timeout"
            self._recording_started_at = time.time()
            pre_roll_samples = int(
                self._vad_config.pre_roll_s * self._audio_config.sample_rate
            )
            self._vad.reset(pre_roll_samples)

        self._packets = queue.SimpleQueue()
        if mic is None:
            self._start_stream()
        else:
            self._start_stream(mic)
        self._processor = threading.Thread(target=self._consume_packets, args=(self._packets,),
                                           name="Dictate capture", daemon=True)
        self._processor.start()

    def stop(self, *, finish_word: bool = False) -> float:
        """Drain through release, or through the explicitly enabled short tail."""
        with self._lock:
            if not self._recording or self._stopping:
                return 0.0
            self._stopping = True
            released = time.monotonic()
            self._tail_deadline = released + FINISH_WORD_S if finish_word else None
            duration = time.time() - self._recording_started_at
            # Stream.time and inputBufferAdcTime share the same PortAudio clock.
            # A device may still owe us several buffers at key-up.
            try:
                cutoff = self._stream.time if self._stream is not None else None
            except (AttributeError, OSError, sd.PortAudioError):
                cutoff = None
            self._drained.clear()
            if isinstance(cutoff, (int, float)) and math.isfinite(cutoff) and cutoff > 0:
                self._release_time = cutoff + (FINISH_WORD_S if finish_word else 0.0)
            else:
                cutoff = None
                self._drain_reason = "no stream clock"

        if cutoff is not None or finish_word:
            budget = FINISH_WORD_TIMEOUT_S if finish_word else RELEASE_DRAIN_TIMEOUT_S
            self._drained.wait(max(0.0, released + budget - time.monotonic()))

        # Only packets delivered before this sentinel can be processed. This
        # also preserves already queued speech if the driver lacks a clock.
        self._packets.put(None)
        self._recording = False
        drain_ms = round(1000 * (time.monotonic() - released))
        self._stop_stream()
        if self._processor is not None:
            self._processor.join()
            self._processor = None
        self._packets = queue.SimpleQueue()
        # Numeric timing only. Unknown timestamps must not masquerade as success.
        tail_ms = (round(1000 * (self._last_adc_end - cutoff))
                   if self._last_adc_end is not None and cutoff is not None else None)
        logger.info("Input release rate=%d wait_ms=%d tail_ms=%s reason=%s",
                    self._input_rate, drain_ms, tail_ms, self._drain_reason)
        try:
            self._finalize_chunk(force=True)
        finally:
            with self._lock:
                self._stopping = False
                self._release_time = None
                self._tail_deadline = None
        return duration

    def _open_input(self, device: int | None, *, mic: smart_mic.Mic | None = None) -> None:
        if mic is not None:
            options = {"blocksize": mic.frames, "latency": 0} if 32 <= mic.frames <= 4096 else {}
        else:
            options = _input_buffer(device)
        target = self._audio_config.sample_rate
        rates = [target]
        # On a 48 kHz mic, 512 native frames take 10.7 ms. Asking PortAudio
        # for 512 frames at 16 kHz batches three device periods per callback.
        if mic is not None:
            if target == DEFAULT_SAMPLE_RATE and mic.rate in (32000, 44100, 48000, 88200, 96000):
                rates.insert(0, mic.rate)
        elif options and device is not None and target == DEFAULT_SAMPLE_RATE:
            try:
                if sd.query_devices(device, "input")["default_samplerate"] == 48_000:
                    rates.insert(0, 48_000)
            except (KeyError, IndexError, TypeError, ValueError, OSError, sd.PortAudioError):
                pass
        for rate in rates:
            self._input_rate = rate
            self._vad.reset(int(self._vad_config.pre_roll_s * rate))
            try:
                stream = sd.InputStream(
                    samplerate=rate,
                    channels=self._audio_config.channels,
                    dtype="float32",
                    device=device,
                    callback=self._audio_callback,
                    **(options or {"blocksize": self._audio_config.block_size}),
                )
                try:
                    if mic is not None:
                        smart_mic.verify_stream(stream, mic)
                    stream.start()
                except Exception:
                    stream.close()
                    raise
            except (sd.PortAudioError, ValueError, OSError):
                if rate == target:
                    raise
                # Retry the same microphone at the old rate first. Discard
                # any startup packets whose sample clock no longer applies.
                self._packets = queue.SimpleQueue()
                continue
            self._stream = stream
            return

    def _start_stream(self, mic: smart_mic.Mic | None = None) -> None:
        device = self._audio_config.device_id
        try:
            if mic is not None:
                self._open_input(mic.index, mic=mic)
            else:
                self._open_input(device)
        except Exception as e:
            if mic is None and device is not None and not bluetooth_input():
                logger.warning("Device %s failed (%s), falling back to system default", device, e)
                try:
                    self._open_input(None)
                    return
                except Exception as fallback_err:
                    logger.error("System default device also failed: %s", fallback_err)
            logger.error("Failed to start audio stream: %s", e)
            self._stream = None
            with self._lock:
                self._recording = False
            raise

    def _stop_stream(self) -> None:
        if self._stream:
            try:
                self._stream.stop()
            except Exception as e:
                logger.warning("Error stopping audio stream: %s", e)
            try:
                self._stream.close()
            except Exception as e:
                logger.warning("Error closing audio stream: %s", e)
            finally:
                self._stream = None

    def _audio_callback(
        self,
        indata: "NDArray[np.float32]",
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        # The driver reuses its buffers. Copy just the channel and timestamp,
        # then return without waiting for a lock, logging, VAD or model work.
        self._packets.put((indata[:, FIRST_CHANNEL_INDEX].copy(),
                           getattr(time_info, "inputBufferAdcTime", None), status, time.monotonic()))

    def _consume_packets(self, packets: queue.SimpleQueue) -> None:
        while (packet := packets.get()) is not None:
            try:
                self._handle_packet(*packet)
            except Exception:
                logger.exception("Error processing microphone buffer")

    def _handle_packet(self, audio: NDArray[np.float32], start: float | None,
                       status: sd.CallbackFlags, delivered: float | None = None) -> None:
        if status:
            # Handle specific callback flags
            if status.input_overflow:
                logger.warning("Audio input overflow - samples dropped due to slow processing")
            if status.input_underflow:
                logger.warning("Audio input underflow - device may be disconnecting")
            if status.priming_output:
                logger.debug("Audio output priming (expected during startup)")
            # Log the full status for debugging
            if not (status.input_overflow or status.input_underflow):
                logger.warning("Audio callback status: %s", status)

        with self._lock:
            cutoff = self._release_time
            if not isinstance(start, (int, float)) or not math.isfinite(start) or start <= 0:
                start = None
            if self._stopping and self._drained.is_set():
                return
            if cutoff is not None and start is not None:
                remaining = round((cutoff - start) * self._input_rate)
                if remaining <= len(audio):
                    self._drain_reason = "cutoff"
                    self._drained.set()
                    if remaining <= 0:
                        return
                    audio = audio[:remaining]
            elif self._tail_deadline is not None:
                # Some devices do not timestamp input buffers. Only keep a
                # whole buffer if it was already delivered by the deadline.
                self._drain_reason = "delivery clock"
                if delivered is None or delivered > self._tail_deadline:
                    self._drained.set()
                    return
            elif cutoff is not None:
                self._drain_reason = "missing ADC clock"
                self._drained.set()
                return
            self._last_adc_end = start + len(audio) / self._input_rate if start is not None else None
            self._process_audio_block(audio)

    def _process_audio_block(self, audio: "NDArray[np.float32]") -> None:
        now = time.time()

        with self._lock:
            if not self._recording and not self._stopping:
                return

            rms = float(np.sqrt(np.mean(audio * audio) + RMS_EPSILON))
            self._current_rms = rms
            is_speech = rms >= self._vad_config.rms_threshold

            if is_speech:
                self._vad.last_speech_time = now
                if not self._vad.in_speech:
                    self._vad.in_speech = True
                    logger.info("Speech detected")
                    if self._vad.pre_roll:
                        pre_audio = np.array(self._vad.pre_roll, dtype=np.float32)
                        self._vad.current_chunk.append(pre_audio)
                self._vad.current_chunk.append(audio)
            else:
                if self._vad.in_speech:
                    self._vad.current_chunk.append(audio)
                    silence_duration = now - self._vad.last_speech_time
                    if silence_duration >= self._vad_config.silence_timeout_s:
                        self._finalize_chunk(force=False)
                        self._vad.in_speech = False
            # During continuous speech the chunk already owns these samples.
            # Preserve only idle audio for the next onset, never replay a chunk.
            if self._vad.in_speech:
                self._vad.pre_roll.clear()
            else:
                self._vad.pre_roll.extend(audio.tolist())

    def _finalize_chunk(self, force: bool) -> None:
        with self._lock:
            if not self._vad.current_chunk:
                return
            # Snapshot and clear under lock to prevent callback thread from
            # appending to the chunk list while we're concatenating.
            chunks = self._vad.current_chunk
            self._vad.current_chunk = []

        chunk = np.concatenate(chunks).astype(np.float32)
        if self._input_rate != self._audio_config.sample_rate:
            # Filter the whole utterance once, preserving phase across input
            # buffers (512 is not a multiple of three).
            chunk = resample_poly(chunk, self._audio_config.sample_rate, self._input_rate)
        chunk = np.clip(chunk, AUDIO_CLIP_MIN, AUDIO_CLIP_MAX)
        chunk_i16 = (chunk * INT16_MAX).astype(np.int16)

        duration_s = len(chunk_i16) / self._audio_config.sample_rate

        if duration_s < MIN_CHUNK_DURATION_SECONDS and not force:
            logger.debug("Skipping short chunk (%.2fs)", duration_s)
            return

        self._on_chunk_ready(chunk_i16)
