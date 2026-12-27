"""Mic release and output routing, using a simulated input clock. No audio devices opened."""
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from dictate import audio
from dictate.config import AudioConfig, ToneConfig, VADConfig


class Stream:
    def __init__(self, release):
        self.release = release
        self.stopping = threading.Event()
        self.closed = False

    @property
    def time(self):
        self.stopping.set()
        return self.release

    def stop(self):
        self.stopping.set()

    def close(self):
        self.closed = True


def recording(release=100.0):
    chunks = []
    capture = audio.AudioCapture(AudioConfig(), VADConfig(), chunks.append)
    stream = Stream(release)
    with patch.object(capture, "_start_stream"):
        capture.start()
    capture._stream = stream
    return capture, stream, chunks


def send(capture, when, values):
    data = np.asarray(values, np.float32).reshape(-1, 1)
    capture._audio_callback(data, len(data), SimpleNamespace(inputBufferAdcTime=when), None)


def test_cut_at_release_not_at_last_delivered_buffer():
    cap, stream, chunks = recording()
    send(cap, 99.91, [0.125] * 480)
    result = []
    worker = threading.Thread(target=lambda: result.append(cap.stop()))
    worker.start()
    assert stream.stopping.wait(1)
    # Two delayed packets precede release. The third straddles it.
    send(cap, 99.94, [0.25] * 480)
    send(cap, 99.97, [0.5] * 320)
    send(cap, 99.99, [0.75] * 160 + [-0.75] * 320)
    send(cap, 100.02, [-0.75] * 480)
    worker.join(1)
    assert not worker.is_alive() and stream.closed and len(result) == 1
    assert len(chunks) == 1
    expected = np.array([0.125] * 480 + [0.25] * 480 + [0.5] * 320 + [0.75] * 160)
    np.testing.assert_array_equal(chunks[0], (expected * 32767).astype(np.int16))
    assert cap.stop() == 0 and len(chunks) == 1


def test_release_during_silence_never_replays_an_earlier_chunk():
    cap, stream, chunks = recording()
    cap._handle_packet(np.full(16000, 0.4, np.float32), 97, None)
    cap._vad.last_speech_time -= 3
    cap._handle_packet(np.zeros(480, np.float32), 99.95, None)
    assert len(chunks) == 1
    worker = threading.Thread(target=cap.stop)
    worker.start()
    assert stream.stopping.wait(1)
    send(cap, 99.98, [0] * 320 + [1] * 160)
    worker.join(1)
    assert not worker.is_alive() and len(chunks) == 1 and stream.closed


@pytest.mark.parametrize("clock", [0, float("nan"), None, 100.0])
def test_missing_clock_or_stalled_microphone_never_hangs(clock):
    cap, stream, chunks = recording(clock)
    send(cap, 99.8, [0.5] * 480)
    started = time.monotonic()
    duration = cap.stop()
    assert time.monotonic() - started < 0.5
    assert duration < 0.1 and len(chunks) == 1 and stream.closed


@pytest.mark.parametrize("bad_time", [None, float("nan"), 0.0, 100.0, 100.1])
def test_untrusted_or_late_callback_during_stop_is_discarded(bad_time):
    cap, stream, chunks = recording()
    worker = threading.Thread(target=cap.stop)
    worker.start()
    assert stream.stopping.wait(1)
    send(cap, bad_time, [0.9] * 480)
    worker.join(1)
    assert not worker.is_alive() and stream.closed and not chunks


def test_bluetooth_silent_then_speakers_work_without_restart():
    import CoreAudio as ca

    transports = [ca.kAudioDeviceTransportTypeBluetooth,
                  ca.kAudioDeviceTransportTypeBluetoothLE,
                  ca.kAudioDeviceTransportTypeBuiltIn]
    def inline(*, target, daemon):
        return SimpleNamespace(start=target)

    def prop(default, selector):
        assert default == ca.kAudioHardwarePropertyDefaultOutputDevice
        if selector == ca.kAudioDevicePropertyTransportType:
            return transports.pop(0)
        return 0

    with patch.object(audio, "_device_property", side_effect=prop), \
            patch.object(audio.threading, "Thread", side_effect=inline), \
            patch("AVFoundation.AVAudioPlayer") as player, patch.object(audio, "_tone_player", None):
        native = Mock()
        player.alloc.return_value.initWithData_error_.return_value = native, None
        for hz in [880, 440]:
            audio.play_tone(ToneConfig(), hz)
            player.alloc.assert_not_called()
        audio.play_tone(ToneConfig(), 880)
        native.play.assert_called_once()


def test_selected_input_uses_its_own_buffer_even_with_headset_default():
    import struct

    import CoreAudio as ca

    fake = {
        (1, ca.kAudioHardwarePropertyDevices): struct.pack("=III", 214, 208, 172),
        (214, ca.kAudioDevicePropertyDeviceName): b"Headset\0",
        (208, ca.kAudioDevicePropertyDeviceName): b"Headset\0",
        (172, ca.kAudioDevicePropertyDeviceName): b"XLR 1\0",
        (172, ca.kAudioDevicePropertyBufferFrameSize): struct.pack("=I", 512),
    }

    def read(obj, address, *args):
        data = fake[obj, address.mSelector]
        return 0, len(data), data

    with patch.object(audio.sd, "query_devices", return_value={"name": "XLR 1"}), \
         patch.object(audio.sd.default, "device", [4, 5]), \
         patch.object(ca, "AudioObjectGetPropertyData", side_effect=read):
        assert audio._input_buffer(17) == {"blocksize": 512, "latency": 0}
        fake[(214, ca.kAudioDevicePropertyDeviceName)] = b"XLR 1\0"
        assert audio._input_buffer(17) == {}


def test_finish_word_joins_tail_up_to_200ms_once():
    capture, stream, chunks = recording()
    send(capture, 99.97, [0.4] * 480)
    worker = threading.Thread(target=lambda: capture.stop(finish_word=True))
    worker.start()
    assert stream.stopping.wait(1)
    send(capture, 100.0, [0.3] * 2880)
    send(capture, 100.18, [0.2] * 320 + [-0.9] * 160)
    send(capture, 100.21, [-0.9] * 480)
    worker.join(1)
    assert not worker.is_alive() and stream.closed and len(chunks) == 1
    assert len(chunks[0]) == 3680 and chunks[0].min() > 0


def test_device_callback_can_return_while_speech_processing_is_busy():
    capture, stream, chunks = recording()
    entered, resume = threading.Event(), threading.Event()
    original = capture._process_audio_block

    def slow(audio):
        entered.set()
        resume.wait(1)
        original(audio)

    with patch.object(capture, "_process_audio_block", side_effect=slow):
        samples = np.full((480, 1), 0.2, np.float32)
        callback = threading.Thread(target=capture._audio_callback, args=(
            samples, 480, SimpleNamespace(inputBufferAdcTime=99.97), None))
        callback.start()
        assert entered.wait(1)
        callback.join(0.1)
        try:
            assert not callback.is_alive()
            samples.fill(0)
        finally:
            resume.set()
    worker = threading.Thread(target=capture.stop)
    worker.start()
    assert stream.stopping.wait(1)
    send(capture, 100.0, [0.5] * 480)
    worker.join(1)
    assert len(chunks) == 1 and len(chunks[0]) == 480 and chunks[0].min() > 0


def test_repeated_presses_keep_buffers_and_threads_separate():
    chunks = []
    capture = audio.AudioCapture(AudioConfig(), VADConfig(), chunks.append)
    for i in range(12):
        with patch.object(capture, "_start_stream"):
            capture.start()
        stream = Stream(100.0)
        capture._stream = stream
        processor = capture._processor
        level = 0.125 if i % 2 == 0 else 0.5
        send(capture, 99.97, [level] * 480)
        stop = threading.Thread(target=capture.stop)
        stop.start()
        assert stream.stopping.wait(1)
        send(capture, 100.0, [-0.75] * 480)
        stop.join(1)
        assert not stop.is_alive() and not processor.is_alive()
        assert stream.closed and len(chunks) == i + 1
        np.testing.assert_array_equal(chunks[-1], np.full(480, int(level * 32767), np.int16))


def test_close_even_when_driver_stop_fails():
    capture = audio.AudioCapture(AudioConfig(), VADConfig(), lambda chunk: None)
    stream = Mock()
    stream.stop.side_effect = RuntimeError("device unplugged")
    capture._stream = stream
    capture._stop_stream()
    stream.close.assert_called_once()
    assert capture._stream is None


def test_48k_mic_uses_native_frames_and_resamples_only_after_release():
    from scipy.signal import resample_poly

    chunks = []
    capture = audio.AudioCapture(AudioConfig(device_id=17), VADConfig(), chunks.append)
    stream = Stream(100.0)
    stream.start = Mock()
    stream.latency = 0.013
    with patch.object(audio, "_input_buffer", return_value={"blocksize": 512, "latency": 0}), \
         patch.object(audio.sd, "query_devices", return_value={"default_samplerate": 48000}), \
         patch.object(audio.sd, "InputStream", return_value=stream) as open_input:
        capture.start()
    # Simulate speech with a quiet consonant and a strong post-boundary sentinel.
    n = 512 * 24
    count = n + 9600
    t = np.arange(count, dtype=np.float32) / 48000
    x = np.sin(t * 2 * np.pi * 1300) * np.where(t < n / 48000, 0.25, 0.006)
    source = np.r_[x, np.ones(512)]
    for pos in range(0, n, 512):
        send(capture, 100.0 + (pos - n) / 48000, source[pos:pos + 512])
    worker = threading.Thread(target=lambda: capture.stop(finish_word=True))
    worker.start()
    assert stream.stopping.wait(1)
    for pos in range(n, count, 512):
        send(capture, 100.0 + (pos - n) / 48000, source[pos:pos + 512])
    worker.join(1)
    assert not worker.is_alive() and stream.closed
    assert open_input.call_args.kwargs["samplerate"] == 48000
    assert open_input.call_args.kwargs["blocksize"] == 512
    assert capture._vad.pre_roll.maxlen == 12000
    assert len(chunks) == 1
    expected = (resample_poly(x.astype(np.float32), 1, 3) * 32767).astype(np.int16)
    np.testing.assert_allclose(chunks[0], expected, atol=1)


def test_short_tail_survives_missing_adc_without_crossing_delivery_deadline():
    capture, stream, chunks = recording()
    send(capture, 99.97, [0.3] * 480)
    worker = threading.Thread(target=lambda: capture.stop(finish_word=True))
    worker.start()
    assert stream.stopping.wait(1)
    send(capture, 0, [0.2] * 480)
    send(capture, 100.2, [-0.9] * 480)
    worker.join(1)
    assert not worker.is_alive() and stream.closed
    assert len(chunks) == 1 and len(chunks[0]) == 960 and chunks[0].min() > 0


def test_no_surprise_headset_when_selected_input_fails():
    cap = audio.AudioCapture(AudioConfig(device_id=17), VADConfig(), Mock())
    with patch.object(audio, "bluetooth_input", return_value=True), \
         patch.object(cap, "_open_input", side_effect=OSError("unplugged")) as attempted:
        with pytest.raises(OSError, match="unplugged"):
            cap.start()
    attempted.assert_called_once_with(17)
    assert not cap.is_recording


def test_try_original_rate_on_same_input_if_native_open_fails():
    cap = audio.AudioCapture(AudioConfig(device_id=17), VADConfig(), Mock())
    stream = Stream(0)
    stream.start = Mock()
    with patch.object(audio, "_input_buffer", return_value={"blocksize": 512, "latency": 0}), \
         patch.object(audio.sd, "query_devices", return_value={"default_samplerate": 48000}), \
         patch.object(audio.sd, "InputStream", side_effect=[OSError("unsupported"), stream]) as opening:
        cap.start()
        cap.stop()
    assert [(c.kwargs["device"], c.kwargs["samplerate"]) for c in opening.call_args_list] == [
        (17, 48000), (17, 16000)]
    assert stream.closed and cap._input_rate == 16000
