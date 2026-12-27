"""Smart Mic regression tests never open the user's microphones."""
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest

from dictate import audio, presets
from dictate import smart_mic as sm
from dictate.config import AudioConfig, VADConfig

desk = sm.Mic("a" * 64, "USB desk", 8, 130, False, 48000, 512)
travel = sm.Mic("b" * 64, "Travel", 4, 160, False, 44100, 256)
laptop = sm.Mic("c" * 64, "Built-in", 1, 170, True, 48000, 128)
allowed = {d.key: d.name for d in (desk, laptop, travel)}


def test_approved_priority_and_return_after_renumbering():
    assert sm.choose([travel, laptop, desk], allowed) == desk
    assert sm.choose([laptop, travel], allowed) == travel
    back = replace(desk, index=22, object_id=300)
    assert sm.choose([laptop, travel, back], allowed) == back
    assert sm.choose([replace(desk, key="e" * 64)], allowed) is None
    assert sm.choose([desk], {}) is None


@pytest.mark.parametrize("state", [True, False, None])
def test_builtin_requires_approval_and_confirmed_open_lid(state):
    with patch.object(sm, "lid_closed", return_value=state):
        assert sm.choose([laptop], allowed) == (laptop if state is False else None)
        assert sm.choose([laptop], {}) is None


def test_dont_check_lid_for_external():
    with patch.object(sm, "lid_closed", side_effect=AssertionError):
        assert sm.choose([laptop, desk], allowed) == desk


def test_duplicate_identities_fail_closed():
    assert sm.choose([desk, replace(desk, index=11)], allowed) is None


def test_preference_round_trip_and_manual_override(tmp_path, monkeypatch):
    monkeypatch.setattr(presets, "PREFS_DIR", tmp_path)
    monkeypatch.setattr(presets, "PREFS_FILE", tmp_path / "prefs.json")
    with patch.object(presets.Preferences, "_microphone_names", return_value={8: desk.name}):
        p = presets.Preferences(smart_mic=True, approved_mics=allowed, finish_word=True)
        p.save()
        after = presets.Preferences.load()
        assert after.smart_mic and list(after.approved_mics) == list(allowed)
        after.select_device(8)
        assert not after.smart_mic and after.device_name == desk.name
        assert after.finish_word and after.approved_mics == allowed


@pytest.mark.parametrize("mic", [desk, travel, laptop])
def test_smart_capture_uses_hardware_format(mic):
    cap = audio.AudioCapture(AudioConfig(), VADConfig(), Mock())
    with patch.object(audio.sd, "InputStream") as stream, patch.object(sm, "verify_stream") as verify:
        cap._start_stream(mic)
        kw = stream.call_args.kwargs
        assert kw["device"] == mic.index
        assert kw["samplerate"] == mic.rate
        assert kw["blocksize"] == mic.frames
        verify.assert_called_once_with(stream.return_value, mic)
        cap._stop_stream()


def test_failed_capture_never_opens_system_mic():
    cap = audio.AudioCapture(AudioConfig(), VADConfig(), Mock())
    with patch.object(audio.sd, "InputStream", side_effect=OSError) as stream:
        with pytest.raises(OSError):
            cap.start(mic=desk)
    assert not cap.is_recording
    assert [c.kwargs["device"] for c in stream.call_args_list] == [8, 8]


def test_stale_portaudio_index_rejected_before_start():
    cap = audio.AudioCapture(AudioConfig(), VADConfig(), Mock())
    with patch.object(audio.sd, "InputStream") as stream, patch.object(
        sm, "verify_stream", side_effect=sm.RouteChanged
    ):
        with pytest.raises(sm.RouteChanged):
            cap.start(mic=desk)
    stream.assert_called_once()
    stream.return_value.start.assert_not_called()
    stream.return_value.close.assert_called_once()
    assert not cap.is_recording


def test_malformed_approvals_grant_nothing(tmp_path, monkeypatch):
    path = tmp_path / "prefs.json"
    monkeypatch.setattr(presets, "PREFS_FILE", path)
    path.write_text('{"_prefs_version":8,"smart_mic":true,"approved_mics":["Laptop"]}')
    p = presets.Preferences.load()
    assert p.smart_mic and p.approved_mics == {}


def test_only_refresh_portaudio_after_hardware_changes():
    inv = sm.Inventory()
    with (patch.object(sm, "device_ids", side_effect=[(1,), (1,), (1, 2)]),
          patch.object(sm, "discover", return_value=[desk]),
          patch.object(audio, "list_input_devices", return_value=[]),
          patch.object(sm.sd, "_terminate") as close, patch.object(sm.sd, "_initialize") as init):
        inv.scan()
        inv.scan()
        close.assert_not_called()
        inv.scan()
        close.assert_called_once()
        init.assert_called_once()


def test_opened_stream_must_match_device_and_persistent_key():
    fake = Mock()
    with (patch.object(sm.ct, "CDLL", return_value=fake), patch.object(sm.sd, "_ffi"),
          patch.object(sm, "_identity", return_value=desk.key)):
        fake.PaMacCore_GetStreamInputDevice.return_value = desk.object_id
        sm.verify_stream(Mock(), desk)
        with pytest.raises(sm.RouteChanged):
            sm.verify_stream(Mock(), replace(desk, object_id=233))
        with pytest.raises(sm.RouteChanged):
            sm.verify_stream(Mock(), replace(desk, key="e" * 64))


def test_discovery_only_offers_identifiable_live_hardware():
    import struct

    import CoreAudio as ca

    transports = {
        1: ca.kAudioDeviceTransportTypeUSB,
        2: ca.kAudioDeviceTransportTypeBluetooth,
        3: ca.kAudioDeviceTransportTypeVirtual,
        4: ca.kAudioDeviceTransportTypeUSB,  # unplugged
        5: ca.kAudioDeviceTransportTypeBuiltIn,
        6: ca.kAudioDeviceTransportTypeThunderbolt,  # unidentified
    }
    devices = [audio.AudioDevice(i, f"Input {i}") for i in transports]

    def read(obj, selector, *args, **kwargs):
        return {
            ca.kAudioDevicePropertyStreams: b"input",
            ca.kAudioDevicePropertyDeviceName: f"Input {obj}".encode(),
            ca.kAudioDevicePropertyDeviceIsAlive: struct.pack("=I", obj != 4),
            ca.kAudioDevicePropertyTransportType: struct.pack("=I", transports[obj]),
            ca.kAudioDevicePropertyNominalSampleRate: struct.pack("=d", 48000),
            ca.kAudioDevicePropertyBufferFrameSize: struct.pack("=I", 512),
        }[selector]

    with (patch.object(sm, "_read", side_effect=read),
          patch.object(sm, "_identity", side_effect=lambda obj: "" if obj == 6 else str(obj))):
        found = sm.discover(tuple(transports), devices)
        assert [(mic.index, mic.builtin) for mic in found] == [(1, False), (5, True)]
        devices.append(audio.AudioDevice(7, "Input 1"))
        assert [mic.index for mic in sm.discover(tuple(transports), devices)] == [5]
