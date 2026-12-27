"""Opt-in, local Core Audio input selection. Discovery never starts a stream."""
from __future__ import annotations

import ctypes as ct
import hashlib
import logging
import struct
import subprocess
import threading
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import sounddevice as sd

if TYPE_CHECKING:
    from .audio import AudioDevice

logger = logging.getLogger(__name__)
# PortAudio reinitialization must not race the pipeline's startup device query.
device_lock = threading.RLock()


class RouteChanged(RuntimeError):
    """An input disappeared or cannot be identified safely."""


@dataclass(frozen=True)
class Mic:
    key: str
    name: str
    index: int
    object_id: int
    builtin: bool
    rate: int
    frames: int


def lid_closed() -> bool | None:
    # Only needed when an approved built-in input is the best remaining option.
    try:
        info = subprocess.check_output(
            ["/usr/sbin/ioreg", "-r", "-c", "IOPMrootDomain", "-d", "1"],
            timeout=0.3, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if b'"AppleClamshellState" = Yes' in info:
        return True
    if b'"AppleClamshellState" = No' in info:
        return False
    return None


def choose(mics: list[Mic], approved: dict[str, str]) -> Mic | None:
    """Prefer external mics in approval order. A name alone never grants access."""
    counts = Counter(m.key for m in mics)
    available = {m.key: m for m in mics if counts[m.key] == 1}
    built_in = None
    for key in approved:
        mic = available.get(key)
        if mic is None:
            continue
        if not mic.builtin:
            return mic
        if built_in is None:
            built_in = mic
    return built_in if built_in and lid_closed() is False else None


def _read(obj: int, selector: int, size: int = 4, *, inputs: bool = False) -> bytes:
    import CoreAudio as ca

    scope = ca.kAudioObjectPropertyScopeInput if inputs else ca.kAudioObjectPropertyScopeGlobal
    addr = ca.AudioObjectPropertyAddress(selector, scope, 0)
    status, length, data = ca.AudioObjectGetPropertyData(obj, addr, 0, b"", size, None)
    return bytes(data[:length]) if not status and 0 < length <= size else b""


def _number(obj: int, selector: int) -> int:
    return int.from_bytes(_read(obj, selector), "little")


@lru_cache(maxsize=1)
def _core_foundation():
    cf = ct.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cf.CFStringGetCString.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_long, ct.c_uint32]
    cf.CFStringGetCString.restype = ct.c_bool
    cf.CFRelease.argtypes = [ct.c_void_p]
    cf.CFRelease.restype = None
    return cf


def _identity(obj: int) -> str:
    """Keep only a local digest of the persistent Core Audio UID."""
    import CoreAudio as ca

    cf = _core_foundation()
    raw = _read(obj, ca.kAudioDevicePropertyDeviceUID, ct.sizeof(ct.c_void_p))
    if len(raw) != ct.sizeof(ct.c_void_p) or not (ref := int.from_bytes(raw, "little")):
        return ""
    buf = ct.create_string_buffer(4096)
    try:
        if not cf.CFStringGetCString(ref, buf, len(buf), 0x08000100) or not buf.value:
            return ""
        return hashlib.sha256(buf.value).hexdigest()
    finally:
        cf.CFRelease(ref)


def device_ids() -> tuple[int, ...]:
    import CoreAudio as ca

    raw = _read(ca.kAudioObjectSystemObject, ca.kAudioHardwarePropertyDevices, 16384)
    if not raw or len(raw) % 4:
        raise RouteChanged("Cannot enumerate hardware")
    return tuple(n for n, in struct.iter_unpack("=I", raw))


def discover(ids: tuple[int, ...], devices: list[AudioDevice]) -> list[Mic]:
    """Require a unique live input on both sides of the Core Audio/PortAudio mapping."""
    import CoreAudio as ca

    names = Counter(d.name for d in devices)
    indexes = {d.name: d.index for d in devices if names[d.name] == 1}
    live = [(obj, _read(obj, ca.kAudioDevicePropertyDeviceName, 1024).rstrip(b"\0").decode())
            for obj in ids if _read(obj, ca.kAudioDevicePropertyStreams, 4096, inputs=True)]
    counts = Counter(name for _, name in live)
    result = []
    for obj, name in live:
        if not name or name not in indexes or counts[name] != 1:
            continue
        transport = _number(obj, ca.kAudioDevicePropertyTransportType)
        if transport not in {ca.kAudioDeviceTransportTypeUSB, ca.kAudioDeviceTransportTypeBuiltIn,
                             ca.kAudioDeviceTransportTypeThunderbolt, ca.kAudioDeviceTransportTypeFireWire,
                             ca.kAudioDeviceTransportTypePCI}:
            continue
        if not _number(obj, ca.kAudioDevicePropertyDeviceIsAlive):
            continue
        key = _identity(obj)
        rate = _read(obj, ca.kAudioDevicePropertyNominalSampleRate, 8)
        frames = _number(obj, ca.kAudioDevicePropertyBufferFrameSize)
        if key and len(rate) == 8:
            result.append(Mic(key, name, indexes[name], obj,
                              transport == ca.kAudioDeviceTransportTypeBuiltIn,
                              int(struct.unpack("=d", rate)[0]), frames))
    return result


def verify_stream(stream: sd.InputStream, mic: Mic) -> None:
    """Recheck the opened (still stopped) PortAudio stream before accepting samples."""
    try:
        get_device = ct.CDLL(sd._libname).PaMacCore_GetStreamInputDevice
        get_device.argtypes = [ct.c_void_p]
        get_device.restype = ct.c_uint32
        obj = get_device(int(sd._ffi.cast("uintptr_t", stream._ptr)))
        if obj == mic.object_id and _identity(obj) == mic.key:
            return
    except (AttributeError, ImportError, OSError, TypeError, ValueError) as exc:
        raise RouteChanged("Cannot verify microphone") from exc
    raise RouteChanged("Microphone changed")


class Inventory:
    """Refresh PortAudio's cached device indexes after a hardware change, only while idle."""

    def __init__(self) -> None:
        self.ids: tuple[int, ...] | None = None
        self._needs_init = False

    def remember_devices(self) -> None:
        """Observe the baseline even when the user first enables Smart Mic later."""
        try:
            self.ids = device_ids()
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
            self.ids = None

    def scan(self) -> list[Mic]:
        from .audio import list_input_devices

        try:
            current = device_ids()
            with device_lock:
                if self.ids is not None and current != self.ids and not self._needs_init:
                    sd._terminate()
                    self._needs_init = True
                if self._needs_init:
                    sd._initialize()
                    self._needs_init = False
                self.ids = current
                return discover(current, list_input_devices())
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError,
                struct.error, OverflowError, sd.PortAudioError):
            logger.warning("Smart Mic could not verify connected inputs")
            return []
