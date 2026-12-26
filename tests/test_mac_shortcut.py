"""Exercise real pynput in isolation from the suite's keyboard mocks."""
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS event tap")
def test_shortcut_worker_uses_physical_keys_without_layout_lookup():
    subprocess.run([sys.executable, "-c", """
from unittest.mock import patch, MagicMock
from AppKit import NSEvent
import Quartz as q
from dictate.shortcut import ShortcutListener, keyboard

events = []
listener = ShortcutListener(on_press=lambda k: events.append(('down', k)),
                            on_release=lambda k: events.append(('up', k)))

expected = []
def check():
    for key, flags in [
        (keyboard.Key.ctrl_l, q.kCGEventFlagMaskControl),
        (keyboard.Key.ctrl_r, q.kCGEventFlagMaskControl),
        (keyboard.Key.cmd_r, q.kCGEventFlagMaskCommand),
        (keyboard.Key.alt_l, q.kCGEventFlagMaskAlternate),
        (keyboard.Key.alt_r, q.kCGEventFlagMaskAlternate),
    ]:
        expected.extend([('down', key), ('down', keyboard.Key.space), ('up', key)])
        for code, mask, kind in [
            (key.value.vk, flags, q.kCGEventFlagsChanged),
            (0, flags, q.kCGEventKeyDown),
            (49, flags, q.kCGEventKeyDown),
            (key.value.vk, 0, q.kCGEventFlagsChanged),
        ]:
            event = q.CGEventCreateKeyboardEvent(None, code, True)
            q.CGEventSetFlags(event, mask)
            q.CGEventSetType(event, kind)
            native = NSEvent.eventWithCGEvent_(event)
            if key in (keyboard.Key.ctrl_l, keyboard.Key.alt_l):
                assert listener._local_event(native) is native
            else:
                listener._event(native)
    return None

# Exercise the real worker without capturing or posting any system events.
with patch('dictate.shortcut.NSEvent') as monitor:
    listener.start()
    check()
    listener.stop()
    assert monitor.removeMonitor_.call_count == 2
    listener.join(4)
assert events == expected and len(events) == 15, events
"""], check=True, timeout=15)
