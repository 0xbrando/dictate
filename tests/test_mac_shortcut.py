"""Exercise real pynput in isolation from the suite's keyboard mocks."""
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS event tap")
def test_shortcut_worker_uses_physical_keys_without_layout_lookup():
    subprocess.run([sys.executable, "-c", """
from unittest.mock import patch
import Quartz as q
from dictate.shortcut import ShortcutListener, keyboard

events = []
listener = ShortcutListener(on_press=lambda k: events.append(('down', k)),
                            on_release=lambda k: events.append(('up', k)))

def check():
    for code, flags, kind in [
        (59, q.kCGEventFlagMaskControl, q.kCGEventFlagsChanged),
        (49, q.kCGEventFlagMaskControl, q.kCGEventKeyDown),
        (59, 0, q.kCGEventFlagsChanged),
    ]:
        event = q.CGEventCreateKeyboardEvent(None, code, True)
        q.CGEventSetFlags(event, flags)
        listener._handle_message(None, kind, event, None, False)
    return None

# Exercise the real worker without capturing or posting any system events.
with patch.object(listener, '_create_event_tap', check):
    listener.start()
    listener.join(4)
assert events == [('down', keyboard.Key.ctrl_l), ('down', keyboard.Key.space),
                  ('up', keyboard.Key.ctrl_l)], events
"""], check=True, timeout=15)
