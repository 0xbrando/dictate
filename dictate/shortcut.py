"""Mac push-to-talk uses physical keys and never needs typed characters."""
from pynput import keyboard
from pynput._util.darwin import ListenerMixin
from Quartz import (
    CGEventGetIntegerValueField,
    CGEventMaskBit,
    kCGEventFlagsChanged,
    kCGEventKeyDown,
    kCGKeyboardEventKeycode,
)


class ShortcutListener(keyboard.Listener):
    # pynput's keyboard wrapper queries the layout on its worker thread.
    # HIToolbox requires the main queue. Use its Quartz loop directly.
    _run = ListenerMixin._run
    _EVENTS = CGEventMaskBit(kCGEventFlagsChanged) | CGEventMaskBit(kCGEventKeyDown)
    _keys = {
        key.value.vk: key for key in (
            keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.cmd_r,
            keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.space,
        )
    }

    def _event_to_key(self, event):
        return self._keys.get(CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode))
