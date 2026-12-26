"""Mac push-to-talk uses physical keys and never needs typed characters."""
import queue
import threading

from pynput import keyboard
from pynput._util.darwin import ListenerMixin
from Quartz import (
    CGEventGetFlags,
    CGEventGetIntegerValueField,
    CGEventMaskBit,
    CGEventTapEnable,
    CGEventTapIsEnabled,
    kCGEventFlagsChanged,
    kCGEventKeyDown,
    kCGEventTapDisabledByTimeout,
    kCGKeyboardEventKeycode,
)


class ShortcutListener(keyboard.Listener):
    _EVENTS = CGEventMaskBit(kCGEventFlagsChanged) | CGEventMaskBit(kCGEventKeyDown)
    _keys = {
        key.value.vk: key for key in (
            keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.cmd_r,
            keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.space,
        )
    }
    _tap = None

    def _create_event_tap(self):
        self._tap = super()._create_event_tap()
        return self._tap

    def enabled(self):
        tap = self._tap
        return tap is not None and self._worker.is_alive() and CGEventTapIsEnabled(tap)

    def _run(self):
        # Audio startup can exceed the macOS event tap deadline.
        self._actions = queue.SimpleQueue()
        self._worker = threading.Thread(target=self._dispatch, daemon=True)
        self._worker.start()
        try:
            # The keyboard wrapper queries the layout off the main queue and
            # crashes in HIToolbox. Physical keys only need the Quartz loop.
            ListenerMixin._run(self)
        finally:
            self._tap = None
            self._actions.put(None)
            self._worker.join(timeout=1)

    def _dispatch(self):
        while (action := self._actions.get()) is not None:
            callback, key, injected = action
            callback(key, injected)

    def _handle_message(self, proxy, kind, event, refcon, injected=False):
        if kind == kCGEventTapDisabledByTimeout:
            if self._tap is not None:
                CGEventTapEnable(self._tap, True)
            return
        if kind not in (kCGEventFlagsChanged, kCGEventKeyDown):
            return
        key = self._keys.get(CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode))
        if key is None:
            return
        if kind == kCGEventKeyDown:
            if key != keyboard.Key.space:
                return
            callback = self.on_press
        elif key == keyboard.Key.space:
            return
        else:
            callback = self.on_press if CGEventGetFlags(event) & self._MODIFIER_FLAGS[key] else self.on_release
        self._actions.put((callback, key, injected))
