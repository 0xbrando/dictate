"""Receive physical shortcuts in Dictate and other apps without reading text."""
import queue
import threading

from AppKit import NSEvent, NSEventMaskFlagsChanged, NSEventMaskKeyDown, NSEventTypeKeyDown
from pynput import keyboard
from Quartz import kCGEventFlagMaskAlternate, kCGEventFlagMaskCommand, kCGEventFlagMaskControl


class ShortcutListener(threading.Thread):
    _modifiers = {
        key.value.vk: (key, mask) for key, mask in (
            (keyboard.Key.ctrl_l, kCGEventFlagMaskControl),
            (keyboard.Key.ctrl_r, kCGEventFlagMaskControl),
            (keyboard.Key.cmd_r, kCGEventFlagMaskCommand),
            (keyboard.Key.alt_l, kCGEventFlagMaskAlternate),
            (keyboard.Key.alt_r, kCGEventFlagMaskAlternate),
        )
    }

    def __init__(self, on_press, on_release):
        super().__init__(daemon=True)
        self.on_press = on_press
        self.on_release = on_release
        self._actions = queue.SimpleQueue()
        self._local = self._global = None

    def start(self):
        # AppKit delivers events to exactly one monitor depending on focus.
        mask = NSEventMaskFlagsChanged | NSEventMaskKeyDown
        self._local = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(mask, self._local_event)
        self._global = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(mask, self._event)
        super().start()

    def enabled(self):
        return self._local is not None and self._global is not None

    def stop(self):
        for monitor in (self._local, self._global):
            if monitor is not None:
                NSEvent.removeMonitor_(monitor)
        self._local = self._global = None
        self._actions.put(None)

    def run(self):
        # Keep microphone setup off the AppKit main thread.
        while (action := self._actions.get()) is not None:
            callback, key = action
            callback(key)

    def _local_event(self, event):
        self._event(event)
        return event

    def _event(self, event):
        code = event.keyCode()
        if event.type() == NSEventTypeKeyDown:
            if code == keyboard.Key.space.value.vk and not event.isARepeat():
                self._actions.put((self.on_press, keyboard.Key.space))
        elif code in self._modifiers:
            key, flag = self._modifiers[code]
            callback = self.on_press if event.modifierFlags() & flag else self.on_release
            self._actions.put((callback, key))
