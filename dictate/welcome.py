"""First dictation in a private, native practice window."""
from __future__ import annotations

import time

import AppKit as A
import objc
from AVFoundation import AVCaptureDevice, AVMediaTypeAudio, AVAuthorizationStatusAuthorized
from HIServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt

from dictate.output import _accessibility_trusted
from dictate.presets import PREFS_DIR, PTT_KEYS, QUALITY_PRESETS, detect_chip

COMPLETED = PREFS_DIR / "welcome-complete"


def mic_allowed():
    return AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio) == AVAuthorizationStatusAuthorized


def _settings(pane):
    url = A.NSURL.URLWithString_("x-apple.systempreferences:com.apple.preference.security?Privacy_" + pane)
    A.NSWorkspace.sharedWorkspace().openURL_(url)


class Welcome(A.NSObject):
    @objc.python_method
    def show(self, app):
        self.app = app
        self.transcript = ""
        self.next_check = 0
        self.window = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (520, 516)), A.NSWindowStyleMaskTitled | A.NSWindowStyleMaskClosable |
            A.NSWindowStyleMaskFullSizeContentView, A.NSBackingStoreBuffered, False)
        window = self.window
        window.setReleasedWhenClosed_(False)
        window.setDelegate_(self)
        window.setTitle_("Set up Dictate")
        window.setTitleVisibility_(A.NSWindowTitleHidden)
        window.setTitlebarAppearsTransparent_(True)
        window.setMovableByWindowBackground_(True)
        content = window.contentView()

        def label(text, x, top, width, size=13, weight=0, secondary=False, height=24):
            view = A.NSTextField.wrappingLabelWithString_(text)
            view.setFrame_(((x, 516 - top - height), (width, height)))
            view.setFont_(A.NSFont.systemFontOfSize_weight_(size, weight))
            if secondary:
                view.setTextColor_(A.NSColor.secondaryLabelColor())
            content.addSubview_(view)
            return view

        def button(text, action, top):
            view = A.NSButton.buttonWithTitle_target_action_(text, self, action)
            view.setFrame_(((350, 516 - top - 32), (136, 32)))
            content.addSubview_(view)
            return view

        def image(icon, x, top, size):
            view = A.NSImageView.imageViewWithImage_(icon)
            view.setImageScaling_(A.NSImageScaleProportionallyUpOrDown)
            view.setFrame_(((x, 516 - top - size), (size, size)))
            content.addSubview_(view)
            return view

        image(A.NSApplication.sharedApplication().applicationIconImage(), 27, 37, 70)
        self.heading = label("Welcome to Dictate", 108, 44, 380, 26, 0.4, height=36)
        label("Your voice is processed on this Mac.", 109, 80, 375, 14, secondary=True)
        for top in (121, 194, 267, 340):
            line = A.NSBox.alloc().initWithFrame_(((38, 516 - top), (444, 1)))
            line.setBoxType_(A.NSBoxSeparator)
            content.addSubview_(line)
        for y, symbol, title in [(138, "mic", "Microphone"), (211, "keyboard", "Accessibility"),
                                 (284, "cpu", "Local models")]:
            icon = A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None)
            image(icon, 41, y + 7, 24).setContentTintColor_(A.NSColor.controlAccentColor())
            label(title, 82, y, 250, 15, 0.3)
        label("Record while you hold the shortcut.", 82, 160, 267, secondary=True)
        label("Use your shortcut and paste into apps.", 82, 233, 271, secondary=True)
        self.mic = button("Allow", "microphone:", 142)
        self.mic.setBezelColor_(A.NSColor.controlAccentColor())
        self.access = button("Open Settings", "accessibility:", 215)
        self.models = label("", 82, 306, 398, 12, secondary=True)
        self.retry = button("Retry", "retry:", 279)
        self.retry.setHidden_(True)
        prefs = app._prefs
        model = QUALITY_PRESETS[prefs.quality_preset].label if prefs.llm_cleanup and prefs.writing_style != "raw" else "Speech only"
        self.model_name = label(f"{detect_chip()}  ·  {model}", 207, 285, 273, 12, secondary=True)
        self.model_name.setAlignment_(A.NSTextAlignmentRight)
        self.tip = label("", 39, 361, 442, 15, 0.3)
        self.sample = label("", 39, 390, 444, 17, height=57)
        self.footer = label("Practice stays out of your clipboard.", 39, 468, 306, 12, secondary=True)
        self.done = button("Skip for now", "finish:", 458)
        self.refresh()
        window.center()
        window.makeKeyAndOrderFront_(None)
        A.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

    @objc.python_method
    def refresh(self):
        now = time.monotonic()
        if now < self.next_check:
            return
        self.next_check = now + 0.3
        mic, access = mic_allowed(), _accessibility_trusted()
        mic_title = "Allow" if AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio) == 0 else "Open Settings"
        for button, allowed, title in [(self.mic, mic, mic_title), (self.access, access, "Open Settings")]:
            button.setTitle_("Allowed" if allowed else title)
            button.setEnabled_(not allowed)
        app = self.app
        status = app._status_item.title[2:]
        if app._pipeline and (status.endswith(" · Open setup") or status == "Starting shortcut…"):
            status = app._ready_status(app._pipeline)
        retry = status.endswith(" · Click to retry")
        self.retry.setHidden_(not retry)
        self.model_name.setHidden_(retry)
        self.models.setStringValue_(status.removesuffix(" · Click to retry"))
        key = dict(PTT_KEYS).get(app._prefs.ptt_key, "Left Control")
        if app._is_recording:
            title, sample = "Listening…", f"Release {key} to see your words here."
        elif self.transcript:
            title, sample = "Your first dictation", self.transcript
        elif not mic:
            title, sample = "Allow microphone access", "Click the button next to Microphone to get started."
        elif not access:
            title = f"Enable {key} for dictation"
            sample = "In Accessibility, turn on Dictate. If it’s already on, remove the old entry and add this copy of Dictate."
        elif app._shortcut_issue.startswith("Shortcut unavailable"):
            title = "The shortcut couldn’t start"
            sample = "Quit and reopen Dictate after changing permissions. Check Input Monitoring if the shortcut still won’t start."
        elif app._shortcut_issue:
            title, sample = "Starting your shortcut…", f"Wait for the prompt before holding {key}."
        elif not app._pipeline or not app._audio:
            title = "Almost there"
            sample = "Connect a microphone." if app._pipeline else "Wait for the speech model to be ready."
        else:
            title, sample = f"Hold {key} and say", "“Can we move the meeting to Friday?”"
        self.tip.setStringValue_(title)
        self.sample.setStringValue_(sample)
        self.done.setEnabled_(not app._is_recording)
        if self.transcript:
            self.heading.setStringValue_("You’re ready")
            self.footer.setStringValue_("Find the waveform in your menu bar.")
            self.done.setTitle_("Finish")
            self.done.setKeyEquivalent_("\r")

    def microphone_(self, sender):
        if AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio) == 0:
            AVCaptureDevice.requestAccessForMediaType_completionHandler_(AVMediaTypeAudio, lambda allowed: None)
        else:
            _settings("Microphone")

    def accessibility_(self, sender):
        AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
        _settings("Accessibility")

    def retry_(self, sender):
        self.app._reload_pipeline()

    def finish_(self, sender):
        COMPLETED.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        COMPLETED.touch(mode=0o600)
        self.window.close()

    def windowWillClose_(self, notification):
        self.app._welcome = None
        self.app = None
        self.transcript = ""
        self.sample.setStringValue_("")
        self.window.setDelegate_(None)
