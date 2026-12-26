"""First dictation in a private, native practice window."""
from __future__ import annotations

import time

import AppKit as A
import objc
from AVFoundation import AVCaptureDevice, AVMediaTypeAudio, AVAuthorizationStatusAuthorized
from HIServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt

from dictate.config import is_model_cached
from dictate.model_download import get_model_size_gb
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
        self.step = 1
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

        def button(text, action, top, x=318, width=166):
            view = A.NSButton.buttonWithTitle_target_action_(text, self, action)
            view.setFrame_(((x, 516 - top - 32), (width, 32)))
            content.addSubview_(view)
            return view

        def image(icon, x, top, size):
            view = A.NSImageView.imageViewWithImage_(icon)
            view.setImageScaling_(A.NSImageScaleProportionallyUpOrDown)
            view.setFrame_(((x, 516 - top - size), (size, size)))
            content.addSubview_(view)
            return view

        image(A.NSApplication.sharedApplication().applicationIconImage(), 27, 35, 70)
        self.heading = label("", 108, 42, 385, 25, 0.4, height=36)
        self.subtitle = label("", 109, 79, 380, 14, secondary=True)
        for top in (120, 426):
            line = A.NSBox.alloc().initWithFrame_(((38, 516 - top), (444, 1)))
            line.setBoxType_(A.NSBoxSeparator)
            content.addSubview_(line)
        self.skip = button("Skip for now", "finish:", 450, 33, 122)
        self.skip.setBordered_(False)
        self.back = button("Back", "back:", 450, 222, 86)
        self.done = button("Continue", "advance:", 450)
        self.done.setKeyEquivalent_("\r")
        self.done.setBezelColor_(A.NSColor.controlAccentColor())
        self.pages = []
        start = len(content.subviews())
        for y, symbol, title, detail in [
            (149, "mic", "Microphone", "Hear you while you dictate."),
            (225, "keyboard", "Accessibility", "Use the shortcut and paste text."),
        ]:
            icon = A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None)
            image(icon, 41, y + 7, 24).setContentTintColor_(A.NSColor.controlAccentColor())
            label(title, 82, y, 224, 15, 0.3)
            label(detail, 82, y + 23, 234, secondary=True, height=40)
        self.mic = button("Allow", "microphone:", 154)
        self.access = button("Open Settings", "accessibility:", 230)
        self.hint = label("", 40, 308, 440, 16, 0.3)
        self.help = label("", 40, 340, 440, 14, height=78)
        self.pages.append(list(content.subviews())[start:])
        start = len(content.subviews())

        label("Text cleanup", 40, 148, 440, 16, 0.3)
        self.choice = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(((36, 308), (448, 32)), False)
        self.choice.setAccessibilityLabel_("Text cleanup model")
        self.populate_choices()
        content.addSubview_(self.choice)
        self.detail = label("", 40, 220, 440, 14, height=75)
        self.models = label("", 40, 308, 440, 15, 0.3, height=54)
        label("Speech recognition uses a separate model. Missing files download once. You can change cleanup later in Quality.",
              40, 366, 440, 13, secondary=True, height=55)
        self.pages.append(list(content.subviews())[start:])
        start = len(content.subviews())

        self.tip = label("", 40, 145, 440, 17, 0.3, height=50)
        self.sample = label("", 40, 195, 440, 18, height=86)
        label("In any app", 40, 295, 440, 15, 0.3)
        self.instructions = label("", 40, 324, 440, 14, height=62)
        label("Practice stays out of Recent and your clipboard.", 40, 393, 440, 13, secondary=True)
        self.pages.append(list(content.subviews())[start:])
        self.chip = detect_chip()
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
        app = self.app
        mic, access = mic_allowed(), _accessibility_trusted()
        key = dict(PTT_KEYS).get(app._prefs.ptt_key, "Left Control")
        if not (mic and access) and not app._is_recording:
            self.step = 1
        for index, page in enumerate(self.pages, 1):
            for view in page:
                view.setHidden_(index != self.step)
        self.back.setHidden_(self.step == 1)
        self.back.setEnabled_(not app._is_recording)
        self.skip.setEnabled_(not app._is_recording)
        self.done.setEnabled_(not app._is_recording)
        self.done.setTitle_("Continue")
        self.heading.setStringValue_(["Welcome to Dictate", "Choose your model", "Try a sentence"][self.step - 1])
        subtitle = ["Permissions", f"Local models on your {self.chip}", "Private practice"][self.step - 1]
        self.subtitle.setStringValue_(f"Step {self.step} of 3   ·   {subtitle}")
        if self.step == 1:
            prompt = AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio) == 0
            for button, allowed, title in [(self.mic, mic, "Allow" if prompt else "Open Settings"),
                                           (self.access, access, "Open Settings")]:
                button.setTitle_("✓ Allowed" if allowed else title)
                button.setEnabled_(not allowed)
            if not mic:
                hint = "Start with your microphone"
                help_text = "Click the button beside Microphone, then allow Dictate to use it. Your voice is processed on this Mac."
            elif not access:
                hint = f"Enable {key} for dictation"
                help_text = "Click Open Settings and turn on Dictate in Accessibility. If it’s already on, remove the old entry and add Dictate from Applications."
            else:
                hint = "Both permissions are on"
                help_text = "Choose Continue to pick a model, or skip setup to use your current settings. Missing models will download once."
            self.hint.setStringValue_(hint)
            self.help.setStringValue_(help_text)
            self.done.setEnabled_(mic and access and not app._is_recording)
        elif self.step == 2:
            self.update_models()
        else:
            self.done.setTitle_("Finish")
            self.instructions.setStringValue_(f"Click where you want to type. Hold {key}, speak, then let go to paste. Find Dictate in the menu bar.")
            if app._is_recording:
                title = "Listening…"
                sample = f"Tap {key} to stop." if app._recording_locked else f"Release {key} to see your words here."
            elif self.transcript:
                title, sample = "Your first dictation", self.transcript
            elif app._shortcut_issue:
                title, sample = "Checking your shortcut", "If the shortcut doesn’t start, quit and reopen Dictate and check Input Monitoring."
            elif not app._audio:
                title, sample = "No microphone found", "Connect a microphone and try again."
            else:
                title, sample = f"Hold {key} and say", "“Can we move the meeting to Friday?”"
            self.tip.setStringValue_(title)
            self.sample.setStringValue_(sample)

    @objc.python_method
    def populate_choices(self):
        prefs = self.app._prefs
        active = prefs.quality_preset if prefs.llm_cleanup and prefs.writing_style != "raw" else None
        self.options = [None] + [i for i in (1, 2) if i != active]
        current = QUALITY_PRESETS[active].label if active is not None else "Speech only"
        self.choice.removeAllItems()
        self.choice.addItemWithTitle_(f"{current} · Current setting")
        for index in self.options[1:]:
            self.choice.addItemWithTitle_(QUALITY_PRESETS[index].label)

    @objc.python_method
    def update_models(self):
        app = self.app
        prefs = app._prefs
        selected = self.options[self.choice.indexOfSelectedItem()]
        index = prefs.quality_preset if selected is None else selected
        preset = QUALITY_PRESETS[index]
        cleanup = selected is not None or (prefs.llm_cleanup and prefs.writing_style != "raw")
        description = {
            1: "Fast uses less memory and makes quick edits",
            2: "Balanced fixes punctuation and grammar in everyday writing",
        }.get(index, preset.description) if cleanup else "Transcribe without rewriting your words"
        missing = False
        if cleanup and index:
            repo = preset.llm_model.hf_repo
            missing = not is_model_cached(repo)
            size = get_model_size_gb(repo)
            if not missing:
                description += ". Already on your Mac."
            elif size:
                amount = f"{size * 1000:.0f} MB" if size < 1 else f"{size:g} GB"
                description += f". About {amount} to download."
        self.detail.setStringValue_(description)
        status = app._status_item.title[2:]
        failed = "retry" in status or status.startswith(("Missing package", "MLX unavailable"))
        busy = app._reload_in_progress or (not app._startup_pending and not app._pipeline and not failed)
        self.choice.setEnabled_(not busy)
        if busy:
            self.done.setTitle_("Preparing…")
            self.done.setEnabled_(False)
        elif selected is not None or app._startup_pending:
            status = "Ready to set up"
            self.done.setTitle_("Download & use" if missing else "Use this model")
        elif not app._pipeline:
            self.done.setTitle_("Retry")
        elif not app._pipeline.cleanup_available:
            status = "Cleanup unavailable. You can practice without it."
        else:
            status = "Ready for practice"
        self.models.setStringValue_(status.removesuffix(" · Click to retry"))

    def back_(self, sender):
        self.step = max(1, self.step - 1)
        self.next_check = 0
        self.refresh()

    def advance_(self, sender):
        app = self.app
        if self.step == 3:
            self.finish_(sender)
            return
        if self.step == 1:
            self.step = 2
        elif self.step == 2:
            selected = self.options[self.choice.indexOfSelectedItem()]
            if selected is not None:
                app._prefs.quality_preset = selected
                app._prefs.llm_cleanup = True
                if app._prefs.writing_style == "raw":
                    app._prefs.writing_style = "clean"
                app._prefs.save()
                app._apply_prefs()
                app._build_menu()
                self.populate_choices()
            if selected is not None or not app._pipeline:
                app._reload_pipeline()
            elif not app._reload_in_progress:
                self.step = 3
        self.next_check = 0
        self.refresh()

    def microphone_(self, sender):
        if AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio) == 0:
            AVCaptureDevice.requestAccessForMediaType_completionHandler_(AVMediaTypeAudio, lambda allowed: None)
        else:
            _settings("Microphone")

    def accessibility_(self, sender):
        AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
        _settings("Accessibility")

    def finish_(self, sender):
        COMPLETED.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        COMPLETED.touch(mode=0o600)
        self.window.close()

    def windowWillClose_(self, notification):
        if self.app._startup_pending:
            self.app._begin_startup()
        self.app._welcome = None
        self.app = None
        self.transcript = ""
        self.sample.setStringValue_("")
        self.window.setDelegate_(None)
