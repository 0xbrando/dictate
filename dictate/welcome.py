"""First dictation in a private, native practice window."""
from __future__ import annotations

import re
import time

import AppKit as A
import objc
from AVFoundation import AVCaptureDevice, AVMediaTypeAudio, AVAuthorizationStatusAuthorized
from HIServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt

from dictate.config import is_model_cached
from dictate.model_download import get_model_size_gb
from dictate.output import _accessibility_trusted
from dictate.presets import PREFS_DIR, PTT_KEYS, QUALITY_PRESETS, SOUND_PRESETS, detect_chip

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
        self.step = 2 if mic_allowed() and _accessibility_trusted() else 1
        self.waiting = False
        self.transcript = ""
        self.last_result = ""
        self.previous_result = ""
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
        content.addSubview_(self.choice)
        self.detail = label("", 40, 220, 440, 14, height=75)
        self.models = label("", 40, 291, 440, 14, 0.3, height=42)
        self.progress = A.NSProgressIndicator.alloc().initWithFrame_(((40, 163), (440, 16)))
        self.progress.setStyle_(A.NSProgressIndicatorBarStyle)
        self.progress.setAccessibilityLabel_("Model preparation")
        content.addSubview_(self.progress)
        label("This edits your words after speech recognition. Switch models anytime in Quality. Missing files download once.",
              40, 366, 440, 13, secondary=True, height=55)
        self.pages.append(list(content.subviews())[start:])
        start = len(content.subviews())

        label("Cleanup", 40, 129, 134, 15, 0.3)
        self.practice_model = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(((178, 358), (306, 32)), False)
        self.practice_model.setAccessibilityLabel_("Practice cleanup model")
        self.practice_model.setTarget_(self)
        self.practice_model.setAction_("selectModel:")
        content.addSubview_(self.practice_model)
        self.populate_choices()
        label("Hold to talk", 40, 162, 134, 15, 0.3)
        self.key_choice = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(((178, 325), (306, 32)), False)
        self.key_choice.setAccessibilityLabel_("Push-to-talk key")
        for key_id, title in PTT_KEYS:
            self.key_choice.addItemWithTitle_(title + (" · Recommended" if key_id == "ctrl_l" else ""))
        self.key_choice.setTarget_(self)
        self.key_choice.setAction_("selectKey:")
        content.addSubview_(self.key_choice)
        label("Sound", 40, 195, 134, 15, 0.3)
        self.sound_choice = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(((178, 292), (306, 32)), False)
        self.sound_choice.setAccessibilityLabel_("Recording sound")
        for sound in SOUND_PRESETS:
            self.sound_choice.addItemWithTitle_(sound.label if sound.start_hz else "Silent")
        self.sound_choice.setTarget_(self)
        self.sound_choice.setAction_("selectSound:")
        content.addSubview_(self.sound_choice)
        box = A.NSBox.alloc().initWithFrame_(((38, 174), (444, 109)))
        box.setBoxType_(A.NSBoxCustom)
        box.setCornerRadius_(12)
        box.setBorderWidth_(1)
        box.setBorderColor_(A.NSColor.separatorColor())
        box.setFillColor_(A.NSColor.controlBackgroundColor())
        content.addSubview_(box)
        self.tip = label("", 54, 245, 412, 14, 0.3, height=23)
        self.sample = label("", 54, 271, 412, 16, height=65)
        self.sample.setAccessibilityLabel_("Practice transcript")
        self.instructions = label("", 40, 350, 440, 13, height=42)
        label("Practice stays out of Recent and your clipboard.", 40, 395, 440, 13, secondary=True)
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
        if self.waiting and self.step == 2 and not app._reload_in_progress:
            if app._pipeline and app._pipeline.cleanup_available and app._status_item.title.startswith("● Ready"):
                self.waiting = False
                self.step = 3
            elif "retry" in app._status_item.title:
                self.waiting = False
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
            busy = app._is_recording or app._ptt_held or app._reload_in_progress
            self.practice_model.setEnabled_(not busy)
            self.back.setEnabled_(not busy)
            self.key_choice.setEnabled_(not busy)
            self.sound_choice.setEnabled_(not busy)
            self.sound_choice.selectItemAtIndex_(app._prefs.sound_preset)
            self.key_choice.selectItemAtIndex_(next((i for i, (k, _) in enumerate(PTT_KEYS) if k == app._prefs.ptt_key), 0))
            current = QUALITY_PRESETS[app._prefs.quality_preset].label
            if not app._prefs.llm_cleanup or app._prefs.writing_style == "raw" or not app._pipeline.cleanup_available:
                current = "Speech only"
            result = f"{current} · {self.last_result}" if self.last_result else current
            note = f"After setup, click where you want to type. Hold {key}, speak and release to paste."
            if app._reload_in_progress:
                title, sample = "Preparing " + current, "You can try another sentence as soon as the model is ready."
            elif app._status_item.title.startswith("○ Model load failed"):
                title, sample = "Couldn’t switch models", "Choose Back to retry or select another model."
            elif app._is_recording:
                title = f"{key} detected · Listening…"
                sample = f"Tap {key} to stop." if app._recording_locked else f"Release {key} to see your words here."
            elif app._status_item.title.startswith("○ Mic error"):
                title, sample = "Microphone unavailable", "Check your input device in the waveform menu."
            elif self.transcript:
                title, sample = result, self.transcript
                note = "To compare times, change Cleanup above and repeat the same sentence."
                if self.previous_result:
                    note = f"Previous clip · {self.previous_result}. Times include speech recognition and cleanup."
            elif self.last_result:
                title, sample = "No words returned", f"Hold {key} and try another sentence."
            elif app._shortcut_issue:
                title, sample = "Checking your shortcut", "Check Accessibility and Input Monitoring in System Settings."
            elif not app._audio:
                title, sample = "No microphone found", "Connect a microphone and try again."
            else:
                title, sample = f"Hold {key} and say", "“Can we move the meeting to Friday?”"
                if self.previous_result:
                    note = f"Previous clip · {self.previous_result}. Repeat the same sentence to compare."
            self.instructions.setStringValue_(note)
            self.tip.setStringValue_(title)
            self.sample.setStringValue_(sample)

    def selectModel_(self, sender):
        index = sender.indexOfSelectedItem()
        selected = self.options[index]
        if selected is None:
            return
        self.choice.selectItemAtIndex_(index)
        if not is_model_cached(QUALITY_PRESETS[selected].llm_model.hf_repo):
            # Confirm the download size before changing preferences.
            sender.selectItemAtIndex_(0)
            self.back_(sender)
            return
        self.remember_result()
        self.apply_model(selected)
        self.app._reload_pipeline()
        self.next_check = 0
        self.refresh()

    @objc.python_method
    def remember_result(self):
        if self.transcript:
            self.previous_result = self.tip.stringValue()
        self.transcript = self.last_result = ""

    @objc.python_method
    def apply_model(self, selected):
        app = self.app
        # Discard late practice results from the previous model.
        app._welcome_id += 1
        app._prefs.quality_preset = selected
        app._prefs.llm_cleanup = True
        if app._prefs.writing_style == "raw":
            app._prefs.writing_style = "clean"
        app._prefs.save()
        app._apply_prefs()
        app._build_menu()
        self.populate_choices()

    def selectSound_(self, sender):
        self.app._set_sound(sender.indexOfSelectedItem())

    def selectKey_(self, sender):
        self.app._set_ptt_key(PTT_KEYS[sender.indexOfSelectedItem()][0])
        self.next_check = 0
        self.refresh()

    @objc.python_method
    def populate_choices(self):
        prefs = self.app._prefs
        active = prefs.quality_preset if prefs.llm_cleanup and prefs.writing_style != "raw" else None
        self.options = [None] + [i for i in (1, 2, 3) if i != active]
        current = QUALITY_PRESETS[active].label if active is not None else "Speech only"
        self.practice_model.removeAllItems()
        self.practice_model.addItemWithTitle_(current)
        self.choice.removeAllItems()
        suffix = "Recommended" if active == 2 else "Current setting"
        self.choice.addItemWithTitle_(f"{current} · {suffix}")
        for index in self.options[1:]:
            preset = QUALITY_PRESETS[index]
            self.choice.addItemWithTitle_(preset.label + (" · Recommended" if index == 2 else ""))
            suffix = "" if is_model_cached(preset.llm_model.hf_repo) else " · Download…"
            self.practice_model.addItemWithTitle_(preset.label + suffix)

    @objc.python_method
    def update_models(self):
        app = self.app
        prefs = app._prefs
        selected = self.options[self.choice.indexOfSelectedItem()]
        index = prefs.quality_preset if selected is None else selected
        preset = QUALITY_PRESETS[index]
        cleanup = selected is not None or (prefs.llm_cleanup and prefs.writing_style != "raw")
        description = {
            1: "Fast uses less memory and edits faster. It may miss punctuation or grammar fixes",
            2: "Start with Balanced for everyday punctuation and grammar. Fast is quicker but may miss some edits",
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
        status = app._status_item.title[2:]
        failed = "retry" in status or status.startswith(("Missing package", "MLX unavailable"))
        busy = app._reload_in_progress or (not app._startup_pending and not app._pipeline and not failed)
        if busy:
            description = "You can leave this open. Practice starts automatically when your models are ready."
        self.detail.setStringValue_(description)
        self.choice.setEnabled_(not busy)
        if busy:
            match = re.search(r"(\d+)%", status)
            if match:
                self.progress.stopAnimation_(None)
                self.progress.setIndeterminate_(False)
                self.progress.setDoubleValue_(min(100, int(match[1])))
            else:
                self.progress.setIndeterminate_(True)
                self.progress.startAnimation_(None)
            if status.endswith("Open setup") or status.startswith("Ready"):
                status = "Preparing your models…"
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
        if not busy:
            self.progress.stopAnimation_(None)
            self.progress.setIndeterminate_(False)
            self.progress.setDoubleValue_(100 if status == "Ready for practice" else 0)
        self.progress.setHidden_(not busy and status != "Ready for practice")
        self.models.setStringValue_(status.removesuffix(" · Click to retry"))

    def back_(self, sender):
        if self.step == 3:
            self.remember_result()
        self.waiting = False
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
                self.apply_model(selected)
            if selected is not None or not app._pipeline:
                self.waiting = True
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
        self.transcript = self.previous_result = self.last_result = ""
        self.sample.setStringValue_("")
        self.window.setDelegate_(None)
