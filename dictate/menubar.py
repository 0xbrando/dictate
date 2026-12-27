"""Menu bar app for push-to-talk dictation."""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

import numpy as np
import rumps

from dictate.api_http import local_endpoint
from dictate.audio import FINISH_WORD_S, AudioCapture, bluetooth_input, list_input_devices, play_tone
from dictate.config import (
    Config,
    OutputMode,
    delete_cached_model,
    get_cached_model_disk_size,
    get_model_size_str,
    is_model_cached,
)
from dictate.model_download import download_model, is_download_in_progress
from collections import deque
from pathlib import Path

from dictate import popups, smart_mic
from dictate.icons import cleanup_temp_files, generate_reactive_icon, get_icon_path
from dictate.output import PastePermissionError, create_output_handler
from dictate.presets import (
    INPUT_LANGUAGES,
    OUTPUT_LANGUAGES,
    PARAKEET_LANGUAGES,
    QWEN3_ASR_LANGUAGES,
    PTT_KEYS,
    QUALITY_PRESETS,
    SOUND_PRESETS,
    STT_PRESETS,
    WRITING_STYLES,
    Preferences,
)
from dictate.transcribe import TranscriptionPipeline

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _is_module_installed(name: str) -> bool:
    import importlib.util

    module = sys.modules.get(name)
    if module is None:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False
    return module is not None

logger = logging.getLogger(__name__)

PTT_DEBOUNCE_S = 0.08  # Absorb macOS modifier double-fire events
SHUTDOWN_TIMEOUT_SECONDS = 2.0
MAX_NOTIFICATION_LENGTH = 120
MAX_RECENT_ITEMS = 10
RECENT_MENU_TRUNCATE = 50
UI_POLL_INTERVAL_SECONDS = 0.1
DEVICE_POLL_INTERVAL_SECONDS = 3.0

# Reactive waveform: maps RMS to bar heights
BAR_WEIGHTS = [0.65, 0.85, 1.0, 0.80, 0.60]
RMS_REFERENCE = 0.12
MIN_BAR_H = 5
MAX_BAR_H = 30


def _with_icon(item: rumps.MenuItem, symbol: str) -> rumps.MenuItem:
    popups.add_icon(item._menuitem, symbol)
    return item


class DictateMenuBarApp(rumps.App):
    def __init__(self) -> None:
        super().__init__("", quit_button=None)
        self.template = True
        self.icon = get_icon_path("idle")

        self._prefs = Preferences.load()
        self._config = Config.from_env()
        self._apply_prefs()

        self._startup_pending = False
        self._welcome = None
        self._shortcut_issue = ""
        self._repairing_permissions = False
        self._next_shortcut_check = 0.0
        self._welcome_id = 0
        self._practice_id = 0
        self._work_queue: queue.Queue[tuple[NDArray[np.int16], int]] = queue.Queue()
        self._ui_queue: queue.Queue[tuple[str, ...]] = queue.Queue()
        self._stop_event = threading.Event()

        self._audio: AudioCapture | None = None
        self._pipeline: TranscriptionPipeline | None = None
        self._pipeline_lock = threading.Lock()
        self._output = create_output_handler(OutputMode.TYPE)
        self._worker: threading.Thread | None = None

        self._recording_locked = False
        self._ptt_held = False
        self._is_recording = False
        self._last_ptt_press: float = 0.0
        self._last_ptt_release: float = 0.0
        self._paused = False
        self._rms_history: deque[float] = deque([0.0] * 5, maxlen=5)

        self._recent: list[str] = []
        self._active_downloads: dict[str, threading.Thread] = {}
        self._download_progress: dict[str, float] = {}
        self._reload_in_progress = False
        self._last_device_check: float = 0.0
        self._mic_lock = threading.RLock()
        self._inventory = smart_mic.Inventory()
        self._inventory.remember_devices()
        self._smart_inputs: list[smart_mic.Mic] = []
        self._smart_choice: smart_mic.Mic | None = None
        self._refresh_smart_mic()
        self._known_device_ids: set[int] = {d.index for d in list_input_devices()}
        self._setup_status = "Getting ready..."
        self._status_item = rumps.MenuItem("◐ Getting ready...", callback=self._on_status_click)
        self._build_menu()

    # ── UI queue (thread-safe main-thread updates) ─────────────────

    @rumps.timer(UI_POLL_INTERVAL_SECONDS)
    def _poll_ui(self, _timer: rumps.Timer) -> None:
        """Drain the UI queue on the main thread."""
        while True:
            try:
                msg = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "status":
                status_text = msg[1]
                if self._pipeline is None and status_text != "Paused":
                    self._setup_status = status_text
                if status_text == "Model load failed":
                    status_text += " · Click to retry"
                if status_text.startswith("Ready"):
                    self._status_item.title = f"● {status_text}"
                elif status_text == "Paused":
                    self._status_item.title = f"○ {status_text}"
                elif "Recording" in status_text or "Processing" in status_text:
                    self._status_item.title = f"● {status_text}"
                elif "error" in status_text.lower() or "failed" in status_text.lower() or "No microphone" in status_text:
                    self._status_item.title = f"○ {status_text}"
                else:
                    self._status_item.title = f"◐ {status_text}"
            elif kind == "icon":
                self.icon = get_icon_path(msg[1])
            elif kind == "notify":
                text = str(msg[1])[:MAX_NOTIFICATION_LENGTH]
                rumps.notification("Dictate", "", text)
            elif kind == "rebuild_menu":
                self._build_menu()
            elif kind == "confirm_mic":
                self._confirm_microphone()
            elif kind == "welcome":
                self._show_welcome()
            elif kind == "practice":
                if self._welcome is not None and int(msg[1]) == self._welcome_id:
                    self._welcome.transcript = msg[2]
                    self._welcome.last_result = msg[3]
            elif kind == "recent":
                self._recent.insert(0, str(msg[1]))
                self._recent = self._recent[:MAX_RECENT_ITEMS]
                self._build_menu()

        if getattr(sys, "frozen", False):
            self._check_shortcut()
            if self._shortcut_issue and self._status_item.title.startswith("● Ready"):
                self._status_item.title = "○ " + self._shortcut_issue
        if self._welcome is not None:
            self._welcome.refresh()

        # Detect audio device hot-plug/unplug
        now = time.time()
        if now - self._last_device_check >= DEVICE_POLL_INTERVAL_SECONDS:
            self._last_device_check = now
            self._check_device_changes()

        # Reactive waveform: bars follow actual voice level
        if self._is_recording and self._audio:
            rms = self._audio.current_rms
            self._rms_history.append(rms)
            heights = []
            for i, r in enumerate(self._rms_history):
                level = min(1.0, (r / RMS_REFERENCE) ** 0.6) if r > 0 else 0.0
                h = int(MIN_BAR_H + (MAX_BAR_H - MIN_BAR_H) * level * BAR_WEIGHTS[i])
                heights.append(max(MIN_BAR_H, h))
            self.icon = generate_reactive_icon(heights)

    def _post_ui(self, *msg: str) -> None:
        self._ui_queue.put(msg)

    def _refresh_smart_mic(self) -> bool:
        # The shortcut runs on a worker. Never refresh PortAudio while using it.
        with self._mic_lock:
            if self._prefs.smart_mic is not True or self._is_recording or (
                self._audio is not None and self._audio.is_recording
            ):
                return False
            inputs = self._inventory.scan()
            choice = smart_mic.choose(inputs, self._prefs.approved_mics)
            changed = inputs != self._smart_inputs or choice != self._smart_choice
            self._smart_inputs, self._smart_choice = inputs, choice
            return changed

    def _check_device_changes(self) -> None:
        """Detect audio device hot-plug/unplug and rebuild menu."""
        smart_changed = self._refresh_smart_mic()
        if (smart_changed and self._smart_choice and self._pipeline and not self._paused
                and "No approved mic" in self._status_item.title):
            self._post_ui("status", self._ready_status(self._pipeline))
        try:
            current_ids = {d.index for d in list_input_devices()}
        except Exception:
            logger.debug("Device enumeration failed, skipping check", exc_info=True)
            return
        if current_ids == self._known_device_ids and not smart_changed:
            return
        added = current_ids - self._known_device_ids
        removed = self._known_device_ids - current_ids
        self._known_device_ids = current_ids
        if added:
            logger.info("Audio device(s) connected: %s", added)
        if removed:
            logger.info("Audio device(s) disconnected: %s", removed)
        self._build_menu()
        # Create AudioCapture if it doesn't exist yet and devices are now available
        if self._audio is None and current_ids and self._pipeline is not None:
            logger.info("Creating AudioCapture after device hot-plug")
            self._audio = AudioCapture(
                audio_config=self._config.audio,
                vad_config=self._config.vad,
                on_chunk_ready=self._on_chunk_ready,
            )

    # ── Menu construction ──────────────────────────────────────────

    def _build_menu(self) -> None:
        self.menu.clear()
        pause_label = "Resume Dictation" if self._paused else "Pause Dictation"

        # Build Advanced submenu for power-user features
        advanced_menu = _with_icon(rumps.MenuItem("Advanced..."), "gearshape")
        advanced_menu.add(_with_icon(self._build_llm_toggle(), "wand.and.stars"))
        advanced_menu.add(_with_icon(self._build_login_toggle(), "power"))
        advanced_menu.add(None)
        advanced_menu.add(_with_icon(self._build_stt_menu(), "waveform"))
        advanced_menu.add(_with_icon(self._build_ptt_key_menu(), "keyboard"))
        finish = rumps.MenuItem(f"Finish Last Word (+{round(1000 * FINISH_WORD_S)} ms)",
                                callback=self._on_finish_word_toggle)
        finish.state = self._prefs.finish_word
        advanced_menu.add(_with_icon(finish, "timer"))
        advanced_menu.add(_with_icon(self._build_sound_menu(), "speaker.wave.2"))
        advanced_menu.add(None)
        advanced_menu.add(_with_icon(self._build_input_lang_menu(), "globe"))
        advanced_menu.add(_with_icon(self._build_output_lang_menu(), "character.bubble"))
        advanced_menu.add(None)
        advanced_menu.add(_with_icon(self._build_endpoint_menu(), "network"))
        advanced_menu.add(_with_icon(self._build_dictionary_menu(), "character.book.closed"))
        advanced_menu.add(_with_icon(self._build_manage_models_menu(), "internaldrive"))

        self.menu = [
            self._status_item,
            None,
            _with_icon(self._build_writing_style_menu(), "pencil"),
            _with_icon(self._build_quality_menu(), "sparkles"),
            _with_icon(self._build_mic_menu(), "mic"),
            None,
            _with_icon(self._build_recent_menu(), "clock"),
            None,
            advanced_menu,
            _with_icon(rumps.MenuItem("Try Dictate…", callback=self._on_try_dictate), "text.bubble"),
            None,
            _with_icon(rumps.MenuItem(pause_label, callback=self._on_pause_toggle), "play" if self._paused else "pause"),
            _with_icon(rumps.MenuItem("Quit Dictate", callback=self._on_quit, key="q"), "xmark"),
        ]

    def _on_status_click(self, sender: rumps.MenuItem) -> None:
        if sender.title.endswith(" · Open setup"):
            self._show_welcome()
        elif sender.title.endswith(" · Click to retry") and not self._is_recording:
            self._reload_pipeline()

    def _show_welcome(self) -> None:
        from dictate.welcome import Welcome

        if self._welcome is not None:
            self._welcome.window.makeKeyAndOrderFront_(None)
            return
        self._welcome_id += 1
        self._welcome = Welcome.alloc().init()
        self._welcome.show(self)

    def _on_try_dictate(self, _sender: rumps.MenuItem) -> None:
        from dictate.output import _accessibility_trusted

        if self._paused:
            popups.warn("Dictation is paused", "Choose Resume Dictation in the waveform menu first.")
            return
        if getattr(sys, "frozen", False):
            self._show_welcome()
            return
        if not _accessibility_trusted():
            if popups.confirm(
                "Allow Dictate to paste",
                "Open Privacy & Security, then Accessibility. Allow Dictate or the terminal "
                "app you started it from. Reopen Dictate after changing permissions.",
                icon=("keyboard", "Blue"), ok="Open Settings", cancel="Later",
            ):
                subprocess.run(["open", "-b", "com.apple.systempreferences"], check=False)
            return
        if not self._pipeline:
            popups.warn("Check the waveform menu", "Wait for Ready before trying a dictation. "
                        "If you see Click to retry, select it to reload the models.")
            return
        key = dict(PTT_KEYS).get(self._prefs.ptt_key, "Left Control")
        if popups.confirm(
            "Try a sentence in TextEdit",
            f"Open a blank document with ⌘N. Hold {key} and say “Can we meet on Friday?” "
            "Release the key to paste.\n\nIf macOS asks for microphone access, allow it. "
            "Dictate uses the clipboard, so you can also paste on a nearby Mac.",
            icon=("waveform", "Teal"), ok="Open TextEdit", cancel="Later",
        ):
            subprocess.run(["open", "-a", "TextEdit"], check=False)

    def _build_mic_menu(self) -> rumps.MenuItem:
        mic_menu = rumps.MenuItem("Input Device")
        enabled = self._prefs.smart_mic is True
        toggle = rumps.MenuItem("Smart Mic", callback=self._on_smart_toggle)
        toggle.state = enabled
        mic_menu.add(toggle)
        if enabled:
            label = (f"Using {self._smart_choice.name}" if self._smart_choice
                     else "No approved mic available")
            mic_menu.add(rumps.MenuItem(label))
            mic_menu.add(self._approved_menu())
        mic_menu.add(None)
        if enabled:
            mic_menu.add(rumps.MenuItem("Choose a manual input to turn off Smart Mic"))
        devices = list_input_devices()
        default_device = next((dev for dev in devices if dev.is_default), None)
        default_label = "Follow System Default"
        if default_device is not None:
            default_label += f" ([{default_device.index}] {default_device.name})"

        default_item = rumps.MenuItem(default_label, callback=self._on_mic_select)
        default_item.state = not enabled and self._prefs.device_id is None and not self._prefs.device_name
        default_item._device_index = None  # type: ignore[attr-defined]
        mic_menu.add(default_item)
        if not enabled and self._prefs.device_id is None and self._prefs.device_name:
            mic_menu.add(rumps.MenuItem(f"{self._prefs.device_name} (not connected)"))
        if devices:
            mic_menu.add(None)

        for dev in devices:
            is_selected = not enabled and dev.index == self._prefs.device_id
            title = f"[{dev.index}] {dev.name}"
            if dev.is_default:
                title += " (macOS default)"
            item = rumps.MenuItem(title, callback=self._on_mic_select)
            item.state = is_selected
            item._device_index = dev.index  # type: ignore[attr-defined]
            mic_menu.add(item)
        return mic_menu

    def _approved_menu(self) -> rumps.MenuItem:
        menu = rumps.MenuItem("Approved Microphones")
        menu.add(rumps.MenuItem("External mics in approval order, then built-in"))
        menu.add(None)
        approved = self._prefs.approved_mics
        connected = {mic.key: mic.name for mic in self._smart_inputs}
        for key, name in (approved | connected).items():
            title = name if key in connected else f"{name} (disconnected)"
            item = rumps.MenuItem(title, callback=self._on_approval)
            item.state = key in approved
            item._mic_key = key
            menu.add(item)
        if not approved and not connected:
            menu.add(rumps.MenuItem("Connect a microphone to approve it"))
        return menu

    def _on_smart_toggle(self, _sender: rumps.MenuItem) -> None:
        with self._mic_lock:
            self._prefs.smart_mic = not self._prefs.smart_mic
            self._refresh_smart_mic()
            self._prefs.save()
        self._build_menu()

    def _on_approval(self, sender: rumps.MenuItem) -> None:
        with self._mic_lock:
            key = sender._mic_key
            approved = self._prefs.approved_mics
            if key in approved:
                del approved[key]
            else:
                mic = next((m for m in self._smart_inputs if m.key == key), None)
                if mic is None:
                    return
                approved[key] = mic.name
            self._prefs.save()
            self._refresh_smart_mic()
        self._build_menu()

    def _build_ptt_key_menu(self) -> rumps.MenuItem:
        ptt_menu = rumps.MenuItem("Push-to-Talk Key")
        for key_id, label in PTT_KEYS:
            item = rumps.MenuItem(label, callback=self._on_ptt_key_select)
            item.state = key_id == self._prefs.ptt_key
            item._key_id = key_id  # type: ignore[attr-defined]
            ptt_menu.add(item)
        return ptt_menu

    def _build_quality_menu(self) -> rumps.MenuItem:
        from dictate.config import LLMBackend
        quality_menu = rumps.MenuItem("Quality")
        for i, preset in enumerate(QUALITY_PRESETS):
            is_api = preset.backend == LLMBackend.API
            # For API backend, show the discovered model name
            if is_api:
                display_label = self._get_api_preset_label()
            else:
                # Check download status for local models
                hf_repo = preset.llm_model.hf_repo
                cached = is_model_cached(hf_repo)
                downloading = is_download_in_progress(hf_repo)
                progress = self._download_progress.get(hf_repo, 0)
                
                if cached:
                    display_label = preset.label
                elif downloading:
                    # Model is downloading - show progress
                    display_label = f"{preset.label} — downloading {int(progress)}%"
                else:
                    # Model not downloaded - show size and download indicator
                    size = get_model_size_str(hf_repo)
                    display_label = f"{preset.label} ↓ {size}"

                display_label += f" · {preset.description}"
            item = rumps.MenuItem(display_label, callback=self._on_quality_select)
            item.state = i == self._prefs.quality_preset
            item._preset_index = i  # type: ignore[attr-defined]
            quality_menu.add(item)
        return quality_menu

    def _get_api_preset_label(self) -> str:
        """Get the label for the API preset showing discovered model."""
        display = self._prefs.discovered_model_display
        if display and "No local model" not in display:
            return f"Local: {display}"
        return "Local Server (configure endpoint)"

    def _build_endpoint_menu(self) -> rumps.MenuItem:
        """Build menu for LLM endpoint configuration."""
        endpoint_menu = rumps.MenuItem("LLM Endpoint")

        # Show current endpoint
        current = rumps.MenuItem(f"Current: {self._prefs.llm_endpoint}")
        current.set_callback(None)
        endpoint_menu.add(current)

        # Show discovered model status
        display = self._prefs.discovered_model_display
        if display:
            status = rumps.MenuItem(f"Model: {display}")
            status.set_callback(None)
            endpoint_menu.add(status)

        endpoint_menu.add(None)  # separator

        # Preset endpoints
        presets = [
            ("Ollama (11434)", "localhost:11434"),
            ("LM Studio (1234)", "localhost:1234"),
            ("vLLM (8000)", "localhost:8000"),
        ]
        for label, endpoint in presets:
            item = rumps.MenuItem(label, callback=self._on_endpoint_preset_select)
            item.state = self._prefs.llm_endpoint == endpoint
            item._endpoint = endpoint  # type: ignore[attr-defined]
            endpoint_menu.add(item)

        endpoint_menu.add(None)  # separator
        endpoint_menu.add(rumps.MenuItem("Set Custom...", callback=self._on_endpoint_custom))
        return endpoint_menu

    def _build_input_lang_menu(self) -> rumps.MenuItem:
        lang_menu = rumps.MenuItem("Input Language")
        for code, label in INPUT_LANGUAGES:
            item = rumps.MenuItem(label, callback=self._on_input_lang_select)
            item.state = code == self._prefs.input_language
            item._lang_code = code  # type: ignore[attr-defined]
            lang_menu.add(item)
        return lang_menu

    def _build_output_lang_menu(self) -> rumps.MenuItem:
        lang_menu = rumps.MenuItem("Output Language")
        for code, label in OUTPUT_LANGUAGES:
            item = rumps.MenuItem(label, callback=self._on_output_lang_select)
            item.state = code == self._prefs.output_language
            item._lang_code = code  # type: ignore[attr-defined]
            lang_menu.add(item)
        return lang_menu

    def _build_sound_menu(self) -> rumps.MenuItem:
        sound_menu = rumps.MenuItem("Sounds")
        for i, preset in enumerate(SOUND_PRESETS):
            item = rumps.MenuItem(preset.label, callback=self._on_sound_select)
            item.state = i == self._prefs.sound_preset
            item._sound_index = i  # type: ignore[attr-defined]
            sound_menu.add(item)
        return sound_menu

    def _build_writing_style_menu(self) -> rumps.MenuItem:
        style_menu = rumps.MenuItem("Writing Style")
        for key, label, description in WRITING_STYLES:
            title = f"{label} - {description}" if description else label
            item = rumps.MenuItem(title, callback=self._on_writing_style_select)
            item.state = key == self._prefs.writing_style
            item._style_key = key  # type: ignore[attr-defined]
            style_menu.add(item)
        return style_menu

    def _build_login_toggle(self) -> rumps.MenuItem:
        item = rumps.MenuItem("Launch at Login", callback=self._on_login_toggle)
        item.state = self._is_launch_at_login()
        return item

    def _build_llm_toggle(self) -> rumps.MenuItem:
        item = rumps.MenuItem("LLM Cleanup", callback=self._on_llm_toggle)
        item.state = self._prefs.llm_cleanup
        return item

    def _build_stt_menu(self) -> rumps.MenuItem:
        from dictate.config import STTEngine

        stt_menu = rumps.MenuItem("STT Engine")
        for i, preset in enumerate(STT_PRESETS):
            # Only show Parakeet if the package is installed
            if preset.engine == STTEngine.PARAKEET:
                from dictate.mlx_check import is_mlx_available
                if not is_mlx_available():
                    continue
                if not _is_module_installed("parakeet_mlx"):
                    continue
            # Only show Qwen3-ASR if mlx-audio is installed
            if preset.engine == STTEngine.QWEN3_ASR:
                from dictate.mlx_check import is_mlx_available
                if not is_mlx_available():
                    continue
                from dictate.transcribe import Qwen3ASRTranscriber
                if not Qwen3ASRTranscriber.is_available():
                    continue
            # Only show ANE if the Swift binary is available
            if preset.engine == STTEngine.ANE:
                from dictate.transcribe import ANETranscriber
                if not ANETranscriber.is_available():
                    continue
            desc = f" — {preset.description}" if preset.description else ""
            item = rumps.MenuItem(f"{preset.label}{desc}", callback=self._on_stt_select)
            item.state = i == self._prefs.stt_preset
            item._stt_index = i  # type: ignore[attr-defined]
            stt_menu.add(item)
        return stt_menu

    def _build_dictionary_menu(self) -> rumps.MenuItem:
        dict_menu = rumps.MenuItem("Personal Dictionary")
        words = Preferences.load_dictionary()
        dict_menu.add(rumps.MenuItem("Add Word…", callback=self._on_dict_add))
        if words:
            dict_menu.add(None)  # separator
            for word in words:
                item = rumps.MenuItem(f"✕  {word}", callback=self._on_dict_remove)
                item._dict_word = word  # type: ignore[attr-defined]
                dict_menu.add(item)
            dict_menu.add(None)
            dict_menu.add(
                rumps.MenuItem("Clear All", callback=self._on_dict_clear)
            )
        else:
            dict_menu.add(None)
            no_words = rumps.MenuItem("No words yet")
            no_words.set_callback(None)
            dict_menu.add(no_words)
        return dict_menu

    def _build_recent_menu(self) -> rumps.MenuItem:
        recent_menu = rumps.MenuItem("Recent")
        if not self._recent:
            item = rumps.MenuItem("No recent items")
            item.set_callback(None)
            recent_menu.add(item)
        else:
            for i, text in enumerate(self._recent):
                truncated = text[:RECENT_MENU_TRUNCATE]
                if len(text) > RECENT_MENU_TRUNCATE:
                    truncated += "..."
                item = rumps.MenuItem(truncated, callback=self._on_recent_select)
                item._full_text = text  # type: ignore[attr-defined]
                recent_menu.add(item)
            recent_menu.add(None)  # separator
            recent_menu.add(
                rumps.MenuItem("Clear Recent", callback=self._on_clear_recent)
            )
        return recent_menu

    def _build_manage_models_menu(self) -> rumps.MenuItem:
        """Build the Manage Models submenu for viewing and deleting cached models."""
        from dictate.config import LLMBackend, LLMModel

        manage_menu = rumps.MenuItem("Manage Models")

        # List all QUALITY_PRESETS models (skip API backend)
        models = [(p.label, p.llm_model.hf_repo) for p in QUALITY_PRESETS if p.backend != LLMBackend.API]
        if is_model_cached(LLMModel.QWEN_3B.hf_repo):
            models.append(("Old Quality (3B)", LLMModel.QWEN_3B.hf_repo))  # No longer used, but can be deleted

        for name, hf_repo in models:
            cached = is_model_cached(hf_repo)

            if cached:
                size = get_cached_model_disk_size(hf_repo)
                label = f"{name} ({size})"
                item = rumps.MenuItem(label, callback=self._on_delete_model)
                item._preset_label = name  # type: ignore[attr-defined]
                item._hf_repo = hf_repo  # type: ignore[attr-defined]
                item._size = size  # type: ignore[attr-defined]
            else:
                label = f"{name} — Not downloaded"
                item = rumps.MenuItem(label)
                item.set_callback(None)

            manage_menu.add(item)

        manage_menu.add(None)  # separator

        # Show cache location
        cache_path = str(Path.home() / ".cache" / "huggingface" / "hub")
        cache_info = rumps.MenuItem(f"Cache: {cache_path}")
        cache_info.set_callback(None)
        manage_menu.add(cache_info)

        # Open in Finder
        open_finder = rumps.MenuItem("Open in Finder", callback=self._on_open_cache_folder)
        manage_menu.add(open_finder)

        return manage_menu

    def _on_delete_model(self, sender: rumps.MenuItem) -> None:
        """Handle deletion of a cached model with confirmation."""
        from dictate.config import LLMBackend

        preset_label = getattr(sender, "_preset_label", "Unknown")
        hf_repo = getattr(sender, "_hf_repo", "")
        size = getattr(sender, "_size", "Unknown")

        if not hf_repo:
            return

        if popups.confirm(
            f"Delete {preset_label}?",
            f"This frees {size} on your Mac.",
            icon=("trash.fill", "Red"),
            ok="Delete",
            cancel="Cancel",
            destructive=True,
        ):
            if delete_cached_model(hf_repo):
                self._post_ui("notify", f"Deleted {preset_label}")

                # If the deleted model was the active preset, switch to first available cached model
                current_preset_idx = self._prefs.quality_preset
                current_preset = QUALITY_PRESETS[current_preset_idx]

                if current_preset.backend != LLMBackend.API and current_preset.llm_model.hf_repo == hf_repo:
                    # Use another downloaded model, or the local server if there is none
                    self._prefs.quality_preset = next(
                        (i for i, p in enumerate(QUALITY_PRESETS)
                         if p.backend != LLMBackend.API and is_model_cached(p.llm_model.hf_repo)),
                        0,
                    )
                    self._prefs.save()
                    self._apply_prefs()
                    self._reload_pipeline()

                self._post_ui("rebuild_menu")
            else:
                popups.warn("Couldn’t delete the model", f"{preset_label} is still on this Mac. Please try again.")

    def _on_open_cache_folder(self, _sender: rumps.MenuItem) -> None:
        """Open the HuggingFace cache folder in Finder."""
        import subprocess

        cache_path = Path.home() / ".cache" / "huggingface" / "hub"
        if cache_path.exists():
            subprocess.run(["open", str(cache_path)])
        else:
            popups.warn("No models yet", "They’ll show up here after the first download.")

    # ── Menu callbacks ─────────────────────────────────────────────

    def _on_pause_toggle(self, _sender: rumps.MenuItem) -> None:
        self._paused = not self._paused
        if self._paused:
            if self._audio and self._audio.is_recording:
                self._audio.stop()
                self._is_recording = False
            self._post_ui("status", "Paused")
            self._post_ui("icon", "idle")
            logger.info("Dictation paused")
        else:
            status = self._ready_status(self._pipeline) if self._pipeline else self._setup_status
            self._post_ui("status", status)
            logger.info("Dictation resumed")
        self._build_menu()

    def _on_ptt_key_select(self, sender: rumps.MenuItem) -> None:
        self._set_ptt_key(sender._key_id)  # type: ignore[attr-defined]

    def _set_ptt_key(self, key_id: str) -> None:
        if self._is_recording or self._ptt_held:
            return
        self._prefs.ptt_key = key_id
        self._prefs.save()
        self._apply_prefs()
        self._build_menu()

    def _on_mic_select(self, sender: rumps.MenuItem) -> None:
        self._select_microphone(sender._device_index)  # type: ignore[attr-defined]

    def _select_microphone(self, idx: int | None) -> None:
        with self._mic_lock:
            self._prefs.select_device(idx)
            self._prefs.save()
            self._apply_prefs()
        self._build_menu()

    def _confirm_microphone(self) -> None:
        """Ask once about a microphone saved before 2.5.6, when only its number was kept."""
        idx = self._prefs.device_id
        if self._prefs.smart_mic is True or idx is None or self._prefs.device_name:
            return
        name = next((dev.name for dev in list_input_devices() if dev.index == idx), None)
        if name is None:
            return
        keep = popups.confirm(
            "Is this your microphone?",
            f"Dictate is using “{name}”. An older version may have picked the wrong one.",
            icon=("mic.fill", "Blue"),
            ok="Keep It",
            cancel="Mac Default",
            take_keyboard=False,  # it opens by itself, so a stray Enter must not answer it
        )
        self._select_microphone(idx if keep else None)

    def _on_quality_select(self, sender: rumps.MenuItem) -> None:
        from dictate.config import LLMBackend
        
        idx = sender._preset_index  # type: ignore[attr-defined]
        if idx == self._prefs.quality_preset:
            return
            
        preset = QUALITY_PRESETS[idx]
        
        # For API backend, just switch immediately
        if preset.backend == LLMBackend.API:
            self._prefs.quality_preset = idx
            self._prefs.save()
            self._apply_prefs()
            self._build_menu()
            self._reload_pipeline()
            return
            
        # For local models, check if cached
        hf_repo = preset.llm_model.hf_repo
        if is_model_cached(hf_repo):
            # Model is cached, switch immediately
            self._prefs.quality_preset = idx
            self._prefs.save()
            self._apply_prefs()
            self._build_menu()
            self._reload_pipeline()
        elif is_download_in_progress(hf_repo):
            # Download already in progress, just show message
            self._post_ui("notify", f"Download already in progress for {preset.label}")
        else:
            # Start download
            self._start_model_download(idx, hf_repo)
            
    def _start_model_download(self, preset_index: int, hf_repo: str) -> None:
        """Start downloading a model in a background thread."""
        preset = QUALITY_PRESETS[preset_index]
        
        # Initialize progress tracking
        self._download_progress[hf_repo] = 0.0
        self._post_ui("status", f"Downloading {preset.label}...")
        self._post_ui("rebuild_menu")  # Update menu to show downloading state
        
        def progress_callback(percent: float) -> None:
            """Called periodically with download progress (0-100)."""
            self._download_progress[hf_repo] = percent
            self._post_ui("status", f"Downloading {preset.label} ({int(percent)}%)...")
            # Rebuild menu periodically to show progress (throttle to avoid UI spam)
            if int(percent) % 10 == 0 or percent >= 99:
                self._post_ui("rebuild_menu")
        
        def download_complete(success: bool, error: Exception | None = None) -> None:
            """Called when download completes or fails."""
            if hf_repo in self._active_downloads:
                del self._active_downloads[hf_repo]
            
            if success:
                self._download_progress[hf_repo] = 100.0
                self._post_ui("notify", f"Downloaded {preset.label}")
                # Auto-switch to this preset
                self._prefs.quality_preset = preset_index
                self._prefs.save()
                self._apply_prefs()
                self._post_ui("status", f"Loading {preset.label}...")
                self._post_ui("rebuild_menu")
                # Reload pipeline with new model
                self._reload_pipeline()
            else:
                # Download failed
                error_msg = str(error) if error else "Unknown error"
                self._post_ui("notify", f"Download failed: {error_msg}")
                if hf_repo in self._download_progress:
                    del self._download_progress[hf_repo]
                self._post_ui("status", "Download failed")
                self._post_ui("rebuild_menu")
        
        def do_download() -> None:
            """Background thread function to download the model."""
            try:
                download_model(hf_repo, progress_callback=progress_callback)
                download_complete(True)
            except Exception as e:
                logger.exception("Download failed for %s", hf_repo)
                download_complete(False, e)
        
        # Start download in background thread
        thread = threading.Thread(target=do_download, daemon=True)
        self._active_downloads[hf_repo] = thread
        thread.start()

    def _on_endpoint_preset_select(self, sender: rumps.MenuItem) -> None:
        """Handle selection of a preset endpoint."""
        endpoint = sender._endpoint  # type: ignore[attr-defined]
        if endpoint == self._prefs.llm_endpoint:
            return
        self._prefs.update_endpoint(endpoint)
        self._prefs.save()
        self._apply_prefs()
        self._build_menu()
        self._reload_pipeline()

    def _on_endpoint_custom(self, _sender: rumps.MenuItem) -> None:
        """Handle custom endpoint input."""
        new_endpoint = popups.ask_text(
            "LLM Endpoint",
            "Enter the address of a model server on this Mac.",
            icon=("network", "Blue"),
            ok="Set",
            text=self._prefs.llm_endpoint,
            placeholder="localhost:11434",
        )
        if new_endpoint:
            url = local_endpoint(new_endpoint)
            if not url:
                popups.warn("That address won’t work", "Use a server on this Mac, like localhost:11434.")
                return
            new_endpoint = url.removeprefix("http://")
            if new_endpoint and new_endpoint != self._prefs.llm_endpoint:
                self._prefs.update_endpoint(new_endpoint)
                self._prefs.save()
                self._apply_prefs()
                self._build_menu()
                self._reload_pipeline()
                logger.info("Updated LLM endpoint to: %s", new_endpoint)

    def _on_input_lang_select(self, sender: rumps.MenuItem) -> None:
        from dictate.config import STTEngine

        code = sender._lang_code  # type: ignore[attr-defined]
        self._prefs.input_language = code

        # Auto-switch STT engine based on language support:
        # ANE/Parakeet: 25 European languages
        # Qwen3-ASR: 30 languages (incl. CJK)
        # Whisper: 99+ languages
        # If current engine can't handle the language, switch to one that can.
        # When switching back, prefer the user's original engine.
        current_engine = self._prefs.stt_engine
        if code not in PARAKEET_LANGUAGES and code in QWEN3_ASR_LANGUAGES:
            # Qwen3-ASR supports this but ANE/Parakeet don't
            if current_engine in (STTEngine.ANE, STTEngine.PARAKEET):
                # Try Qwen3-ASR first, fall back to Whisper
                from dictate.transcribe import Qwen3ASRTranscriber
                qwen_idx = next(
                    (i for i, p in enumerate(STT_PRESETS) if p.engine == STTEngine.QWEN3_ASR), None
                )
                if qwen_idx is not None and Qwen3ASRTranscriber.is_available():
                    self._prefs.stt_preset = qwen_idx
                    logger.info("Auto-switched to Qwen3-ASR for %s", code)
                    self._post_ui("notify", f"Switched to Qwen3-ASR for {code}")
                else:
                    whisper_idx = next(
                        (i for i, p in enumerate(STT_PRESETS) if p.engine == STTEngine.WHISPER), None
                    )
                    if whisper_idx is not None:
                        self._prefs.stt_preset = whisper_idx
                        logger.info("Auto-switched to Whisper for %s", code)
                        self._post_ui("notify", f"Switched to Whisper for {code}")
                self._prefs.save()
                self._apply_prefs()
                self._build_menu()
                self._reload_pipeline()
                return
        elif current_engine == STTEngine.WHISPER and code in PARAKEET_LANGUAGES:
            # Language is supported by ANE/Parakeet — switch back if we auto-switched before
            ane_idx = next(
                (i for i, p in enumerate(STT_PRESETS) if p.engine == STTEngine.ANE), None
            )
            if ane_idx is not None:
                from dictate.transcribe import ANETranscriber
                if ANETranscriber.is_available():
                    self._prefs.stt_preset = ane_idx
                    logger.info("Auto-switched back to ANE for %s", code)
                    self._prefs.save()
                    self._apply_prefs()
                    self._build_menu()
                    self._reload_pipeline()
                    return

        self._prefs.save()
        self._apply_prefs()
        self._build_menu()

    def _on_output_lang_select(self, sender: rumps.MenuItem) -> None:
        code = sender._lang_code  # type: ignore[attr-defined]
        self._prefs.output_language = code
        self._prefs.save()
        self._apply_prefs()
        self._build_menu()

    def _on_sound_select(self, sender: rumps.MenuItem) -> None:
        self._set_sound(sender._sound_index)  # type: ignore[attr-defined]

    def _set_sound(self, idx: int) -> None:
        if self._is_recording:
            return
        self._prefs.sound_preset = idx
        self._prefs.save()
        self._apply_prefs()
        self._build_menu()
        # Play a preview of the start tone
        sound = SOUND_PRESETS[idx]
        if sound.start_hz > 0:
            play_tone(self._config.tones, sound.start_hz, self._config.audio.sample_rate)

    def _on_writing_style_select(self, sender: rumps.MenuItem) -> None:
        key = sender._style_key  # type: ignore[attr-defined]
        self._prefs.writing_style = key
        self._prefs.save()
        self._apply_prefs()
        self._build_menu()

    def _on_finish_word_toggle(self, sender: rumps.MenuItem) -> None:
        self._prefs.finish_word = not self._prefs.finish_word
        sender.state = self._prefs.finish_word
        self._prefs.save()

    def _on_login_toggle(self, _sender: rumps.MenuItem) -> None:
        enabled = not self._is_launch_at_login()
        self._set_launch_at_login(enabled)
        self._build_menu()

    @staticmethod
    def _launch_agent_path() -> Path:
        return Path.home() / "Library" / "LaunchAgents" / "com.dictate.app.plist"

    def _is_launch_at_login(self) -> bool:
        return self._launch_agent_path().exists()

    def _set_launch_at_login(self, enabled: bool) -> None:
        import plistlib
        import sys

        plist_path = self._launch_agent_path()
        if enabled:
            python = sys.executable
            project_dir = str(Path(__file__).resolve().parent.parent)
            plist_data = {
                "Label": "com.dictate.app",
                "ProgramArguments": [python] if getattr(sys, "frozen", False) else [python, "-m", "dictate"],
                "WorkingDirectory": project_dir,
                "RunAtLoad": True,
            }
            plist_path.parent.mkdir(parents=True, exist_ok=True)
            with open(plist_path, "wb") as f:
                plistlib.dump(plist_data, f)
            logger.info("Launch at Login enabled: %s", plist_path)
        else:
            if plist_path.exists():
                plist_path.unlink()
                logger.info("Launch at Login disabled")

    def _on_llm_toggle(self, sender: rumps.MenuItem) -> None:
        self._prefs.llm_cleanup = not self._prefs.llm_cleanup
        sender.state = self._prefs.llm_cleanup
        self._prefs.save()
        self._apply_prefs()

    def _on_stt_select(self, sender: rumps.MenuItem) -> None:
        idx = sender._stt_index  # type: ignore[attr-defined]
        if idx == self._prefs.stt_preset:
            return
        self._prefs.stt_preset = idx
        self._prefs.save()
        self._apply_prefs()
        self._build_menu()
        self._reload_pipeline()

    def _on_dict_add(self, _sender: rumps.MenuItem) -> None:
        new_word = popups.ask_text(
            "Add to Dictionary",
            "Dictate will spell it exactly the way you type it.",
            icon=("character.book.closed.fill", "Blue"),
            ok="Add",
            placeholder="Word or phrase",
        )
        if new_word:
            words = Preferences.load_dictionary()
            if new_word not in words:
                words.append(new_word)
                Preferences.save_dictionary(words)
                self._config.llm.dictionary = words
                self._build_menu()
                logger.info("Added a dictionary entry")

    def _on_dict_remove(self, sender: rumps.MenuItem) -> None:
        word = sender._dict_word  # type: ignore[attr-defined]
        words = Preferences.load_dictionary()
        if word in words:
            words.remove(word)
            Preferences.save_dictionary(words)
            self._config.llm.dictionary = words or None
            self._build_menu()
            logger.info("Removed a dictionary entry")

    def _on_dict_clear(self, _sender: rumps.MenuItem) -> None:
        Preferences.save_dictionary([])
        self._config.llm.dictionary = None
        self._build_menu()
        logger.info("Cleared personal dictionary")

    def _on_recent_select(self, sender: rumps.MenuItem) -> None:
        text = sender._full_text  # type: ignore[attr-defined]
        self._output.output(text)

    def _on_clear_recent(self, _sender: rumps.MenuItem) -> None:
        self._recent.clear()
        self._build_menu()

    def _on_quit(self, _sender: rumps.MenuItem) -> None:
        self.shutdown()
        rumps.quit_application()
        # Force exit — rumps sometimes leaves the process alive
        import os
        os._exit(0)

    # ── Preferences → Config ───────────────────────────────────────

    def _apply_prefs(self) -> None:
        self._config.audio.device_id = self._prefs.device_id
        self._config.whisper.language = self._prefs.whisper_language
        self._config.whisper.engine = self._prefs.stt_engine
        self._config.whisper.model = self._prefs.stt_model
        self._config.llm.output_language = self._prefs.llm_output_language
        self._config.llm.model_choice = self._prefs.llm_model
        self._config.llm.backend = self._prefs.backend
        self._config.llm.api_url = self._prefs.validated_api_url
        self._config.llm.api_model = self._prefs.api_model
        self._config.llm.enabled = self._prefs.llm_cleanup
        self._config.llm.writing_style = self._prefs.writing_style
        self._config.llm.dictionary = Preferences.load_dictionary() or None
        self._config.keybinds.ptt_key = self._prefs.ptt_pynput_key
        sound = self._prefs.sound
        if sound.start_hz == 0:
            self._config.tones.enabled = False
        else:
            self._config.tones.enabled = True
            self._config.tones.start_hz = sound.start_hz
            self._config.tones.stop_hz = sound.stop_hz
            self._config.tones.style = sound.style

    # ── Pipeline management ────────────────────────────────────────

    @staticmethod
    def _ready_status(pipeline: TranscriptionPipeline) -> str:
        if pipeline.cleanup_available:
            return "Ready"
        return "Ready (cleanup unavailable) · Click to retry"

    def _reload_pipeline(self) -> None:
        if self._startup_pending:
            self._begin_startup()
            return
        if self._reload_in_progress:
            logger.info("Pipeline reload already in progress, skipping")
            return
        self._reload_in_progress = True
        self._post_ui("icon", "idle")
        self._post_ui("status", "Loading models...")

        def _load() -> None:
            try:
                new_pipeline = TranscriptionPipeline(
                    whisper_config=self._config.whisper,
                    llm_config=self._config.llm,
                )
                new_pipeline.set_sample_rate(self._config.audio.sample_rate)
                new_pipeline.preload_models(
                    on_progress=lambda msg: self._post_ui("status", msg)
                )
                new_pipeline.warm_up()
                with self._pipeline_lock:
                    running = self._pipeline
                    if running and running.cleanup_available and not new_pipeline.cleanup_available:
                        raise RuntimeError("Cleanup model failed to load, keeping the current models")
                    self._pipeline = new_pipeline
                self._post_ui("status", self._ready_status(new_pipeline))
                self._post_ui("rebuild_menu")
            except Exception:
                logger.exception("Failed to reload pipeline")
                self._post_ui("status", "Model load failed")
            finally:
                self._reload_in_progress = False

        threading.Thread(target=_load, daemon=True).start()

    # ── Lifecycle ──────────────────────────────────────────────────

    def start_app(self) -> None:
        # Set as background-only (accessory) app — no Dock icon, proper menu bar behavior
        if "PYTEST_CURRENT_TEST" not in os.environ:
            try:
                from AppKit import NSApplication

                NSApplication.sharedApplication().setActivationPolicy_(1 if getattr(sys, "frozen", False) else 2)
            except Exception:
                logger.warning("Could not set activation policy to Accessory")

        if getattr(sys, "frozen", False):
            from dictate.welcome import COMPLETED
            if not COMPLETED.exists() or "--setup" in sys.argv:
                self._startup_pending = True
                self._post_ui("status", "Choose a model · Open setup")
                self._post_ui("welcome")
        else:
            self._start_keyboard_listener()
        if not self._startup_pending:
            self._begin_startup()
        self.run()

    def _begin_startup(self) -> None:
        self._startup_pending = False
        threading.Thread(target=self._init_pipeline, daemon=True).start()
        self._post_ui("confirm_mic")

    def _init_pipeline(self) -> None:
        try:
            new_pipeline = TranscriptionPipeline(
                whisper_config=self._config.whisper,
                llm_config=self._config.llm,
            )
            new_pipeline.set_sample_rate(self._config.audio.sample_rate)
            new_pipeline.preload_models(
                on_progress=lambda msg: self._post_ui("status", msg)
            )
            with self._pipeline_lock:
                # If the user switched models during a slow launch, keep theirs unless only this one can clean up.
                running = self._pipeline
                if running is None or (new_pipeline.cleanup_available and not running.cleanup_available):
                    self._pipeline = running = new_pipeline
            logger.info("Pipeline ready")
            self._post_ui("status", self._ready_status(running))
            self._post_ui("rebuild_menu")
        except ImportError as e:
            logger.error("Missing dependency: %s", e)
            self._post_ui("status", f"Missing package: {e.name or e}")
        except RuntimeError as e:
            if "MLX" in str(e):
                logger.error("MLX unavailable: %s", e)
                self._post_ui("status", "MLX unavailable — try ANE/raw or localhost LLM")
            else:
                logger.exception("Failed to initialize pipeline")
                self._post_ui("status", "Model load failed")
        except Exception:
            logger.exception("Failed to initialize pipeline")
            self._post_ui("status", "Model load failed")

        if list_input_devices():
            self._audio = AudioCapture(
                audio_config=self._config.audio,
                vad_config=self._config.vad,
                on_chunk_ready=self._on_chunk_ready,
            )
        else:
            logger.warning("No input devices found — waiting for hot-plug")
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    # ── Keyboard listener (AppKit) ──────────

    def _check_shortcut(self) -> None:
        from dictate.output import _accessibility_trusted
        from dictate.welcome import COMPLETED, mic_allowed

        now = time.monotonic()
        if now < self._next_shortcut_check or self._stop_event.is_set():
            return
        self._next_shortcut_check = now + 1
        previous = self._shortcut_issue
        listener = getattr(self, "_listener", None)
        if not mic_allowed():
            self._repairing_permissions = True
            issue = "Allow Microphone · Open setup"
        elif not _accessibility_trusted():
            self._repairing_permissions = True
            issue = "Allow Accessibility · Open setup"
        elif listener is not None and listener.is_alive() and not listener.enabled():
            issue = "Shortcut unavailable · Open setup"
            listener.stop()
            self._recording_locked = self._ptt_held = False
            if self._is_recording:
                self._stop_recording()
        elif listener is None or not listener.is_alive():
            issue = "Starting shortcut…" if listener is None else "Shortcut unavailable · Open setup"
            if listener is not None:
                listener.stop()
                self._next_shortcut_check = now + 5
                if self._is_recording:
                    self._recording_locked = self._ptt_held = False
                    self._stop_recording()
            self._start_keyboard_listener()
        else:
            issue = ""
            # A returning user restoring access already chose a model. Closing
            # step one resumes pending startup via Welcome.windowWillClose_.
            if self._repairing_permissions and not self._is_recording and not self._ptt_held:
                self._repairing_permissions = False
                if self._welcome is not None and self._welcome.step == 1 and COMPLETED.exists():
                    self._welcome.window.close()
        if issue != previous:
            self._shortcut_issue = issue
            logger.info("Shortcut: %s", issue or "listening")
            if previous and self._status_item.title == "○ " + previous:
                if issue:
                    self._status_item.title = "○ " + issue
                elif self._pipeline:
                    self._status_item.title = "● " + self._ready_status(self._pipeline)

    def _start_keyboard_listener(self) -> None:
        from pynput import keyboard
        from dictate.shortcut import ShortcutListener

        def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            if self._paused:
                return
            if key == self._config.keybinds.ptt_key:
                now = time.monotonic()
                if now - self._last_ptt_press < PTT_DEBOUNCE_S:
                    return  # macOS modifier double-fire — ignore
                self._last_ptt_press = now
                self._ptt_held = True
                if self._recording_locked:
                    self._recording_locked = False
                    self._stop_recording()
                else:
                    self._start_recording()
                return

            is_space = key == keyboard.Key.space or (
                isinstance(key, keyboard.KeyCode)
                and getattr(key, "char", None) in (" ", "\xa0")
            )
            if is_space and self._ptt_held:
                if self._audio and self._audio.is_recording and not self._recording_locked:
                    self._recording_locked = True
                    logger.info("Recording locked")

        def on_release(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            if key == self._config.keybinds.ptt_key:
                now = time.monotonic()
                if now - self._last_ptt_release < PTT_DEBOUNCE_S:
                    return  # macOS modifier double-fire — ignore
                self._last_ptt_release = now
                self._ptt_held = False
                if not self._recording_locked:
                    self._stop_recording(key_release=True)

        self._listener = ShortcutListener(on_press=on_press, on_release=on_release)
        self._listener.start()

    # ── Recording ──────────────────────────────────────────────────

    def _start_recording(self) -> None:
        if self._pipeline is None:
            return  # Keep setup progress or the retry action visible.
        if self._audio is None:
            self._post_ui("status", "No microphone detected")
            return
        if self._audio.is_recording:
            return
        # Pin the destination at key-down. Closing setup must never turn a
        # pending practice recording into a paste in another application.
        self._practice_id = self._welcome_id if self._welcome is not None else 0
        if self._practice_id:
            if self._welcome is None or self._welcome.step != 3 or self._reload_in_progress:
                return
            from dictate.welcome import mic_allowed
            if not mic_allowed():
                return
        try:
            with self._mic_lock:
                if self._prefs.smart_mic is True:
                    if self._refresh_smart_mic():
                        self._post_ui("rebuild_menu")
                    if self._smart_choice is None:
                        self._post_ui("status", "No approved mic · Choose Input Device")
                        return
                    self._audio.start(mic=self._smart_choice)
                else:
                    # A headset can renumber a separate USB mic without changing the set of indexes.
                    if self._prefs.device_name:
                        self._prefs.refresh_microphone()
                        if self._config.audio.device_id != self._prefs.device_id:
                            self._config.audio.device_id = self._prefs.device_id
                            self._post_ui("rebuild_menu")
                        if self._prefs.device_id is None and bluetooth_input():
                            self._post_ui("status", "Mic disconnected · Choose Input Device")
                            return
                    self._audio.start()
        except smart_mic.RouteChanged:
            self._post_ui("status", "Mic changed · Press again")
            return
        except Exception:
            logger.exception("Failed to start recording")
            self._post_ui("status", "Mic error — check connection")
            return
        self._is_recording = True
        if self._practice_id:
            self._post_ui("practice", str(self._practice_id), "", "")
        self._rms_history = deque([0.0] * 5, maxlen=5)
        self._post_ui("status", "Recording (Space to lock)")
        try:
            play_tone(
                self._config.tones,
                self._config.tones.start_hz,
                self._config.audio.sample_rate,
            )
        except Exception:
            logger.warning("Start tone failed, continuing without sound")

    def _stop_recording(self, *, key_release: bool = False) -> None:
        if self._audio is None or not self._audio.is_recording:
            return
        finish = (key_release and self._prefs.finish_word is True
                  and self._audio.recording_duration >= self._config.min_hold_to_process_s)
        duration = self._audio.stop(finish_word=finish)
        self._is_recording = False
        self._post_ui("icon", "idle")

        if duration < self._config.min_hold_to_process_s:
            self._post_ui("status", self._ready_status(self._pipeline) if self._pipeline else self._setup_status)
            return

        # Only play stop tone for real dictations (not accidental taps)
        try:
            play_tone(
                self._config.tones,
                self._config.tones.stop_hz,
                self._config.audio.sample_rate,
            )
        except Exception:
            logger.warning("Stop tone failed, continuing")

        self._post_ui("status", "Processing...")

    # ── Audio + worker ─────────────────────────────────────────────

    def _on_chunk_ready(self, audio: NDArray[np.int16]) -> None:
        self._work_queue.put((audio, self._practice_id))

    def _worker_loop(self) -> None:
        # Prime on the transcription worker while the user can already record.
        pipeline = self._pipeline
        if pipeline is not None and self._work_queue.empty() and not self._stop_event.is_set():
            pipeline.warm_up()
        del pipeline
        while not self._stop_event.is_set():
            try:
                audio, practice_id = self._work_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if self._stop_event.is_set():
                break
            if audio.size == 0:
                continue
            self._process_chunk(audio, practice_id)

    def _process_chunk(self, audio: NDArray[np.int16], practice_id: int = 0) -> None:
        with self._pipeline_lock:
            pipeline = self._pipeline
        if pipeline is None:
            return
        try:
            started = time.perf_counter()
            text = pipeline.process(audio)
            if practice_id:
                elapsed = round((time.perf_counter() - started) * 1000)
                self._post_ui("practice", str(practice_id), text or "", f"{elapsed} ms")
            elif text:
                output_succeeded = self._emit_output(text)
                # Record usage stats
                self._record_stats(text, audio)
                if not output_succeeded:
                    return  # Keep the actionable output error visible.
                if pipeline.cleanup_available and pipeline.last_cleanup_failed:
                    self._post_ui("status", "Ready (cleanup skipped)")
                    return
            self._post_ui("status", self._ready_status(pipeline))
        except RuntimeError as e:
            logger.error("Processing error: %s", e)
            self._post_ui("status", f"Error: {e}")
        except Exception:
            logger.exception("Processing error")
            self._post_ui("status", "Processing error — try again")

    def _record_stats(self, text: str, audio: NDArray[np.int16]) -> None:
        """Record usage statistics for a completed dictation."""
        try:
            from dictate.stats import UsageStats
            audio_seconds = len(audio) / 16_000  # 16kHz sample rate
            style = self._prefs.writing_style if self._prefs else "clean"
            stats = UsageStats.load()
            stats.record_dictation(text, audio_seconds=audio_seconds, style=style)
            stats.save()
        except Exception:
            logger.debug("Failed to record stats", exc_info=True)

    def _emit_output(self, text: str) -> bool:
        # Add to recent first so text isn't lost if output fails
        self._post_ui("recent", text)
        try:
            self._output.output(text)
            return True
        except PastePermissionError:
            logger.warning("Paste blocked by Accessibility permission; text saved to Recent")
            self._post_ui("status", "Paste blocked — enable Accessibility; text in Recent")
            return False
        except Exception:
            logger.exception("Output error — text saved to Recent")
            self._post_ui("status", "Output error — check Recent")
            return False

    # ── Shutdown ───────────────────────────────────────────────────

    def shutdown(self) -> None:
        logger.info("Shutting down...")
        if self._audio and self._audio.is_recording:
            self._audio.stop()
        self._stop_event.set()
        try:
            self._work_queue.put_nowait((np.zeros((0,), dtype=np.int16), 0))
        except queue.Full:
            pass
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=SHUTDOWN_TIMEOUT_SECONDS)
        if hasattr(self, "_listener"):
            self._listener.stop()
        self._cleanup_icon_temp_files()

    @staticmethod
    def _cleanup_icon_temp_files() -> None:
        try:
            cleanup_temp_files()
        except Exception:
            logger.debug("Icon temp file cleanup failed", exc_info=True)
