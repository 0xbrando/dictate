"""Quality presets and preferences persistence for the menu bar app."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dictate.config import LLMBackend, LLMModel, STTEngine
from dictate.llm_discovery import _clean_model_name, discover_llm

logger = logging.getLogger(__name__)


# ── Hardware detection ─────────────────────────────────────────


def detect_chip() -> str:
    """Detect Apple Silicon chip family (e.g. 'M1', 'M2', 'M3', 'M4', 'M5', 'Ultra')."""
    try:
        raw = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            timeout=2,
        ).strip()
        # e.g. "Apple M2", "Apple M3 Pro", "Apple M4 Ultra"
        return raw.replace("Apple ", "")
    except Exception as e:
        logger.warning("Could not detect chip: %s", e)
        return "Unknown"


def recommended_quality_preset() -> int:
    """Return the best quality preset index for this hardware.

    Presets: [0]=API, [1]=Qwen2.5-1.5B, [2]=Qwen3.5-2B, [3]=Qwen3.5-4B
    """
    chip = detect_chip().lower()
    if "ultra" in chip or "max" in chip:
        return 3  # Max quality - 4B (plenty fast on Ultra/Max)
    return 2  # Balanced - Qwen3.5-2B (good default for all chips)


PREFS_DIR = Path.home() / "Library" / "Application Support" / "Dictate"
PREFS_FILE = PREFS_DIR / "preferences.json"
DICTIONARY_FILE = PREFS_DIR / "dictionary.json"

# Languages supported by Parakeet TDT v3 / ANE (25 European languages + Russian)
# Source: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
PARAKEET_LANGUAGES = frozenset({
    "auto", "en", "bg", "hr", "cs", "da", "nl", "et", "fi", "fr", "de", "el",
    "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv",
    "ru", "uk",
})

# Qwen3-ASR: 30 languages and 22 Chinese dialects, not a superset of Parakeet.
# Source: https://huggingface.co/Qwen/Qwen3-ASR-0.6B
QWEN3_ASR_LANGUAGES = frozenset({
    "auto", "zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it",
    "ko", "ru", "th", "vi", "ja", "tr", "hi", "ms", "nl", "sv", "da",
    "fi", "pl", "cs", "fil", "tl", "fa", "el", "hu", "mk", "ro",
})

INPUT_LANGUAGES = [
    ("auto", "Auto-detect"),
    ("en", "English"),
    ("pl", "Polish"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("nl", "Dutch"),
    ("ja", "Japanese"),
    ("zh", "Chinese"),
    ("ko", "Korean"),
    ("ru", "Russian"),
]

OUTPUT_LANGUAGES = [
    ("auto", "Same as input"),
    ("en", "English"),
    ("pl", "Polish"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("nl", "Dutch"),
    ("ja", "Japanese"),
    ("zh", "Chinese"),
    ("ko", "Korean"),
    ("ru", "Russian"),
]


@dataclass
class QualityPreset:
    label: str
    llm_model: LLMModel
    backend: LLMBackend = LLMBackend.LOCAL
    description: str = ""


QUALITY_PRESETS: list[QualityPreset] = [
    QualityPreset(
        label="API Server",
        llm_model=LLMModel.QWEN25_1_5B,
        backend=LLMBackend.API,
        description="Use localhost API server (LM Studio, Ollama, etc.)",
    ),
    QualityPreset(
        label="Fast (1.5B)",
        llm_model=LLMModel.QWEN25_1_5B,
        description="Lowest RAM, quick cleanup",
    ),
    QualityPreset(
        label="Balanced (2B)",
        llm_model=LLMModel.QWEN35_2B,
        description="Default, best speed/quality tradeoff",
    ),
    QualityPreset(
        label="Quality (4B)",
        llm_model=LLMModel.QWEN35_4B,
        description="Slower, best polish",
    ),
]


@dataclass
class SoundPreset:
    label: str
    start_hz: int
    stop_hz: int
    style: str = "simple"


SOUND_PRESETS: list[SoundPreset] = [
    SoundPreset(label="Soft Pop", start_hz=880, stop_hz=660, style="soft_pop"),
    SoundPreset(label="Chime", start_hz=880, stop_hz=660, style="chime"),
    SoundPreset(label="Warm Harmonic", start_hz=880, stop_hz=660, style="warm"),
    SoundPreset(label="Subtle Click", start_hz=1000, stop_hz=800, style="click"),
    SoundPreset(label="Marimba", start_hz=880, stop_hz=660, style="marimba"),
    SoundPreset(label="Simple Beep", start_hz=880, stop_hz=440, style="simple"),
    SoundPreset(label="None", start_hz=0, stop_hz=0, style="simple"),
]


PTT_KEYS: list[tuple[str, str]] = [
    ("ctrl_l", "Left Control"),
    ("ctrl_r", "Right Control"),
    ("cmd_r", "Right Command"),
    ("alt_l", "Left Option"),
    ("alt_r", "Right Option"),
]

COMMAND_KEYS: list[tuple[str, str]] = [
    ("none", "Disabled"),
    ("alt_r", "Right Option"),
    ("alt_l", "Left Option"),
    ("cmd_r", "Right Command"),
    ("ctrl_r", "Right Control"),
]


@dataclass
class STTPreset:
    label: str
    engine: STTEngine
    model: str
    description: str = ""


STT_PRESETS: list[STTPreset] = [
    STTPreset(
        label="ANE (Neural Engine)",
        engine=STTEngine.ANE,
        model="parakeet-ultra-coreml",
        description="ANE-accelerated, frees GPU",
    ),
    STTPreset(
        label="Qwen3-ASR",
        engine=STTEngine.QWEN3_ASR,
        model="mlx-community/Qwen3-ASR-0.6B-8bit",
        description="30 languages, fast",
    ),
    STTPreset(
        label="Parakeet",
        engine=STTEngine.PARAKEET,
        model="mlx-community/parakeet-tdt-0.6b-v3",
        description="25 languages, fastest",
    ),
    STTPreset(
        label="Whisper",
        engine=STTEngine.WHISPER,
        model="mlx-community/whisper-large-v3-turbo",
        description="99+ languages",
    ),
]


WRITING_STYLES: list[tuple[str, str, str]] = [
    ("clean", "Clean Up", "Fixes punctuation, keeps your words"),
    ("professional", "Professional", "Polished tone and grammar"),
    ("bullets", "Bullet Points", "Rewrites as concise bullet points"),
    ("email", "Email", "Formats as a polished email"),
    ("slack", "Slack/Chat", "Concise, conversational message"),
    ("technical", "Technical", "Precise technical wording"),
    ("tweet", "Tweet", "Short social post"),
    ("raw", "Raw", "No LLM rewrite"),
]


@dataclass
class Preferences:
    device_id: int | None = None
    device_name: str | None = None  # macOS renumbers microphones, so load() finds it by name
    quality_preset: int = 1  # index into QUALITY_PRESETS (default: Speedy 1.5B)
    stt_preset: int = 0  # index into STT_PRESETS (default: ANE)
    input_language: str = "auto"
    output_language: str = "auto"
    llm_cleanup: bool = True
    sound_preset: int = 0  # index into SOUND_PRESETS (default: Soft Pop)
    writing_style: str = "clean"  # key into WRITING_STYLES
    ptt_key: str = "ctrl_l"  # key into PTT_KEYS
    command_key: str = "none"  # key into COMMAND_KEYS
    api_url: str = "http://localhost:8005/v1/chat/completions"
    llm_endpoint: str = "localhost:11434"  # LLM endpoint for API backend
    api_model: str = "default"  # model name to ask the endpoint for
    advanced_mode: bool = False
    # Cached discovered model name (not saved, refreshed on launch)
    _discovered_model: str | None = field(default=None, repr=False)

    def save(self) -> None:
        data = asdict(self)
        # Remove cached discovery
        data.pop("_discovered_model", None)
        data["_prefs_version"] = 8  # v8: Qwen3-ASR STT, Qwen3.5-2B LLM
        try:
            PREFS_DIR.mkdir(parents=True, exist_ok=True)
            os.chmod(PREFS_DIR, 0o700)
            PREFS_FILE.write_text(json.dumps(data, indent=2))
            os.chmod(PREFS_FILE, 0o600)
        except OSError:
            logger.exception("Failed to save preferences")

    @classmethod
    def load(cls) -> Preferences:
        if not PREFS_FILE.exists():
            # First launch: auto-detect best settings for this hardware
            chip = detect_chip()
            preset = recommended_quality_preset()
            # Default to ANE (index 0); fall back to Parakeet (index 2) if unavailable.
            # Qwen3-ASR is excellent, but it is an optional extra and may not be installed.
            stt = 0  # default: ANE on Neural Engine
            try:
                from dictate.transcribe import ANETranscriber
                if not ANETranscriber.is_available():
                    stt = 2  # Parakeet on GPU
                    logger.info("ANE binary not found — falling back to Parakeet STT")
            except Exception:
                stt = 2  # Parakeet fallback
            logger.info("First launch on %s — quality preset %d, stt preset %d", chip, preset, stt)
            prefs = cls(quality_preset=preset, stt_preset=stt)
            prefs._refresh_discovery()  # Discover model at startup
            prefs.save()
            return prefs
        try:
            data = json.loads(PREFS_FILE.read_text())
            # Migrate preset indexes across versions:
            # v1: [0]=API, [1]=3B, [2]=7B, [3]=14B
            # v2: [0]=API, [1]=0.5B, [2]=1.5B, [3]=3B, [4]=7B, [5]=14B
            # v3: [0]=API, [1]=1.5B, [2]=3B, [3]=7B, [4]=14B  (0.5B removed)
            # v4: same as v3 but adds llm_endpoint field
            # v5: STT presets: inserted ANE at index 1, Whisper moved 1→2
            # v6: LLM presets: [0]=API, [1]=Qwen2.5-1.5B, [2]=Qwen2.5-3B
            # v7: STT presets reordered: [0]=ANE, [1]=Parakeet, [2]=Whisper
            raw_preset = data.get("quality_preset", 1)
            version = data.get("_prefs_version", 1)
            if version == 1 and raw_preset >= 1:
                raw_preset += 1  # v1 1→2, 2→3, 3→4
            elif version == 2:
                if raw_preset <= 1:
                    raw_preset = max(0, raw_preset)  # API stays 0, 0.5B→1.5B(1)
                elif raw_preset >= 2:
                    raw_preset -= 1  # 2→1, 3→2, 4→3, 5→4

            # v5→v6: Qwen3 reasoning models replaced with Qwen2.5 instruction models
            # v5: [0]=API, [1]=Qwen3-0.6B, [2]=Qwen3-1.7B, [3]=Qwen2.5-3B
            # v6: [0]=API, [1]=Qwen2.5-1.5B, [2]=Qwen2.5-3B
            if version <= 5 and raw_preset in (1, 2):
                raw_preset = 1  # Qwen3 0.6B/1.7B → Qwen2.5 1.5B
            elif version <= 5 and raw_preset == 3:
                raw_preset = 2  # Qwen2.5 3B stays at index 2
            # v7→v8: inserted Qwen3.5-2B at index 2, Qwen2.5-3B moved 2→3
            # v7: [0]=API, [1]=Qwen2.5-1.5B, [2]=Qwen2.5-3B
            # v8: [0]=API, [1]=Qwen2.5-1.5B, [2]=Qwen3.5-2B, [3]=Qwen2.5-3B
            if version <= 7 and raw_preset == 2:
                raw_preset = 3  # Qwen2.5-3B 2→3
            # Clamp to valid range
            raw_preset = min(raw_preset, len(QUALITY_PRESETS) - 1)

            # Migrate STT preset:
            # v4 had [0]=Parakeet, [1]=Whisper
            # v5-v6 had [0]=Parakeet, [1]=ANE, [2]=Whisper
            # v7 has [0]=ANE, [1]=Parakeet, [2]=Whisper
            # v8 has [0]=ANE, [1]=Qwen3-ASR, [2]=Parakeet, [3]=Whisper
            raw_stt = data.get("stt_preset", 0)
            if version <= 4 and raw_stt >= 1:
                raw_stt += 1  # Whisper 1→2
            # v5/v6→v7: swap Parakeet(0)↔ANE(1), Whisper(2) stays
            if version <= 6:
                if raw_stt == 0:
                    raw_stt = 1  # Parakeet 0→1
                elif raw_stt == 1:
                    raw_stt = 0  # ANE 1→0
            # v7→v8: inserted Qwen3-ASR at index 1, Parakeet 1→2, Whisper 2→3
            if version <= 7 and raw_stt >= 1:
                raw_stt += 1  # shift Parakeet and Whisper down

            prefs = cls(
                device_id=data.get("device_id"),
                device_name=data.get("device_name"),
                quality_preset=raw_preset,
                stt_preset=raw_stt,
                input_language=data.get("input_language", "auto"),
                output_language=data.get("output_language", "auto"),
                llm_cleanup=data.get("llm_cleanup", True),
                sound_preset=data.get("sound_preset", 0),
                writing_style=data.get("writing_style", "clean"),
                ptt_key=data.get("ptt_key", "ctrl_l"),
                command_key=data.get("command_key", "none"),
                api_url=data.get("api_url", "http://localhost:8005/v1/chat/completions"),
                llm_endpoint=data.get("llm_endpoint", "localhost:11434"),
                api_model=data.get("api_model", "default"),
                advanced_mode=data.get("advanced_mode", False),
            )
            prefs._find_microphone()
            prefs._refresh_discovery()  # Discover model at startup
            return prefs
        except (json.JSONDecodeError, OSError):
            logger.exception("Failed to load preferences, using defaults")
            prefs = cls()
            prefs._refresh_discovery()
            return prefs

    def select_device(self, device_id: int | None) -> None:
        """Choose a microphone, or None to follow the macOS default."""
        self.device_id = device_id
        self.device_name = (self._microphone_names() or {}).get(device_id)

    @staticmethod
    def _microphone_names() -> dict[int | None, str] | None:
        try:
            from dictate.audio import list_input_devices
            return {dev.index: dev.name for dev in list_input_devices()}
        except Exception:
            logger.warning("Could not list microphones", exc_info=True)
            return None

    def _find_microphone(self) -> None:
        """Match the saved microphone's name to its current number."""
        if self.device_name is None:
            return  # a number with no name was saved before 2.5.6, so the menu bar app asks about it
        names = self._microphone_names()
        if names is not None and names.get(self.device_id) != self.device_name:
            self.device_id = next((i for i, name in names.items() if name == self.device_name), None)
            if self.device_id is None:
                logger.warning("%s is not connected, using the macOS default", self.device_name)

    def _refresh_discovery(self) -> None:
        """Refresh the discovered model name from the endpoint."""
        if self.backend == LLMBackend.API:
            url = self._endpoint_to_api_url(self.llm_endpoint)
            if not self._is_safe_api_url(url) and os.environ.get("DICTATE_ALLOW_REMOTE_API") != "1":
                self._discovered_model = None
                return
            result = discover_llm(self.llm_endpoint)
            if result.is_available:
                self._discovered_model = result.name
            else:
                self._discovered_model = None
        else:
            self._discovered_model = None

    def update_endpoint(self, new_endpoint: str) -> None:
        """Update the LLM endpoint and refresh discovery."""
        self.llm_endpoint = new_endpoint
        self._refresh_discovery()

    @property
    def llm_model(self) -> LLMModel:
        idx = max(0, min(self.quality_preset, len(QUALITY_PRESETS) - 1))
        return QUALITY_PRESETS[idx].llm_model

    @property
    def backend(self) -> LLMBackend:
        idx = max(0, min(self.quality_preset, len(QUALITY_PRESETS) - 1))
        return QUALITY_PRESETS[idx].backend

    @property
    def is_api_backend(self) -> bool:
        """Check if using API backend (either old API or new endpoint-based)."""
        return self.backend == LLMBackend.API

    @property
    def discovered_model_display(self) -> str:
        """Get the display name for the discovered model.

        Returns something like "qwen3-coder:30b via localhost:11434" or
        "No local model found".
        """
        if self.backend != LLMBackend.API:
            return ""
        if self.api_model != "default":
            return _clean_model_name(self.api_model)
        if not self._discovered_model:
            return "No local model found"
        return _clean_model_name(self._discovered_model)

    @property
    def stt_engine(self) -> STTEngine:
        idx = max(0, min(self.stt_preset, len(STT_PRESETS) - 1))
        return STT_PRESETS[idx].engine

    @property
    def stt_model(self) -> str:
        idx = max(0, min(self.stt_preset, len(STT_PRESETS) - 1))
        return STT_PRESETS[idx].model

    @property
    def whisper_language(self) -> str | None:
        return None if self.input_language == "auto" else self.input_language

    @property
    def llm_output_language(self) -> str | None:
        return None if self.output_language == "auto" else self.output_language

    @property
    def sound(self) -> SoundPreset:
        idx = max(0, min(self.sound_preset, len(SOUND_PRESETS) - 1))
        return SOUND_PRESETS[idx]

    @staticmethod
    def _is_safe_api_url(url: str) -> bool:
        """Only allow localhost API URLs unless explicitly overridden."""
        try:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https"):
                return False
            host = parsed.hostname or ""
            return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")
        except Exception:
            return False

    @staticmethod
    def _endpoint_to_api_url(endpoint: str) -> str:
        """Normalize a user endpoint into an OpenAI-compatible chat URL."""
        fallback = "http://localhost:8005/v1/chat/completions"
        endpoint = endpoint.strip()
        if not endpoint:
            return fallback

        if "://" in endpoint:
            parsed = urlparse(endpoint)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                return fallback
            scheme = parsed.scheme
            netloc = parsed.netloc
        else:
            endpoint = endpoint.split("/")[0]
            parsed = urlparse(f"//{endpoint}")
            if not parsed.netloc:
                return fallback
            host = parsed.hostname or ""
            scheme = "http" if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") else "https"
            netloc = parsed.netloc

        return f"{scheme}://{netloc}/v1/chat/completions"

    @property
    def validated_api_url(self) -> str:
        """Get the API URL to use.

        For API backend, uses the endpoint. For local, uses the legacy api_url.
        """
        if self.backend == LLMBackend.API:
            url = self._endpoint_to_api_url(self.llm_endpoint)
            # Apply same localhost safety check as legacy path
            if not self._is_safe_api_url(url):
                if os.environ.get("DICTATE_ALLOW_REMOTE_API") == "1":
                    logger.warning(
                        "Remote API endpoint allowed via DICTATE_ALLOW_REMOTE_API: %s", url
                    )
                else:
                    logger.warning(
                        "Blocked non-localhost endpoint: %s (set DICTATE_ALLOW_REMOTE_API=1 to override)",
                        url,
                    )
                    return "http://localhost:8005/v1/chat/completions"
            return url

        # Legacy local backend uses the stored api_url
        if self._is_safe_api_url(self.api_url):
            return self.api_url
        if os.environ.get("DICTATE_ALLOW_REMOTE_API") == "1":
            logger.warning("Remote API URL allowed via DICTATE_ALLOW_REMOTE_API: %s", self.api_url)
            return self.api_url
        logger.warning(
            "Blocked non-localhost API URL: %s (set DICTATE_ALLOW_REMOTE_API=1 to override)",
            self.api_url,
        )
        return "http://localhost:8005/v1/chat/completions"

    @property
    def ptt_pynput_key(self) -> "Key":
        from pynput import keyboard

        key_map = {
            "ctrl_l": keyboard.Key.ctrl_l,
            "ctrl_r": keyboard.Key.ctrl_r,
            "cmd_r": keyboard.Key.cmd_r,
            "alt_l": keyboard.Key.alt_l,
            "alt_r": keyboard.Key.alt_r,
        }
        return key_map.get(self.ptt_key, keyboard.Key.ctrl_l)

    @property
    def command_pynput_key(self) -> "Key | None":
        if self.command_key == "none":
            return None
        from pynput import keyboard

        key_map = {
            "ctrl_l": keyboard.Key.ctrl_l,
            "ctrl_r": keyboard.Key.ctrl_r,
            "cmd_r": keyboard.Key.cmd_r,
            "alt_l": keyboard.Key.alt_l,
            "alt_r": keyboard.Key.alt_r,
        }
        return key_map.get(self.command_key)

    @staticmethod
    def load_dictionary() -> list[str]:
        if not DICTIONARY_FILE.exists():
            return []
        try:
            data = json.loads(DICTIONARY_FILE.read_text())
            if isinstance(data, list):
                return [str(w) for w in data]
            if isinstance(data, dict) and "words" in data:
                return [str(w) for w in data["words"]]
        except (json.JSONDecodeError, OSError):
            logger.warning("Failed to load dictionary")
        return []

    @staticmethod
    def save_dictionary(words: list[str]) -> None:
        PREFS_DIR.mkdir(parents=True, exist_ok=True)
        DICTIONARY_FILE.write_text(json.dumps({"words": words}, indent=2))
        os.chmod(DICTIONARY_FILE, 0o600)
