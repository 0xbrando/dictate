"""Entry point for the menu bar app: python -m dictate.menubar_main"""

import platform
import subprocess
import sys

if platform.system() != "Darwin":
    print("Dictate requires macOS with Apple Silicon. See https://github.com/0xbrando/dictate", file=sys.stderr)
    sys.exit(1)

import fcntl
import logging
import os
import signal
import time
from importlib.util import find_spec
from pathlib import Path

from dictate.api_http import api_urlopen, local_endpoint

# Disable HuggingFace telemetry — all inference is local
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"

# Suppress HuggingFace/tqdm progress bars globally.  Must be set before any
# huggingface_hub or tqdm import (parakeet_mlx imports them internally).
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"

# Load .env file if it exists (before importing config)
try:
    from dotenv import load_dotenv

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass

LOCK_FILE = Path.home() / "Library" / "Application Support" / "Dictate" / "dictate.lock"
LOG_FILE = Path.home() / "Library" / "Logs" / "Dictate" / "dictate.log"


def _config_command(args: list[str]) -> int:
    """Handle 'dictate config' subcommands.

    Usage:
        dictate config              Show all current settings
        dictate config show         Show all current settings
        dictate config set KEY VAL  Set a preference
        dictate config reset        Reset all preferences to defaults
        dictate config path         Show config file path
    """
    from dictate.presets import (
        Preferences, QUALITY_PRESETS, STT_PRESETS, WRITING_STYLES,
        INPUT_LANGUAGES, OUTPUT_LANGUAGES, PTT_KEYS, COMMAND_KEYS,
        SOUND_PRESETS, PREFS_DIR, PREFS_FILE,
    )

    W = "\033[97m"   # bright white
    G = "\033[32m"   # green
    Y = "\033[33m"   # yellow
    R = "\033[31m"   # red
    D = "\033[2m"    # dim
    B = "\033[1m"    # bold
    N = "\033[0m"    # reset

    # Valid config keys and their accepted values
    CONFIG_KEYS: dict[str, dict] = {
        "writing_style": {
            "description": "Writing style for LLM cleanup",
            "values": [s[0] for s in WRITING_STYLES],
            "type": "choice",
        },
        "quality": {
            "description": "Quality preset (LLM model size)",
            "values": list(range(len(QUALITY_PRESETS))),
            "aliases": {
                "api": 0, "fast": 1, "balanced": 2, "quality": 3,
            },
            "type": "int_or_alias",
        },
        "stt": {
            "description": "Speech-to-text engine",
            "values": list(range(len(STT_PRESETS))),
            "aliases": {p.engine.value: i for i, p in enumerate(STT_PRESETS)},
            "type": "int_or_alias",
        },
        "input_language": {
            "description": "Input language for transcription",
            "values": [lang[0] for lang in INPUT_LANGUAGES],
            "type": "choice",
        },
        "output_language": {
            "description": "Output language (translation target)",
            "values": [lang[0] for lang in OUTPUT_LANGUAGES],
            "type": "choice",
        },
        "ptt_key": {
            "description": "Push-to-talk key",
            "values": [k[0] for k in PTT_KEYS],
            "type": "choice",
        },
        "command_key": {
            "description": "Command key (lock recording)",
            "values": [k[0] for k in COMMAND_KEYS],
            "type": "choice",
        },
        "llm_cleanup": {
            "description": "Enable LLM text cleanup",
            "values": ["on", "off", "true", "false", "1", "0"],
            "type": "bool",
        },
        "sound": {
            "description": "Sound feedback preset",
            "values": list(range(len(SOUND_PRESETS))),
            "aliases": {p.style: i for i, p in enumerate(SOUND_PRESETS)},
            "type": "int_or_alias",
        },
        "llm_endpoint": {
            "description": "Local model server (localhost:port)",
            "type": "string",
        },
        "api_model": {
            "description": "Model name to ask the LLM endpoint for (Ollama needs one)",
            "type": "string",
        },
        "advanced_mode": {
            "description": "Enable advanced mode in menu bar",
            "values": ["on", "off", "true", "false", "1", "0"],
            "type": "bool",
        },
        "device_id": {
            "description": "Audio input device id, or auto to follow macOS default",
            "type": "device_id",
        },
    }

    subcmd = args[0] if args else "show"

    if subcmd == "path":
        print(str(PREFS_FILE))
        return 0

    if subcmd == "reset":
        prefs = Preferences()
        prefs.save()
        print(f"{G}✓{N} Preferences reset to defaults")
        return 0

    if subcmd == "set":
        if len(args) < 3:
            print(f"{R}Usage:{N} dictate config set KEY VALUE", file=sys.stderr)
            print(f"\n{W}Available keys:{N}")
            for key, info in CONFIG_KEYS.items():
                desc = info["description"]
                if info["type"] == "choice":
                    vals = ", ".join(str(v) for v in info["values"])
                    print(f"  {Y}{key}{N}  {D}{desc}{N}  [{vals}]")
                elif info["type"] == "int_or_alias":
                    aliases = info.get("aliases", {})
                    vals = ", ".join(str(v) for v in info["values"])
                    alias_str = ", ".join(aliases.keys()) if aliases else ""
                    print(f"  {Y}{key}{N}  {D}{desc}{N}  [{vals}] or [{alias_str}]")
                elif info["type"] == "bool":
                    print(f"  {Y}{key}{N}  {D}{desc}{N}  [on/off]")
                elif info["type"] == "device_id":
                    print(f"  {Y}{key}{N}  {D}{desc}{N}  [NUMBER/auto]")
                else:
                    print(f"  {Y}{key}{N}  {D}{desc}{N}")
            return 1

        key = args[1]
        value = args[2]

        if key not in CONFIG_KEYS:
            print(f"{R}Unknown key:{N} {key}", file=sys.stderr)
            print(f"{D}Available keys: {', '.join(CONFIG_KEYS.keys())}{N}", file=sys.stderr)
            return 1

        if key == "llm_endpoint" and not local_endpoint(value):
            print("Use a server on this Mac, like localhost:11434.", file=sys.stderr)
            return 1
        if key == "api_model" and "cloud" in value.lower():
            print("Choose a local model.", file=sys.stderr)
            return 1
        prefs = Preferences.load()
        info = CONFIG_KEYS[key]

        # Resolve the value based on type
        if info["type"] == "choice":
            if value not in info["values"]:
                print(f"{R}Invalid value:{N} {value}", file=sys.stderr)
                print(f"{D}Valid values: {', '.join(str(v) for v in info['values'])}{N}", file=sys.stderr)
                return 1
            resolved = value

        elif info["type"] == "int_or_alias":
            aliases = info.get("aliases", {})
            if value in aliases:
                resolved = aliases[value]
            elif value.isdigit() and int(value) in info["values"]:
                resolved = int(value)
            else:
                valid = list(str(v) for v in info["values"]) + list(aliases.keys())
                print(f"{R}Invalid value:{N} {value}", file=sys.stderr)
                print(f"{D}Valid values: {', '.join(valid)}{N}", file=sys.stderr)
                return 1

        elif info["type"] == "bool":
            if value.lower() in ("on", "true", "1"):
                resolved = True
            elif value.lower() in ("off", "false", "0"):
                resolved = False
            else:
                print(f"{R}Invalid value:{N} {value}. Use on/off", file=sys.stderr)
                return 1

        elif info["type"] == "string":
            resolved = value

        elif info["type"] == "device_id":
            if value.lower() in ("auto", "default", "system", "none"):
                resolved = None
            elif value.isdigit():
                resolved = int(value)
                try:
                    from dictate.audio import list_input_devices
                    valid_device_ids = {dev.index for dev in list_input_devices()}
                except Exception as e:
                    print(f"{R}Could not query input devices:{N} {e}", file=sys.stderr)
                    return 1
                if resolved not in valid_device_ids:
                    valid = ", ".join(str(i) for i in sorted(valid_device_ids)) or "none"
                    print(f"{R}Invalid device_id:{N} {value}", file=sys.stderr)
                    print(f"{D}Valid input devices: {valid}, or auto{N}", file=sys.stderr)
                    return 1
            else:
                print(f"{R}Invalid device_id:{N} {value}", file=sys.stderr)
                print(f"{D}Use a device number from 'dictate devices', or auto{N}", file=sys.stderr)
                return 1

        else:
            resolved = value

        # Map config key to Preferences field name
        field_map = {
            "quality": "quality_preset",
            "stt": "stt_preset",
            "sound": "sound_preset",
        }
        field_name = field_map.get(key, key)
        if key == "device_id":
            prefs.select_device(resolved)
        else:
            setattr(prefs, field_name, resolved)
        prefs.save()
        display_value = "auto" if key == "device_id" and resolved is None else value
        print(f"{G}✓{N} Set {W}{key}{N} = {Y}{display_value}{N}")
        return 0

    # Default: show config
    if subcmd not in ("show", "list", "get"):
        print(f"{R}Unknown subcommand:{N} {subcmd}", file=sys.stderr)
        print(f"{D}Usage: dictate config [show|set|reset|path]{N}", file=sys.stderr)
        return 1

    if not PREFS_FILE.exists():
        print(f"{D}No preferences file. Using defaults.{N}")
        prefs = Preferences()
    else:
        prefs = Preferences.load()

    # Display current config
    quality = QUALITY_PRESETS[prefs.quality_preset] if prefs.quality_preset < len(QUALITY_PRESETS) else None
    stt = STT_PRESETS[prefs.stt_preset] if prefs.stt_preset < len(STT_PRESETS) else None
    style_name = next((s[1] for s in WRITING_STYLES if s[0] == prefs.writing_style), prefs.writing_style)
    sound = SOUND_PRESETS[prefs.sound_preset] if prefs.sound_preset < len(SOUND_PRESETS) else None
    ptt_label = next((k[1] for k in PTT_KEYS if k[0] == prefs.ptt_key), prefs.ptt_key)
    cmd_label = next((k[1] for k in COMMAND_KEYS if k[0] == prefs.command_key), prefs.command_key)
    in_lang = next((l[1] for l in INPUT_LANGUAGES if l[0] == prefs.input_language), prefs.input_language)
    out_lang = next((l[1] for l in OUTPUT_LANGUAGES if l[0] == prefs.output_language), prefs.output_language)
    if prefs.device_id is None:
        device_value = "auto"
        device_label = f"{prefs.device_name} is not connected" if prefs.device_name else "Follow macOS default"
    else:
        device_value = str(prefs.device_id)
        try:
            from dictate.audio import get_device_name
            device_label = get_device_name(prefs.device_id)
        except Exception:
            device_label = "Unknown or unavailable"

    print(f"\n{W}{B}Dictate Config{N}\n")
    print(f"  {W}writing_style{N}   {Y}{prefs.writing_style}{N}  {D}({style_name}){N}")
    print(f"  {W}quality{N}         {Y}{prefs.quality_preset}{N}  {D}({quality.label if quality else 'Unknown'}){N}")
    print(f"  {W}stt{N}             {Y}{prefs.stt_preset}{N}  {D}({stt.label if stt else 'Unknown'}){N}")
    print(f"  {W}input_language{N}  {Y}{prefs.input_language}{N}  {D}({in_lang}){N}")
    print(f"  {W}output_language{N} {Y}{prefs.output_language}{N}  {D}({out_lang}){N}")
    print(f"  {W}ptt_key{N}         {Y}{prefs.ptt_key}{N}  {D}({ptt_label}){N}")
    print(f"  {W}command_key{N}     {Y}{prefs.command_key}{N}  {D}({cmd_label}){N}")
    print(f"  {W}device_id{N}       {Y}{device_value}{N}  {D}({device_label}){N}")
    print(f"  {W}llm_cleanup{N}     {Y}{'on' if prefs.llm_cleanup else 'off'}{N}")
    print(f"  {W}sound{N}           {Y}{prefs.sound_preset}{N}  {D}({sound.label if sound else 'Unknown'}){N}")
    print(f"  {W}llm_endpoint{N}    {Y}{prefs.llm_endpoint}{N}")
    print(f"  {W}api_model{N}       {Y}{prefs.api_model}{N}")
    print(f"  {W}advanced_mode{N}   {Y}{'on' if prefs.advanced_mode else 'off'}{N}")
    print()
    print(f"  {D}Config file: {PREFS_FILE}{N}")
    print(f"  {D}Use 'dictate config set KEY VALUE' to change a setting{N}")
    print()
    return 0


def _show_status() -> int:
    """Show system info and model status for troubleshooting."""
    from dictate import __version__
    from dictate.config import is_model_cached, get_cached_model_disk_size, WHISPER_MODEL
    from dictate.presets import (
        Preferences, QUALITY_PRESETS, STT_PRESETS, WRITING_STYLES,
        PREFS_DIR, PREFS_FILE,
    )

    W = "\033[97m"   # bright white
    G = "\033[32m"   # green
    Y = "\033[33m"   # yellow
    R = "\033[31m"   # red
    D = "\033[2m"    # dim
    B = "\033[1m"    # bold
    N = "\033[0m"    # reset

    print(f"\n{W}{B}Dictate Status{N}  {D}v{__version__}{N}\n")

    # System info
    import platform
    chip = platform.processor() or "unknown"
    mac_ver = platform.mac_ver()[0] or "unknown"
    py_ver = platform.python_version()
    print(f"  {W}System{N}")
    print(f"  macOS {mac_ver} · Python {py_ver} · {chip}")
    print()

    # Check if running
    try:
        result = subprocess.run(
            ["pgrep", "-f", "dictate.menubar_main"],
            capture_output=True, text=True, check=False,
        )
        pids = [p for p in result.stdout.strip().split("\n") if p and p != str(os.getpid())]
        if pids:
            print(f"  {W}Status{N}  {G}● Running{N} (PID {pids[0]})")
        else:
            print(f"  {W}Status{N}  {D}○ Not running{N}")
    except Exception:
        print(f"  {W}Status{N}  {D}? Unknown{N}")
    print()

    # Models
    print(f"  {W}Models{N}")
    whisper_cached = is_model_cached(WHISPER_MODEL)
    whisper_size = get_cached_model_disk_size(WHISPER_MODEL) if whisper_cached else "not downloaded"
    st = f"{G}✓{N}" if whisper_cached else f"{R}✗{N}"
    print(f"  {st} Whisper: {WHISPER_MODEL} ({whisper_size})")

    # Check Parakeet
    from dictate.mlx_check import is_mlx_available
    if not is_mlx_available():
        print(f"  {Y}⚠{N} Parakeet: MLX unavailable (Metal GPU init failed)")
    else:
        try:
            import parakeet_mlx  # noqa: F401
            print(f"  {G}✓{N} Parakeet: installed")
        except ImportError:
            print(f"  {D}○ Parakeet: not installed{N}")

    # LLM models
    from dictate.config import LLMModel
    for model in LLMModel:
        cached = is_model_cached(model.hf_repo)
        size = get_cached_model_disk_size(model.hf_repo) if cached else "not downloaded"
        st = f"{G}✓{N}" if cached else f"{D}○{N}"
        print(f"  {st} LLM {model.value}: {model.hf_repo} ({size})")
    print()

    # Preferences
    print(f"  {W}Preferences{N}")
    print(f"  Config dir: {PREFS_DIR}")
    if PREFS_FILE.exists():
        prefs = Preferences.load()
        quality = QUALITY_PRESETS[prefs.quality_preset] if prefs.quality_preset < len(QUALITY_PRESETS) else None
        stt = STT_PRESETS[prefs.stt_preset] if prefs.stt_preset < len(STT_PRESETS) else None
        style_name = next((s[1] for s in WRITING_STYLES if s[0] == prefs.writing_style), prefs.writing_style)
        print(f"  Quality: {quality.label if quality else 'Unknown'}")
        print(f"  STT: {stt.label if stt else 'Unknown'}")
        print(f"  Writing style: {style_name}")
        print(f"  LLM cleanup: {'on' if prefs.llm_cleanup else 'off'}")
        print(f"  Input language: {prefs.input_language}")
        print(f"  Output language: {prefs.output_language}")
        print(f"  PTT key: {prefs.ptt_key}")
        if prefs.device_id is None:
            missing = f", {prefs.device_name} is not connected" if prefs.device_name else ""
            print(f"  Input device: auto (follow macOS default{missing})")
        else:
            try:
                from dictate.audio import get_device_name
                device_name = get_device_name(prefs.device_id)
            except Exception:
                device_name = "unknown or unavailable"
            print(f"  Input device: [{prefs.device_id}] {device_name}")
    else:
        print(f"  {D}No preferences file (will use defaults){N}")
    print()

    # Log file
    if LOG_FILE.exists():
        size = LOG_FILE.stat().st_size
        if size > 1024 * 1024:
            size_str = f"{size / 1024 / 1024:.1f} MB"
        elif size > 1024:
            size_str = f"{size / 1024:.1f} KB"
        else:
            size_str = f"{size} bytes"
        print(f"  {W}Logs{N}")
        print(f"  {LOG_FILE} ({size_str})")
    print()

    return 0


def _show_stats() -> int:
    """Show usage statistics."""
    from dictate.stats import UsageStats

    W = "\033[97m"   # bright white
    Y = "\033[33m"   # yellow
    D = "\033[2m"    # dim
    B = "\033[1m"    # bold
    N = "\033[0m"    # reset

    stats = UsageStats.load()

    if stats.total_dictations == 0:
        print(f"\n{D}No dictations recorded yet. Start talking!{N}\n")
        return 0

    print(f"\n{W}{B}Dictate Stats{N}\n")
    print(f"  {W}Dictations{N}      {Y}{stats.total_dictations:,}{N}")
    print(f"  {W}Words{N}           {Y}{stats.total_words:,}{N}")
    print(f"  {W}Characters{N}      {Y}{stats.total_characters:,}{N}")
    print(f"  {W}Audio recorded{N}  {Y}{stats.format_duration(stats.total_audio_seconds)}{N}")
    print()

    # Average words per dictation
    avg_words = stats.total_words / stats.total_dictations
    print(f"  {W}Avg words/dictation{N}  {Y}{avg_words:.1f}{N}")

    # Time info
    print(f"  {W}First use{N}       {D}{stats.format_time_ago(stats.first_use)}{N}")
    print(f"  {W}Last use{N}        {D}{stats.format_time_ago(stats.last_use)}{N}")

    # Writing styles breakdown
    if stats.styles_used:
        print(f"\n  {W}Writing Styles{N}")
        for style, count in sorted(stats.styles_used.items(), key=lambda x: -x[1]):
            pct = (count / stats.total_dictations) * 100
            bar = "█" * max(1, int(pct / 5))
            print(f"  {D}{bar}{N} {Y}{style}{N} {D}({count}, {pct:.0f}%){N}")
    print()
    return 0


def _run_doctor() -> int:
    """Run diagnostic checks and report issues."""
    from dictate import __version__
    from dictate.config import is_model_cached, WHISPER_MODEL

    W = "\033[97m"
    G = "\033[32m"
    Y = "\033[33m"
    R = "\033[31m"
    D = "\033[2m"
    B = "\033[1m"
    N = "\033[0m"

    print(f"\n{W}{B}Dictate Doctor{N}  {D}v{__version__}{N}\n")

    issues = []
    warnings = []

    # 1. Check macOS version
    import platform
    mac_ver = platform.mac_ver()[0]
    if mac_ver:
        major = int(mac_ver.split(".")[0])
        if major >= 14:
            print(f"  {G}✓{N} macOS {mac_ver} (supported)")
        elif major >= 13:
            print(f"  {Y}⚠{N} macOS {mac_ver} (may work, 14+ recommended)")
            warnings.append("macOS 14+ recommended for best MLX performance")
        else:
            print(f"  {R}✗{N} macOS {mac_ver} (too old — need 13+)")
            issues.append("macOS 13+ required for Apple Silicon MLX")
    else:
        print(f"  {Y}?{N} Could not detect macOS version")

    # 2. Check Apple Silicon
    chip = platform.processor()
    if "arm" in chip.lower():
        print(f"  {G}✓{N} Apple Silicon ({chip})")
    else:
        print(f"  {R}✗{N} Processor: {chip} (Apple Silicon required)")
        issues.append("Apple Silicon required for MLX inference")

    # 3. Check Python version
    py_ver = platform.python_version()
    py_major, py_minor = int(py_ver.split(".")[0]), int(py_ver.split(".")[1])
    if py_major == 3 and 11 <= py_minor <= 13:
        print(f"  {G}✓{N} Python {py_ver}")
    elif py_major == 3 and py_minor >= 14:
        print(f"  {Y}⚠{N} Python {py_ver} (some dependencies may not support 3.14+)")
        warnings.append("Python 3.14+ has limited package support")
    else:
        print(f"  {R}✗{N} Python {py_ver} (need 3.11+)")
        issues.append("Python 3.11+ required")

    # 4. Check microphone access
    print()
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        input_devices = [d for d in devices if d.get("max_input_channels", 0) > 0]
        if input_devices:
            default_input = sd.query_devices(kind="input")
            name = default_input.get("name", "Unknown")
            print(f"  {G}✓{N} Microphone: {name}")
            print(f"    {D}{len(input_devices)} input device(s) available{N}")
        else:
            print(f"  {R}✗{N} No input devices found")
            issues.append("No microphone detected — check System Settings > Sound")
    except Exception as e:
        print(f"  {Y}⚠{N} Could not check microphone: {e}")
        warnings.append("Could not query audio devices — sounddevice may not be installed")

    # 5. Check Whisper model
    print()
    if is_model_cached(WHISPER_MODEL):
        print(f"  {G}✓{N} Whisper model cached")
    else:
        print(f"  {Y}⚠{N} Whisper model not downloaded yet")
        warnings.append(f"Whisper model ({WHISPER_MODEL}) will download on first use (~1.5 GB)")

    # 6. Check Parakeet
    from dictate.mlx_check import is_mlx_available
    if not is_mlx_available():
        print(f"  {Y}⚠{N} Parakeet: MLX unavailable (Metal GPU init failed)")
        warnings.append(
            "MLX cannot initialize Metal GPU — MLX STT/LLM disabled. "
            "Use ANE/raw dictation, a localhost LLM server, or check macOS compatibility."
        )
    else:
        try:
            import parakeet_mlx  # noqa: F401
            print(f"  {G}✓{N} Parakeet STT available")
        except ImportError:
            print(f"  {D}○{N} Parakeet not installed (optional — Whisper is default)")

    # 7. Check LLM endpoint (if configured for API mode)
    from dictate.presets import Preferences, PREFS_FILE
    if PREFS_FILE.exists():
        prefs = Preferences.load()
        if prefs.is_api_backend:
            import urllib.request
            import urllib.error
            url = prefs.validated_api_url.replace("/chat/completions", "/models")
            try:
                if not url:
                    raise urllib.error.URLError("Blocked endpoint")
                with api_urlopen(urllib.request.Request(url), timeout=3):
                    pass
                print(f"  {G}✓{N} LLM endpoint reachable: {prefs.llm_endpoint}")
            except (urllib.error.URLError, OSError):
                print(f"  {Y}⚠{N} LLM endpoint not reachable: {prefs.llm_endpoint}")
                warnings.append(f"LLM endpoint ({prefs.llm_endpoint}) is not responding")

    # 8. Check disk space
    print()
    import shutil
    total, used, free = shutil.disk_usage(Path.home())
    free_gb = free / (1024 ** 3)
    if free_gb > 10:
        print(f"  {G}✓{N} Disk space: {free_gb:.1f} GB free")
    elif free_gb > 3:
        print(f"  {Y}⚠{N} Disk space: {free_gb:.1f} GB free (getting low)")
        warnings.append("Less than 10 GB free — model downloads may fail")
    else:
        print(f"  {R}✗{N} Disk space: {free_gb:.1f} GB free (critically low)")
        issues.append("Less than 3 GB free — Dictate needs space for models")

    # 9. Check accessibility permissions
    print()
    try:
        # Check if we can detect key events (rough proxy for accessibility)
        import Quartz  # noqa: F401
        print(f"  {G}✓{N} Quartz framework available (key detection)")
        from dictate.output import _accessibility_trusted
        if _accessibility_trusted():
            print(f"  {G}✓{N} Pasting allowed from this terminal app")
        else:
            print(f"  {Y}⚠{N} Pasting blocked from this terminal app")
            warnings.append(
                "Allow your terminal app in System Settings > Privacy & Security > Accessibility, then reopen "
                "Dictate. A copy that opens at login may need its own permission"
            )
    except ImportError:
        print(f"  {Y}⚠{N} Quartz not available — key detection may not work")
        warnings.append("Quartz framework not available")

    # 10. Check for duplicate instances
    try:
        result = subprocess.run(
            ["pgrep", "-f", "dictate.menubar_main"],
            capture_output=True, text=True, check=False,
        )
        pids = [p for p in result.stdout.strip().split("\n") if p and p != str(os.getpid())]
        if len(pids) > 1:
            print(f"  {Y}⚠{N} Multiple instances running (PIDs: {', '.join(pids)})")
            warnings.append("Multiple Dictate instances — run 'pkill -f dictate.menubar_main' to clean up")
        elif len(pids) == 1:
            print(f"  {G}✓{N} One instance running (PID {pids[0]})")
        else:
            print(f"  {D}○{N} Dictate not currently running")
    except Exception:
        pass

    # Summary
    print()
    if issues:
        print(f"  {R}{B}Issues ({len(issues)}):{N}")
        for issue in issues:
            print(f"  {R}  • {issue}{N}")
    if warnings:
        print(f"  {Y}{B}Warnings ({len(warnings)}):{N}")
        for warning in warnings:
            print(f"  {Y}  • {warning}{N}")
    if not issues and not warnings:
        print(f"  {G}{B}All checks passed!{N} Dictate should work correctly.")
    elif not issues:
        print(f"\n  {G}No critical issues.{N} Warnings are informational.")
    else:
        print(f"\n  {R}Fix the issues above before running Dictate.{N}")
    print()

    return 1 if issues else 0


def _list_devices() -> int:
    """List available audio input devices."""
    W = "\033[97m"
    G = "\033[32m"
    Y = "\033[33m"
    D = "\033[2m"
    B = "\033[1m"
    N = "\033[0m"

    print(f"\n{W}{B}Audio Input Devices{N}\n")

    try:
        from dictate.audio import list_input_devices
        from dictate.presets import Preferences
        devices = list_input_devices()
        prefs = Preferences.load()
    except ImportError:
        print(f"  {Y}⚠{N} sounddevice not installed")
        return 1
    except Exception as e:
        print(f"  {Y}⚠{N} Could not query devices: {e}")
        return 1

    if not devices:
        print(f"  {D}No input devices found.{N}")
        print(f"  {D}Check System Settings > Sound > Input.{N}")
        return 1

    selected_device = next((d for d in devices if d.index == prefs.device_id), None)
    if prefs.device_id is None and prefs.device_name:
        print(f"  {Y}{prefs.device_name} is not connected. Using the macOS default input.{N}\n")
    elif prefs.device_id is None:
        print(f"  {D}Using: follow macOS default input{N}\n")
    elif selected_device is not None:
        print(f"  {D}Using: [{selected_device.index}] {selected_device.name}{N}\n")
    else:
        print(f"  {Y}Using unavailable device_id: {prefs.device_id}{N}\n")

    for dev in devices:
        is_selected = dev.index == prefs.device_id or (prefs.device_id is None and dev.is_default)
        labels = []
        if is_selected:
            labels.append("selected")
        if dev.is_default:
            labels.append("macOS default")
        suffix = f"  {G}← {', '.join(labels)}{N}" if labels else ""
        marker = f"{G}●{N}" if is_selected else f"{D}○{N}"
        print(f"  {marker} [{W}{dev.index}{N}] {dev.name}{suffix}")

    print()
    print(f"  {D}Set input device: dictate config set device_id <NUMBER>{N}")
    print(f"  {D}Reset to default: dictate config set device_id auto{N}")
    print()
    return 0


def _run_update(check_only: bool = False, from_github: bool = False) -> int:
    """Update Dictate to the latest version.

    Args:
        check_only: Only check for a newer version — do not install.
        from_github: Force install from GitHub instead of PyPI.
    """
    from dictate import __version__

    W = "\033[97m"
    G = "\033[32m"
    Y = "\033[33m"
    R = "\033[31m"
    D = "\033[2m"
    B = "\033[1m"
    N = "\033[0m"

    GITHUB_REPO = "https://github.com/0xbrando/dictate.git"

    print(f"\n{W}{B}Dictate Update{N}  {D}current: v{__version__}{N}\n")

    if find_spec("pip") is None:  # Homebrew and uv manage their own copies
        print("  This copy is updated by the tool that installed it:")
        print(f"  {D}Homebrew:{N} brew update && brew upgrade dictate")
        print(f"  {D}uv:{N}       uv tool upgrade dictate-mlx\n")
        return 1

    if check_only:
        print(f"  {D}Checking for updates...{N}")
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "index", "versions", "dictate-mlx"],
                capture_output=True, text=True, check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                # Parse latest version from pip index output
                for line in result.stdout.strip().split("\n"):
                    if "Available versions:" in line or "LATEST:" in line:
                        print(f"  {G}PyPI:{N} {line.strip()}")
                        break
                else:
                    print(f"  {D}PyPI: {result.stdout.strip()}{N}")
            else:
                print(f"  {Y}Could not check PyPI.{N}")
        except Exception:
            print(f"  {Y}Could not check PyPI.{N}")
        print(f"\n  {D}Run 'dictate update' to install the latest version.{N}\n")
        return 0

    # --- Install ---
    if from_github:
        print(f"  {W}Installing from GitHub...{N}")
        install_cmd = [
            sys.executable, "-m", "pip", "install", "--upgrade",
            f"git+{GITHUB_REPO}",
        ]
    else:
        print(f"  {W}Checking PyPI...{N}")
        install_cmd = [
            sys.executable, "-m", "pip", "install", "--upgrade", "dictate-mlx",
        ]

    try:
        result = subprocess.run(
            install_cmd, capture_output=True, text=True, check=False,
        )

        if result.returncode != 0:
            print(f"\n  {R}✗ Update failed{N}")
            if result.stderr:
                # Show last few lines of error
                err_lines = result.stderr.strip().split("\n")[-3:]
                for line in err_lines:
                    print(f"  {D}{line}{N}")
            return 1

        # Check new version
        ver_result = subprocess.run(
            [sys.executable, "-c", "from dictate import __version__; print(__version__)"],
            capture_output=True, text=True, check=False,
        )
        new_version = ver_result.stdout.strip() if ver_result.returncode == 0 else "unknown"

        if new_version == __version__:
            print(f"\n  {G}✓ Already up to date{N} (v{__version__})")
        else:
            print(f"\n  {G}✓ Updated{N} v{__version__} → v{new_version}")

    except Exception as e:
        print(f"\n  {R}✗ Update failed:{N} {e}")
        return 1

    # Kill any running menu bar instance
    try:
        result = subprocess.run(
            ["pgrep", "-f", "dictate.menubar_main"],
            capture_output=True, text=True, check=False,
        )
        pids = [p for p in result.stdout.strip().split("\n") if p and p != str(os.getpid())]
        if pids:
            print(f"  {D}Stopping running instance (PID {pids[0]})...{N}")
            subprocess.run(
                ["pkill", "-f", "dictate\\.menubar_main"],
                capture_output=True, check=False,
            )
            time.sleep(0.5)

            # Relaunch
            try:
                subprocess.Popen(
                    [sys.executable, "-m", "dictate.menubar_main"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                print(f"  {G}✓ Restarted{N}")
            except Exception:
                print(f"  {Y}Run 'dictate' to restart.{N}")
    except Exception:
        pass

    print()
    
    return 0


def _acquire_singleton_lock() -> int | None:
    """Acquire an exclusive lock to prevent duplicate instances.

    Returns the lock fd on success, or None if another instance is running.
    The fd must be kept open for the lifetime of the process.
    """
    import errno
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.write(fd, f"{os.getpid()}\n".encode())
        os.ftruncate(fd, os.lseek(fd, 0, os.SEEK_CUR))
        return fd
    except OSError as e:
        os.close(fd)
        if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
            return None  # Another instance holds the lock
        # Unexpected OS error — log it so the user can debug
        print(f"Lock file error: {e}", file=sys.stderr)
        return None


def _first_time_download() -> None:
    """Download models before daemonizing so users see progress in the terminal.

    Only runs when models aren't cached yet (first install). Returning users
    skip this instantly since everything is already on disk.
    """
    try:
        tty = open("/dev/tty", "w")
    except OSError:
        return  # no terminal attached

    try:
        from dictate.config import is_model_cached
        from dictate.presets import Preferences, QUALITY_PRESETS, STT_PRESETS

        prefs = Preferences.load()
        stt = STT_PRESETS[min(prefs.stt_preset, len(STT_PRESETS) - 1)]
        quality = QUALITY_PRESETS[min(prefs.quality_preset, len(QUALITY_PRESETS) - 1)]

        # Collect models that need downloading: (label, description, hf_repo)
        needed: list[tuple[str, str, str]] = []

        # STT model (skip for ANE — it manages its own CoreML models)
        from dictate.config import STTEngine
        if stt.engine != STTEngine.ANE and not is_model_cached(stt.model):
            needed.append((
                "Speech recognition",
                "Turns speech into text on your Mac",
                stt.model,
            ))

        # LLM model (skip for API backend)
        from dictate.config import LLMBackend
        if (prefs.llm_cleanup and prefs.writing_style != "raw"
                and quality.backend != LLMBackend.API
                and not is_model_cached(quality.llm_model.hf_repo)):
            needed.append((
                "Text cleanup",
                "Adds punctuation and fixes grammar on your Mac",
                quality.llm_model.hf_repo,
            ))

        if not needed:
            return  # everything cached, skip

        D = "\033[2m"
        W = "\033[97m"
        G = "\033[32m"
        O = "\033[93m"
        R = "\033[0m"
        BAR_WIDTH = 30

        tty.write(f"  {W}First-time setup{R} {D}— downloading only the selected models{R}\n\n")
        tty.flush()

        from dictate.model_download import download_model, get_model_size_gb

        for i, (label, desc, repo) in enumerate(needed, 1):
            size = get_model_size_gb(repo)
            size_str = f"~{size:.1f} GB" if size else ""
            tty.write(f"  {O}[{i}/{len(needed)}]{R} {label}")
            if size_str:
                tty.write(f" {D}({size_str}){R}")
            tty.write(f"\n  {D}{desc}{R}\n")
            tty.write(f"  {D}{'░' * BAR_WIDTH}{R}   0%")
            tty.flush()

            last_pct = [0]

            def on_progress(
                pct: float,
                _t=tty, _lp=last_pct,
                _bw=BAR_WIDTH, _O=O, _D=D, _R=R,
            ) -> None:
                p = int(pct)
                if p <= _lp[0]:
                    return
                _lp[0] = p
                filled = int(_bw * p / 100)
                bar = "█" * filled + "░" * (_bw - filled)
                _t.write(f"\r  {_O}{bar}{_R} {p:3d}%")
                _t.flush()

            try:
                download_model(repo, progress_callback=on_progress)
                bar_done = "█" * BAR_WIDTH
                tty.write(f"\r  {G}{bar_done}{R} {G}done{R}\n\n")
            except Exception as e:
                tty.write(f"\n  {D}Download failed: {e} — will retry on next launch.{R}\n\n")

            tty.flush()

        tty.write(f"  {G}All set!{R} {D}Your models are saved on this Mac.{R}\n\n")
        tty.flush()
    except Exception:
        pass  # don't block startup on any error
    finally:
        tty.close()


def _daemonize() -> None:
    """Re-launch as a detached background process.

    os.fork() is incompatible with macOS AppKit/ObjC — the forked child
    crashes with objc_initializeAfterForkError.  Instead we spawn a fresh
    subprocess with --foreground so the child runs the app directly.
    """
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(LOG_FILE.parent, 0o700)
    log_fd = open(LOG_FILE, "a")
    try:
        subprocess.Popen(
            [sys.executable, "-m", "dictate.menubar_main", "--foreground"],
            stdout=log_fd,
            stderr=log_fd,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as e:
        print(f"Background launch failed ({e}), running in foreground", file=sys.stderr)
        log_fd.close()
        return
    log_fd.close()
    os._exit(0)


def setup_logging() -> None:
    from logging.handlers import RotatingFileHandler

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(LOG_FILE.parent, 0o700)
    handler = RotatingFileHandler(
        LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3,  # 5 MB, keep 3 backups
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    os.chmod(LOG_FILE, 0o600)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    # Also log to stderr when in foreground
    if "--foreground" in sys.argv or "-f" in sys.argv:
        root.addHandler(logging.StreamHandler())
    for name in ("urllib3", "httpx", "mlx", "transformers", "tokenizers", "sounddevice"):
        logging.getLogger(name).setLevel(logging.ERROR)


def main() -> int:
    # Handle --version flag
    if "--version" in sys.argv or "-V" in sys.argv:
        from dictate import __version__
        print(f"dictate {__version__}")
        return 0

    # Handle --help flag
    if "--help" in sys.argv or "-h" in sys.argv:
        from dictate import __version__
        print(f"dictate v{__version__} — local push-to-talk dictation for macOS")
        print()
        print("Usage: dictate [COMMAND] [OPTIONS]")
        print()
        print("Commands:")
        print("  (default)       Launch Dictate in the menu bar")
        print("  config          View and modify preferences")
        print("  stats           Show usage statistics")
        print("  status          Show system info and model status")
        print("  doctor          Run diagnostic checks")
        print("  devices         List audio input devices")
        print("  update          Update to the latest version")
        print("  update --check  Check for updates without installing")
        print("  update --github Install latest from GitHub")
        print()
        print("Options:")
        print("  -f, --foreground  Run in foreground (show logs)")
        print("  -V, --version     Show version and exit")
        print("  -h, --help        Show this help and exit")
        print()
        print("Config examples:")
        print("  dictate config                    Show current settings")
        print("  dictate config set writing_style professional")
        print("  dictate config set quality fast")
        print("  dictate config set ptt_key cmd_r")
        print("  dictate config reset              Reset to defaults")
        print()
        print("https://github.com/0xbrando/dictate")
        return 0

    # Handle config command
    if "config" in sys.argv:
        config_idx = sys.argv.index("config")
        return _config_command(sys.argv[config_idx + 1:])

    # Handle stats command
    if "stats" in sys.argv:
        return _show_stats()

    # Handle status command
    if "status" in sys.argv:
        return _show_status()

    # Handle doctor command
    if "doctor" in sys.argv:
        return _run_doctor()

    # Handle devices command
    if "devices" in sys.argv:
        return _list_devices()

    # Handle update command
    if "update" in sys.argv or "--update" in sys.argv:
        check_only = "--check" in sys.argv
        from_github = "--github" in sys.argv
        return _run_update(check_only=check_only, from_github=from_github)
    
    # Show banner by writing directly to /dev/tty so it always appears in the
    # terminal even when stdout/stderr are redirected (e.g. via nohup).
    foreground = bool(getattr(sys, "frozen", False)) or "--foreground" in sys.argv or "-f" in sys.argv
    try:
        _tty = open("/dev/tty", "w")
    except OSError:
        _tty = None

    if _tty is not None:
        try:
            from dictate import __version__
            Y = "\033[33m"    # yellow/dark orange
            O = "\033[93m"    # bright yellow/orange
            W = "\033[97m"    # bright white
            G = "\033[32m"    # green
            D = "\033[2m"     # dim
            B = "\033[1m"     # bold
            R = "\033[0m"     # reset

            # Auto-detect chip, mic, and PTT key for the banner
            _chip = _mic = ""
            _ptt_label = "Left Ctrl"
            try:
                from dictate.presets import detect_chip, Preferences, PTT_KEYS
                _chip = detect_chip()
                _prefs = Preferences.load()
                _ptt_label = next(
                    (label for key, label in PTT_KEYS if key == _prefs.ptt_key),
                    "Left Ctrl",
                )
            except Exception:
                pass
            try:
                import sounddevice as _sd
                _dev = _sd.query_devices(kind="input")
                _mic = _dev["name"] if isinstance(_dev, dict) else ""
            except Exception:
                _mic = "System Default"

            _hw_line = f"  {D}{_chip}"
            if _mic:
                _hw_line += f" · {_mic}"
            _hw_line += f"{R}\n"

            _tty.write(f"""
{O}      __   _      __        __
{O} ____/ /  (_)____/ /_____ _/ /____
{Y}/ __  /  / / ___/ __/ __ `/ __/ _ \\
{Y}/ /_/ /  / / /__/ /_/ /_/ / /_/  __/
{Y}\\__,_/  /_/\\___/\\__/\\__,_/\\__/\\___/{R}

  {W}{B}Dictate {__version__}{R}  {D}Push-to-talk dictation for Mac{R}
{_hw_line}
""")
            _tty.flush()
            _tty.close()
            _tty = None

            # Download models (first-time only) — shows progress in terminal
            if not foreground:
                _first_time_download()

            _tty = open("/dev/tty", "w")
            _tty.write(f"""  {O}Dictate is running in your menu bar.{R}

  {W}HOW TO USE{R}
  {D}Hold{R} {O}{_ptt_label}{R}       {D}talk, release to transcribe{R}
  {D}Hold{R} {O}{_ptt_label} + Space{R}  {D}lock recording (hands-free){R}
  {D}Tap{R}  {O}{_ptt_label}{R}       {D}to stop locked recording{R}
  {D}Change the key, engine, model, and more from the menu bar icon.{R}

  {W}TIPS{R}
  {D}Choose Input Device to switch microphones.{R}
  {D}Choose Recent to paste a previous dictation again.{R}
  {D}For the original transcript, choose Writing Style and select Raw.{R}

  {D}You can close this window. Dictate will keep running.{R}
  {D}To start automatically, open Advanced... and choose Launch at Login.{R}
""")
            _tty.flush()
        except Exception:
            pass
        finally:
            _tty.close()

    # Daemonize if not already in foreground mode
    if not foreground:
        _daemonize()

    setup_logging()
    logger = logging.getLogger(__name__)

    lock_fd = _acquire_singleton_lock()
    if lock_fd is None:
        logger.error("Another instance of Dictate is already running. Exiting.")
        print("Dictate is already running.", file=sys.stderr)
        return 1

    logger.info("Starting Dictate menu bar app (pid=%d)", os.getpid())

    try:
        from dictate.menubar import DictateMenuBarApp

        app = DictateMenuBarApp()
        app.start_app()
        return 0
    except KeyboardInterrupt:
        logger.info("Interrupted")
        return 130
    except Exception:
        logger.exception("Fatal error")
        return 1
    finally:
        os.close(lock_fd)


if __name__ == "__main__":
    sys.exit(main())
