"""Speech-to-text transcription and text cleanup."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import selectors
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import TYPE_CHECKING

# Suppress huggingface/tqdm progress bars (must be set before imports)
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

if TYPE_CHECKING:
    from numpy.typing import NDArray
    import numpy as np

    from dictate.config import LLMConfig, WhisperConfig

from dictate.api_http import allows_cleanup, api_urlopen, is_local_url

logger = logging.getLogger(__name__)

ANE_TIMEOUT_SECONDS = 30
API_TIMEOUT_SECONDS = 15
LOCAL_LLM_TIMEOUT_SECONDS = 10
# Enough for a short clip to become an email. A model that starts rambling runs past it.
MIN_OUTPUT_TOKENS = 100
MLX_UNAVAILABLE_HINT = (
    "Check macOS/Metal compatibility, disable LLM cleanup for raw ANE dictation, "
    "or point the API backend at a localhost LLM server."
)


def _private_tmp_dir() -> str:
    """Return a private temp directory for audio files (owner-only access)."""
    from pathlib import Path

    d = Path.home() / "Library" / "Application Support" / "Dictate" / "tmp"
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    return str(d)


@contextlib.contextmanager
def _temp_wav_context(audio: "NDArray[np.int16]", sample_rate: int):
    """Context manager for creating and cleaning up temporary WAV files."""
    from scipy.io.wavfile import write as wav_write

    fd, path = tempfile.mkstemp(suffix=".wav", prefix="dictate_", dir=_private_tmp_dir())
    os.close(fd)
    try:
        try:
            wav_write(path, sample_rate, audio)
        except OSError as e:
            # Clean up the temp file if write failed
            try:
                os.remove(path)
            except OSError:
                pass
            raise RuntimeError(f"Failed to save temporary WAV file (disk full?): {e}") from e
        yield path
    finally:
        try:
            os.remove(path)
        except OSError as e:
            logger.warning("Failed to remove temp file %s: %s", path, e)


def _samples(audio: "NDArray[np.int16]") -> "NDArray[np.float32]":
    """Speech as 16 kHz floats. Given a file instead, these libraries need FFmpeg, which Dictate doesn't install."""
    return audio.flatten().astype("float32") / 32768.0


class WhisperTranscriber:
    def __init__(self, config: "WhisperConfig") -> None:
        self._config = config
        # The menu changes the shared config before the next engine has loaded.
        self._model = config.model
        self._model_loaded = False

    def load_model(self) -> None:
        if self._model_loaded:
            return

        print(f"   Whisper: {self._model}...", end=" ", flush=True)

        from dictate.mlx_check import is_mlx_available
        if not is_mlx_available():
            raise RuntimeError(
                "MLX cannot initialize Metal GPU on this system. "
                f"Whisper STT requires MLX. {MLX_UNAVAILABLE_HINT}"
            )

        try:
            import mlx_whisper
        except ImportError:
            raise ImportError(
                "mlx-whisper is required for the Whisper engine. "
                "Install it with: pip install mlx-whisper"
            )
        import numpy as np

        silent_audio = np.zeros(16000, dtype=np.int16)

        mlx_whisper.transcribe(
            _samples(silent_audio),
            path_or_hf_repo=self._model,
            language=self._config.language,
        )
        self._model_loaded = True
        print("✓")

    def transcribe(
        self,
        audio: "NDArray[np.int16]",
        sample_rate: int,
        language: str | None = None,
    ) -> str:
        import mlx_whisper

        if not self._model_loaded:
            logger.info("Lazy-loading Whisper model: %s", self._model)
            # Flag set after first successful transcribe() call below

        transcribe_language = language if language is not None else self._config.language

        result = mlx_whisper.transcribe(
            _samples(audio),
            path_or_hf_repo=self._model,
            language=transcribe_language,
        )
        self._model_loaded = True
        text = result.get("text", "")
        return str(text) if isinstance(text, str) else ""


def _dedup_transcription(text: str) -> str:
    """Remove repeated phrases from transcription output.

    TDT models (like Parakeet) can sometimes produce the same phrase twice.
    Detects if the second half of the text repeats the first half.
    """
    words = text.split()
    n = len(words)
    if n < 4:
        return text

    # Check if the text is a repeated phrase (exact duplicate)
    half = n // 2
    first_half = " ".join(words[:half])
    second_half = " ".join(words[half : half * 2])
    if n % 2 == 0 and first_half.lower() == second_half.lower():
        logger.info("Deduped repeated transcription: %d words → %d", n, half)
        return " ".join(words[:half])

    # Check for off-by-one repetitions (odd word count)
    if n >= 5:
        for split_at in (half, half + 1):
            if split_at >= n:
                continue
            a = " ".join(words[:split_at]).lower()
            b = " ".join(words[split_at:]).lower()
            if a == b:
                logger.info("Deduped repeated transcription: %d words → %d", n, split_at)
                return " ".join(words[:split_at])

    return text


class ParakeetTranscriber:
    """Speech-to-text using NVIDIA Parakeet TDT via MLX — much faster than Whisper."""

    def __init__(self, config: "WhisperConfig") -> None:
        self._config = config
        self._model = None

    def load_model(self) -> None:
        if self._model is not None:
            return

        from dictate.mlx_check import is_mlx_available
        if not is_mlx_available():
            raise RuntimeError(
                "MLX cannot initialize Metal GPU on this system. "
                f"Parakeet STT requires MLX. {MLX_UNAVAILABLE_HINT}"
            )

        try:
            from parakeet_mlx import from_pretrained
        except ImportError:
            raise ImportError(
                "parakeet-mlx is required for the Parakeet engine. "
                "Install it with: pip install parakeet-mlx"
            )

        model_name = self._config.model
        print(f"   Parakeet: {model_name}...", end=" ", flush=True)
        import mlx.core as mx

        model = from_pretrained(model_name)
        mx.eval(model.parameters())  # MLX can't finish loading on another thread, and dictation runs on one
        self._model = model
        print("✓")

    def transcribe(
        self,
        audio: "NDArray[np.int16]",
        sample_rate: int,
        language: str | None = None,
    ) -> str:
        if self._model is None:
            self.load_model()

        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        mel = get_logmel(mx.array(_samples(audio)), self._model.preprocessor_config)
        text = getattr(self._model.generate(mel)[0], "text", "")
        text = str(text).strip() if isinstance(text, str) else ""
        return _dedup_transcription(text)


class Qwen3ASRTranscriber:
    """Speech-to-text using Qwen3-ASR via mlx-audio: 30 languages, faster than Whisper."""

    def __init__(self, config: "WhisperConfig") -> None:
        self._config = config
        self._model = None

    @staticmethod
    def is_available() -> bool:
        """Check if mlx-audio is installed with STT support."""
        import importlib.util

        # Menus must not initialize Metal or import the ML stack on the UI thread.
        try:
            return importlib.util.find_spec("mlx_audio") is not None
        except (ImportError, ValueError):
            return False

    def load_model(self) -> None:
        if self._model is not None:
            return

        from dictate.mlx_check import is_mlx_available
        if not is_mlx_available():
            raise RuntimeError(
                "MLX cannot initialize Metal GPU on this system. "
                f"Qwen3-ASR requires MLX. {MLX_UNAVAILABLE_HINT}"
            )

        try:
            from mlx_audio.stt.utils import load
        except ImportError:
            raise ImportError(
                "mlx-audio is required for the Qwen3-ASR engine. "
                "Install it with: pip install mlx-audio"
            )

        model_name = self._config.model
        print(f"   Qwen3-ASR: {model_name}...", end=" ", flush=True)
        self._model = load(model_name)
        print("✓")

    def transcribe(
        self,
        audio: "NDArray[np.int16]",
        sample_rate: int,
        language: str | None = None,
    ) -> str:
        if self._model is None:
            self.load_model()

        with _temp_wav_context(audio, sample_rate) as path:
            kwargs: dict = {}
            language = language if language is not None else self._config.language
            if language:
                # Map ISO codes to full names for Qwen3-ASR
                lang_map = {
                    "en": "English", "zh": "Chinese", "ja": "Japanese",
                    "ko": "Korean", "es": "Spanish", "fr": "French",
                    "de": "German", "it": "Italian", "pt": "Portuguese",
                    "nl": "Dutch", "ru": "Russian", "pl": "Polish",
                }
                kwargs["language"] = lang_map.get(language, language)
            result = self._model.generate(path, **kwargs)
            text = getattr(result, "text", "")
            text = str(text).strip() if isinstance(text, str) else ""
            return _dedup_transcription(text)


class ANETranscriber:
    """Speech-to-text using Apple Neural Engine via the dictate-stt Swift CLI."""

    _BINARY_NAME = "dictate-stt"

    def __init__(self, config: "WhisperConfig", binary_path: str | None = None) -> None:
        self._config = config
        self._binary = binary_path or self._find_binary()
        self._model_loaded = False
        self._server: subprocess.Popen[str] | None = None

    @staticmethod
    def _find_binary() -> str | None:
        """Locate the dictate-stt binary in PATH or known build locations."""
        import shutil

        import sys
        from pathlib import Path

        if getattr(sys, "frozen", False):
            helper = Path(sys.executable).with_name("dictate-stt")
            return str(helper) if helper.is_file() and os.access(helper, os.X_OK) else None

        found = shutil.which("dictate-stt")
        if found:
            return found

        # Check relative to this file: app bundle and dev build
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidates = [
            os.path.join(base, "MacOS", "dictate-stt"),
            os.path.join(base, "swift-stt", ".build", "release", "dictate-stt"),
            os.path.join(base, "..", "swift-stt", ".build", "release", "dictate-stt"),
        ]
        for path in candidates:
            path = os.path.realpath(path)
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path

        return None

    @staticmethod
    def is_available() -> bool:
        """Check if ANE transcription is available (binary exists + macOS 14+)."""
        import platform

        if platform.system() != "Darwin":
            return False

        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            try:
                if int(mac_ver.split(".")[0]) < 14:
                    return False
            except (ValueError, IndexError):
                return False

        return bool(ANETranscriber._find_binary())

    @staticmethod
    def _readline_with_timeout(stream, timeout: float) -> str:
        selector = selectors.DefaultSelector()
        try:
            selector.register(stream, selectors.EVENT_READ)
            events = selector.select(timeout)
            if not events:
                raise subprocess.TimeoutExpired("dictate-stt serve", timeout)
            return stream.readline()
        finally:
            selector.close()

    def _stop_server(self) -> None:
        proc = self._server
        self._server = None
        self._model_loaded = False
        if not proc:
            return
        with contextlib.suppress(Exception):
            if proc.stdin:
                proc.stdin.close()
        if proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2)
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                proc.kill()

    def load_model(self, timeout: float = 600) -> None:
        """Start the persistent Swift helper and load CoreML models once."""
        if self._model_loaded:
            return

        if not self._binary:
            raise RuntimeError(
                "dictate-stt binary not found. Build it with: "
                "cd swift-stt && swift build -c release"
            )

        print(f"   ANE STT: {self._binary}...", end=" ", flush=True)
        try:
            self._server = subprocess.Popen(
                [self._binary, "serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                # Inherit stderr so model/download logs cannot fill an unread pipe.
                stderr=None,
                text=True,
                encoding="utf-8",  # Swift's JSON protocol is UTF-8, including under Finder's locale.
                bufsize=1,
            )

            if not self._server.stdout:
                raise RuntimeError("dictate-stt serve did not expose stdout")

            line = self._readline_with_timeout(self._server.stdout, timeout)
            if not line:
                raise RuntimeError("dictate-stt serve exited early; see helper logs")

            ready = json.loads(line)
            if not ready.get("ready"):
                raise RuntimeError(f"dictate-stt serve did not become ready: {line.strip()}")
        except FileNotFoundError:
            raise RuntimeError(f"dictate-stt not found at: {self._binary}")
        except subprocess.TimeoutExpired:
            self._stop_server()
            raise RuntimeError("dictate-stt model load timed out")
        except json.JSONDecodeError as e:
            self._stop_server()
            raise RuntimeError(f"dictate-stt serve returned invalid JSON: {e}") from e
        except Exception:
            self._stop_server()
            raise

        self._model_loaded = True
        print("\u2713")

    def _ask_server(self, wav_path: str) -> dict:
        if not self._server or not self._server.stdin or not self._server.stdout:
            raise RuntimeError("dictate-stt serve is not running")
        self._server.stdin.write(json.dumps({"path": wav_path}) + "\n")
        self._server.stdin.flush()
        reply = json.loads(self._readline_with_timeout(self._server.stdout, ANE_TIMEOUT_SECONDS))
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def transcribe(
        self,
        audio: "NDArray[np.int16]",
        sample_rate: int,
        language: str | None = None,  # unused — FluidAudio handles language internally
    ) -> str:
        """Return the text, or "" for silence. Raises if the recording could not be read."""
        if not self._binary:
            raise RuntimeError("dictate-stt binary not found")

        if not self._model_loaded or not self._server or self._server.poll() is not None:
            self._model_loaded = False
            self.load_model()

        # ANE requires >= 1 second of audio. Pad short clips with silence.
        min_samples = sample_rate  # 1 second
        if len(audio) < min_samples:
            import numpy as np
            audio = np.pad(audio, (0, min_samples - len(audio)), mode="constant")

        with _temp_wav_context(audio, sample_rate) as wav_path:
            try:
                try:
                    result = self._ask_server(wav_path)
                except (OSError, ValueError, RuntimeError) as e:
                    # A timeout is not retried: the wait has been long enough already.
                    logger.warning("ANE helper failed, restarting it for one more try: %s", e)
                    self._stop_server()
                    # The models are already on disk, so a restart takes seconds. Don't hold the clip for 10 minutes.
                    self.load_model(timeout=60)
                    result = self._ask_server(wav_path)
            except Exception as e:
                logger.error("ANE transcription failed: %s", e)
                # Discard the outstanding response before accepting another clip.
                self._stop_server()
                raise RuntimeError("speech engine failed, please say that again") from e

        logger.info("ANE transcribed in %dms", result.get("duration_ms", 0))
        return _dedup_transcription(str(result.get("text", "")).strip())

    def __del__(self) -> None:
        self._stop_server()


# ── Shared postprocessing ────────────────────────────────────────


def _openers_said(text: str, config: "LLMConfig", output_language: str | None) -> str:
    """The speech to look for openers in. A translation cannot start with the speaker's English one."""
    return text if (output_language or config.output_language or "en") == "en" else ""


def _is_speakers_opener(opener: str, spoken: str, rest: str) -> bool:
    """True if the speaker started with this opener and the rest of the reply has lost it."""
    opener, spoken, rest = (" ".join(re.findall(r"\w+", s.lower())) for s in (opener, spoken, rest))
    started_with_it = re.match(rf"(?:(?:um|uh|oh|ah|so|well|yeah|yes|okay|ok|like|and|but|the) )*{opener}\b", spoken)
    count = rf"\b{opener}\b"
    return bool(started_with_it) and len(re.findall(count, spoken)) > len(re.findall(count, rest))


def _postprocess(text: str, spoken: str = "") -> str:
    """Clean up LLM output: strip special tokens, quotes, and preambles the speaker didn't say."""
    special_tokens = [
        "<|end|>",
        "<|endoftext|>",
        "<|im_end|>",
        "<|eot_id|>",
        "</s>",
    ]
    for token in special_tokens:
        text = text.replace(token, "")
    # Strip <think>...</think> blocks from reasoning models (Qwen3, DeepSeek R1)
    # Handle both closed and incomplete think blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Also strip incomplete think blocks (when max_tokens cuts off generation)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    text = text.strip()

    preambles = [
        "Sure, here's the corrected text:",
        "Sure, here is the corrected text:",
        "Sure, here's the text:",
        "Sure, here is the text:",
        "Sure, here you go:",
        "Sure!",
        "Sure:",
        "Sure,",
        "Here's the corrected text:",
        "Here is the corrected text:",
        "Here's the formatted text:",
        "Here is the formatted text:",
        "Here's the text:",
        "Here is the text:",
        "Here you go:",
        "Here it is:",
        "Corrected text:",
        "Corrected:",
        "Fixed text:",
        "Fixed:",
        "Formatted text:",
        "Formatted:",
        "The corrected text is:",
        "The corrected text:",
        "The text:",
        "I've corrected the text:",
        "I have corrected the text:",
        "I fixed the text:",
        "Of course!",
        "Of course:",
        "Of course,",
        "Certainly!",
        "Certainly:",
        "Certainly,",
        "Output:",
        "Result:",
        "Answer:",
    ]

    said = ""
    for preamble in preambles:
        if text.lower().startswith(preamble.lower()):
            rest = text[len(preamble) :].strip()
            if _is_speakers_opener(preamble, spoken, rest):
                said = text[: len(text) - len(rest)]
            text = rest
    text = said + text

    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    if len(text) >= 2 and text.startswith("'") and text.endswith("'"):
        text = text[1:-1]

    text = text.lstrip("\n")

    lines = text.split("\n")
    if not lines:
        return text

    first_line = lines[0].strip()
    if len(lines) > 1 and lines[1].strip() == first_line:
        logger.warning("Detected repetition in LLM output, truncating")
        return first_line

    return text


# ── Text cleaners ────────────────────────────────────────────────


def _token_limit(text: str, ceiling: int) -> int:
    """Room to return all of the text: a token is at least one byte in any language."""
    return min(ceiling, max(MIN_OUTPUT_TOKENS, len(text.encode())))


class TextCleaner:
    """Cleans up transcription text using a local MLX model."""

    def __init__(self, config: "LLMConfig") -> None:
        self._config = config
        self._model = None
        self._tokenizer = None
        self._last_cleanup_failed = False
        self._generation_lock = threading.Lock()

    def load_model(self) -> None:
        if self._model is not None:
            return

        from dictate.mlx_check import is_mlx_available
        if not is_mlx_available():
            raise RuntimeError(
                "MLX cannot initialize Metal GPU on this system. "
                f"Local LLM cleanup requires MLX. {MLX_UNAVAILABLE_HINT}"
            )

        from mlx_lm import load

        print(f"   LLM: {self._config.model}...", end=" ", flush=True)
        self._model, self._tokenizer = load(self._config.model, tokenizer_config={"trust_remote_code": False})
        print("✓")

    def cleanup(self, text: str, output_language: str | None = None) -> str:
        if not self._config.enabled:
            return text

        if self._model is None or self._tokenizer is None:
            self.load_model()

        if self._generation_lock.locked():
            self._last_cleanup_failed = True
            return text

        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        system_prompt = self._config.get_system_prompt(output_language)
        spoken = _openers_said(text, self._config, output_language)
        # Disable reasoning in the template, including Qwen3.5 which does not
        # support the older /no_think soft switch.
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        max_tokens = _token_limit(text, self._config.max_tokens)
        sampler = make_sampler(temp=self._config.temperature)
        deadline = time.monotonic() + LOCAL_LLM_TIMEOUT_SECONDS

        result_box: list[str] = []
        error_box: list[BaseException] = []

        def _run_generate() -> None:
            try:
                result = ""
                for part in stream_generate(
                    self._model,
                    self._tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                ):
                    if time.monotonic() > deadline:
                        return  # The raw text is already out. Free the model for the next clip.
                    result += part.text
                if part.finish_reason == "length":
                    raise RuntimeError(f"model was cut off at {max_tokens} tokens")
                result_box.append(result)
            except BaseException as e:
                error_box.append(e)
            finally:
                self._generation_lock.release()

        if not self._generation_lock.acquire(blocking=False):
            logger.warning("Local LLM cleanup already in progress, returning raw text")
            self._last_cleanup_failed = True
            return text

        thread = threading.Thread(target=_run_generate, daemon=True)
        try:
            thread.start()
        except BaseException:
            self._generation_lock.release()
            raise
        thread.join(timeout=LOCAL_LLM_TIMEOUT_SECONDS)

        if error_box:
            logger.error("Local cleanup failed (%s), keeping original words", type(error_box[0]).__name__)
            self._last_cleanup_failed = True
            return text

        if not result_box:
            logger.warning(
                "Local LLM timed out after %ds, returning raw text", LOCAL_LLM_TIMEOUT_SECONDS
            )
            self._last_cleanup_failed = True
            return text

        result = result_box[0]
        self._last_cleanup_failed = False
        return _postprocess(result.strip(), spoken)


def _complete_reply(result: dict) -> str:
    """Return the server's text, or raise if it stopped partway through."""
    choice = result["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("reply was cut off at the token limit")
    return choice["message"]["content"].strip()


class APITextCleaner:
    """Cleans up transcription text via an OpenAI-compatible API server."""

    def __init__(self, config: "LLMConfig") -> None:
        self._config = config
        self._last_cleanup_failed = False

    def load_model(self) -> None:
        """No model to load — verify server is reachable."""
        if not is_local_url(self._config.api_url):
            logger.warning("Text cleanup needs a server on this Mac")
            return
        url = self._config.api_url.replace("/chat/completions", "").rstrip("/")
        try:
            req = urllib.request.Request(f"{url}/models", method="GET")
            with api_urlopen(req, timeout=3):
                pass
            print(f"   API: {self._config.api_url} ✓")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            logger.info("API server not reachable at %s: %s", url, e)
            print(f"   API: {self._config.api_url} (will retry on first use)")
        except Exception as e:
            logger.warning("API server check failed at %s: %s", url, e)
            print(f"   API: {self._config.api_url} (error: {e})")

    def cleanup(self, text: str, output_language: str | None = None) -> str:
        if not self._config.enabled:
            return text

        if not allows_cleanup(self._config.api_url, self._config.api_model):
            logger.warning("Skipping cleanup. Choose a local server and model.")
            self._last_cleanup_failed = True
            return text

        system_prompt = self._config.get_system_prompt(output_language)
        spoken = _openers_said(text, self._config, output_language)

        payload = json.dumps(
            {
                "model": self._config.api_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
                "max_tokens": _token_limit(text, self._config.max_tokens),
                "temperature": self._config.temperature,
            }
        ).encode()

        req = urllib.request.Request(
            self._config.api_url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )

        try:
            with api_urlopen(req, timeout=API_TIMEOUT_SECONDS) as resp:
                result = json.loads(resp.read())
            return _postprocess(_complete_reply(result), spoken)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            logger.warning("API %s: %s, retrying...", type(e).__name__, e)
            import time

            time.sleep(0.5)
            try:
                with api_urlopen(req, timeout=API_TIMEOUT_SECONDS) as resp:
                    result = json.loads(resp.read())
                return _postprocess(_complete_reply(result), spoken)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e2:
                logger.error("API retry failed: %s, returning raw text", e2)
                self._last_cleanup_failed = True
                return text
            except (ValueError, KeyError, IndexError) as e2:
                logger.error("API returned unexpected response on retry: %s", e2)
                self._last_cleanup_failed = True
                return text
        except (ValueError, KeyError, IndexError) as e:
            logger.error("API returned unexpected response: %s — check server config", e)
            self._last_cleanup_failed = True
            return text
        except Exception as e:
            logger.error("API cleanup failed (%s), keeping original words", type(e).__name__)
            self._last_cleanup_failed = True
            return text


# ── Smart skip heuristic ──────────────────────────────────────────

_FILLER_STARTS = (
    "um ",
    "uh ",
    "er ",
    "ah ",
    "like ",
    "you know",
    "basically ",
    "i mean ",
    "so ",
    "well ",
)


def _looks_clean(text: str) -> bool:
    """Check if a short transcription is clean enough to skip LLM cleanup.

    Only triggers for short utterances (<=8 words) that already have
    proper capitalization and punctuation. Longer text always goes
    through the LLM because compound sentences need punctuation fixes.
    """
    words = text.split()
    if not words or len(words) > 8:
        return False

    first_char = text[0]
    if not (first_char.isupper() or first_char.isdigit() or first_char in '"('):
        return False

    lower = text.lower()
    for filler in _FILLER_STARTS:
        if lower.startswith(filler):
            return False

    # 4+ words need ending punctuation to look "clean"
    if len(words) >= 4 and text[-1] not in ".!?,;:":
        return False

    return True


# ── Did cleanup keep the words? ───────────────────────────────────

_FILLERS = set(" ".join(_FILLER_STARTS).split())
# Japanese, Chinese, Korean, Thai, Lao, Burmese and Khmer are compared letter by letter.
_LETTER = "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af"
_WORDS = re.compile(rf"[{_LETTER}]|[^\W_{_LETTER}]+")


def _keeps_the_words(spoken: str, cleaned: str) -> bool:
    """False if the model answered, obeyed, refused or translated the text instead of tidying it.

    In testing, ordinary edits changed up to 40% of the words (mostly spoken numbers becoming
    digits) and replaced text changed at least 43%.
    """
    if re.search("[?？]", spoken) and not re.search("[?？]", cleaned):
        return False  # An answer can reuse most words of the question.
    original, edited = (
        [w for w in _WORDS.findall(re.sub("['’]", "", text.lower())) if w not in _FILLERS]
        for text in (spoken, cleaned)
    )
    # An otherwise exact prefix is a truncated dictation even when the
    # missing ending fits the allowance for spelling and number changes.
    if 0 < len(edited) < len(original) and original[:len(edited)] == edited:
        return False
    before, after = Counter(original), Counter(edited)
    allowed = max(2, 0.4 * before.total())
    return (before - after).total() <= allowed and (after - before).total() <= allowed


# ── Pipeline ─────────────────────────────────────────────────────

SMART_ROUTING_THRESHOLD = 15  # words — short messages use fast local model


DEDUP_WINDOW_SECONDS = 15.0


def resolve_speech_config(config: "WhisperConfig") -> "WhisperConfig":
    """Use the same fallback for setup, diagnostics and dictation."""
    from dataclasses import replace
    from dictate.config import PARAKEET_V3_MODEL, WHISPER_MODEL, STTEngine

    if config.engine == STTEngine.ANE and not ANETranscriber.is_available():
        return replace(config, engine=STTEngine.PARAKEET, model=PARAKEET_V3_MODEL)
    if config.engine == STTEngine.QWEN3_ASR and not Qwen3ASRTranscriber.is_available():
        return replace(config, engine=STTEngine.WHISPER, model=WHISPER_MODEL)
    return config


class TranscriptionPipeline:
    def __init__(
        self,
        whisper_config: "WhisperConfig",
        llm_config: "LLMConfig",
    ) -> None:
        from dictate.config import LLMBackend, STTEngine

        speech = resolve_speech_config(whisper_config)
        if speech.engine != whisper_config.engine:
            logger.warning("%s unavailable, using %s", whisper_config.engine.value, speech.engine.value)
        whisper_config = speech
        self._whisper: WhisperTranscriber | ParakeetTranscriber | ANETranscriber | Qwen3ASRTranscriber
        if whisper_config.engine == STTEngine.QWEN3_ASR:
            self._whisper = Qwen3ASRTranscriber(whisper_config)
        elif whisper_config.engine == STTEngine.ANE:
            self._whisper = ANETranscriber(whisper_config)
        elif whisper_config.engine == STTEngine.PARAKEET:
            self._whisper = ParakeetTranscriber(whisper_config)
        else:
            self._whisper = WhisperTranscriber(whisper_config)
        if llm_config.backend == LLMBackend.API:
            self._cleaner: TextCleaner | APITextCleaner = APITextCleaner(llm_config)
        else:
            self._cleaner = TextCleaner(llm_config)
        self._fast_cleaner: TextCleaner | None = self._create_fast_cleaner(llm_config)
        self._llm_config = llm_config
        self._sample_rate = 16_000
        self._last_output: str = ""
        self._last_output_time: float = 0.0
        self.last_cleanup_failed: bool = False
        self.cleanup_available: bool = True

    @staticmethod
    def _create_fast_cleaner(llm_config: "LLMConfig") -> "TextCleaner | None":
        """Create a fast local cleaner for smart routing (API mode only)."""
        from dictate.config import LLMBackend, LLMConfig, LLMModel, is_model_cached

        if (not llm_config.enabled or llm_config.writing_style == "raw"
                or llm_config.backend != LLMBackend.API
                or not allows_cleanup(llm_config.api_url, llm_config.api_model)):
            return None

        # Pick the fastest cached local model (prefer instruction models over reasoning)
        for model in [
            LLMModel.QWEN25_1_5B,
            LLMModel.QWEN35_2B,
            LLMModel.QWEN35_4B,
            LLMModel.QWEN3_0_6B,
            LLMModel.QWEN3_1_7B,
        ]:
            if is_model_cached(model.hf_repo):
                fast_config = LLMConfig(
                    enabled=llm_config.enabled,
                    model_choice=model,
                    max_tokens=llm_config.max_tokens,
                    temperature=llm_config.temperature,
                    output_language=llm_config.output_language,
                    writing_style=llm_config.writing_style,
                    dictionary=llm_config.dictionary,
                )
                logger.info("Smart routing: %s for short, API for long", model.value)
                return TextCleaner(fast_config)

        return None

    def set_sample_rate(self, sample_rate: int) -> None:
        self._sample_rate = sample_rate

    def _is_duplicate(self, text: str) -> bool:
        """Check if text matches the last output within the dedup window."""
        import time as _time

        now = _time.time()
        if (
            self._last_output
            and (now - self._last_output_time) < DEDUP_WINDOW_SECONDS
            and text.lower().strip() == self._last_output.lower().strip()
        ):
            logger.info("Skipped duplicate output (%.1fs ago)", now - self._last_output_time)
            return True
        self._last_output = text
        self._last_output_time = now
        return False

    def preload_models(self, on_progress=None) -> None:
        """Preload all models with detailed progress reporting.

        Raises if the speech model fails. Without a cleanup model, dictation still
        works, so that failure only clears ``cleanup_available``.
        """
        from dictate.config import is_model_cached
        from dictate.model_download import download_model

        # ANE uses its own model management (CoreML via Swift binary)
        is_ane = isinstance(self._whisper, ANETranscriber)
        engine_name = (
            "ANE" if is_ane
            else "Whisper" if isinstance(self._whisper, WhisperTranscriber)
            else "Qwen3-ASR" if isinstance(self._whisper, Qwen3ASRTranscriber)
            else "Parakeet"
        )

        if not is_ane:
            # Download STT model if needed with progress
            whisper_cached = is_model_cached(self._whisper._config.model)
            if not whisper_cached:
                if on_progress:
                    on_progress("Downloading speech model, one time only...")

                def whisper_progress(percent: float) -> None:
                    if on_progress:
                        on_progress(f"Downloading speech model, one time only ({int(percent)}%)...")

                try:
                    download_model(self._whisper._config.model, progress_callback=whisper_progress)
                except Exception:
                    logger.exception("Failed to download STT model")
                    raise

        if on_progress:
            label = "Getting speech ready, slower the first time..." if is_ane else f"Loading {engine_name}..."
            on_progress(label)
        self._whisper.load_model()

        if not self._llm_config.enabled or self._llm_config.writing_style == "raw":
            return

        try:
            self._preload_cleanup(on_progress)
        except Exception:
            logger.exception("Cleanup model failed to load, dictation will be typed as spoken")
            self.cleanup_available = False

    def warm_up(self) -> None:
        """Prime the loaded local models without recording or emitting a dictation."""
        if isinstance(self._whisper, (ANETranscriber, ParakeetTranscriber)):
            import numpy as np

            try:
                self._whisper.transcribe(np.zeros(self._sample_rate, dtype=np.int16), self._sample_rate)
            except Exception:
                logger.debug("Speech warmup skipped", exc_info=True)
        if (self.cleanup_available and self._llm_config.enabled
                and self._llm_config.writing_style != "raw" and isinstance(self._cleaner, TextCleaner)):
            try:
                self._cleaner.cleanup("Ready.")
            except Exception:
                logger.debug("Cleanup warmup skipped", exc_info=True)

    def _preload_cleanup(self, on_progress=None) -> None:
        from dictate.config import get_model_size_str, is_model_cached
        from dictate.model_download import download_model

        # Load fast cleaner if configured
        if self._fast_cleaner:
            if on_progress:
                on_progress("Loading fast local model...")
            try:
                self._fast_cleaner.load_model()
            except Exception:
                logger.exception("Fast local model failed to load, sending short clips to the API too")
                self._fast_cleaner = None

        # Get LLM model info
        llm_model = getattr(self._cleaner, "_config", None)
        llm_repo = llm_model.model if llm_model else ""

        # Download LLM if needed with progress
        if llm_repo and not isinstance(self._cleaner, APITextCleaner):
            llm_cached = is_model_cached(llm_repo)
            if not llm_cached:
                size = get_model_size_str(llm_repo)
                if on_progress:
                    on_progress(f"Downloading text cleanup, one time only ({size})...")

                def llm_progress(percent: float) -> None:
                    if on_progress:
                        on_progress(f"Downloading text cleanup, one time only ({int(percent)}% of {size})...")

                try:
                    download_model(llm_repo, progress_callback=llm_progress)
                except Exception:
                    logger.exception("Failed to download LLM model")
                    raise

        # Load the main cleaner
        if isinstance(self._cleaner, APITextCleaner):
            if on_progress:
                on_progress("Connecting to API server...")
        else:
            if on_progress:
                on_progress("Getting text cleanup ready...")
        self._cleaner.load_model()

    def _pick_cleaner(self, word_count: int) -> "TextCleaner | APITextCleaner":
        """Route short messages to the fast local model, long ones to API."""
        if self._fast_cleaner and word_count <= SMART_ROUTING_THRESHOLD:
            # The menu updates the main config in place. Keep the cached model
            # but use the current preferences for each short dictation.
            local = self._fast_cleaner._config
            local.enabled = self._llm_config.enabled
            local.output_language = self._llm_config.output_language
            local.writing_style = self._llm_config.writing_style
            local.dictionary = self._llm_config.dictionary
            return self._fast_cleaner
        return self._cleaner

    def process(
        self,
        audio: "NDArray[np.int16]",
        input_language: str | None = None,
        output_language: str | None = None,
    ) -> str | None:
        import time

        self.last_cleanup_failed = False
        duration_s = len(audio) / self._sample_rate
        logger.info("Processing %.1fs of audio...", duration_s)

        t0 = time.time()
        raw_text = self._whisper.transcribe(
            audio, self._sample_rate, language=input_language
        ).strip()
        t1 = time.time()

        if not raw_text:
            logger.info("No speech detected")
            return None

        word_count = len(raw_text.split())
        logger.info("Transcribed in %.1fs (%d words)", t1 - t0, word_count)

        # Smart skip: if LLM is enabled but text already looks clean,
        # skip the expensive LLM round-trip. Translation mode always
        # runs through LLM since it needs to translate.
        needs_translation = output_language is not None or (
            self._llm_config.output_language is not None
        )
        if (
            self._llm_config.enabled
            and not needs_translation
            and self._llm_config.writing_style == "clean"
            and _looks_clean(raw_text)
        ):
            logger.info("Skipped LLM (clean transcription, %d words)", word_count)
            if self._is_duplicate(raw_text):
                return None
            return raw_text

        if self._llm_config.enabled and self._llm_config.writing_style == "raw":
            logger.info("Skipped LLM (raw writing style)")
            if self._is_duplicate(raw_text):
                return None
            return raw_text

        if self._llm_config.enabled and not self.cleanup_available:
            logger.info("Skipped LLM (model unavailable)")
            self.last_cleanup_failed = True
            if self._is_duplicate(raw_text):
                return None
            return raw_text

        cleaner = self._pick_cleaner(word_count)
        route = "API" if isinstance(cleaner, APITextCleaner) else "local"

        t2 = time.time()
        try:
            cleaned_text = cleaner.cleanup(raw_text, output_language=output_language).strip()
        except Exception as exc:
            logger.error("Cleanup failed (%s), keeping original words", type(exc).__name__)
            cleaner._last_cleanup_failed = True
            cleaned_text = raw_text
        t3 = time.time()

        if (
            cleaned_text
            and self._llm_config.writing_style == "clean"
            and not needs_translation
            and not _keeps_the_words(raw_text, cleaned_text)
        ):
            logger.warning("Cleanup replaced the words, using raw transcription")
            cleaner._last_cleanup_failed = True
            cleaned_text = raw_text

        # Surface cleanup failures to UI
        failed = getattr(cleaner, "_last_cleanup_failed", False)
        if failed:
            cleaner._last_cleanup_failed = False
        self.last_cleanup_failed = failed

        if not cleaned_text:
            self.last_cleanup_failed = True
            logger.info("Cleanup returned empty, using raw transcription")
            cleaned_text = raw_text

        if cleaned_text != raw_text:
            logger.info(
                "Cleaned via %s in %.0fms (%d words)",
                route,
                (t3 - t2) * 1000,
                len(cleaned_text.split()),
            )
        else:
            logger.info("No changes needed via %s (%.0fms)", route, (t3 - t2) * 1000)

        if self._is_duplicate(cleaned_text):
            return None

        return cleaned_text
