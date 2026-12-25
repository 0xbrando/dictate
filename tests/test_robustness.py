"""Tests for thread-safety and robustness improvements."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ── Audio finalize_chunk lock tests ─────────────────────────────


class TestFinalizeChunkThreadSafety:
    """Verify _finalize_chunk uses the lock for chunk snapshot."""

    def test_finalize_chunk_clears_under_lock(self):
        """After finalize, current_chunk should be empty."""
        from dictate.audio import AudioCapture

        chunks_received = []

        def on_chunk(audio):
            chunks_received.append(audio)

        capture = AudioCapture(
            audio_config=MagicMock(sample_rate=16000, channels=1, block_ms=30, block_size=480),
            vad_config=MagicMock(pre_roll_s=0.25, silence_timeout_s=2.0),
            on_chunk_ready=on_chunk,
        )

        # Simulate accumulated audio
        capture._vad.current_chunk = [
            np.random.randn(480).astype(np.float32) for _ in range(10)
        ]

        capture._finalize_chunk(force=True)

        assert len(capture._vad.current_chunk) == 0
        assert len(chunks_received) == 1

    def test_finalize_chunk_skips_empty(self):
        """Finalize with no chunks should be a no-op."""
        from dictate.audio import AudioCapture

        chunks_received = []

        capture = AudioCapture(
            audio_config=MagicMock(sample_rate=16000, channels=1, block_ms=30, block_size=480),
            vad_config=MagicMock(pre_roll_s=0.25, silence_timeout_s=2.0),
            on_chunk_ready=lambda a: chunks_received.append(a),
        )

        capture._finalize_chunk(force=True)
        assert len(chunks_received) == 0

    def test_finalize_chunk_skips_short_when_not_forced(self):
        """Short chunks should be skipped unless force=True."""
        from dictate.audio import AudioCapture, MIN_CHUNK_DURATION_SECONDS

        chunks_received = []

        capture = AudioCapture(
            audio_config=MagicMock(sample_rate=16000, channels=1, block_ms=30, block_size=480),
            vad_config=MagicMock(pre_roll_s=0.25, silence_timeout_s=2.0),
            on_chunk_ready=lambda a: chunks_received.append(a),
        )

        # Very short chunk (< MIN_CHUNK_DURATION_SECONDS)
        short_samples = int(16000 * MIN_CHUNK_DURATION_SECONDS * 0.5)
        capture._vad.current_chunk = [np.zeros(short_samples, dtype=np.float32)]

        capture._finalize_chunk(force=False)
        assert len(chunks_received) == 0
        assert len(capture._vad.current_chunk) == 0  # Still cleared

    def test_finalize_chunk_delivers_short_when_forced(self):
        """Short chunks should be delivered when force=True."""
        from dictate.audio import AudioCapture, MIN_CHUNK_DURATION_SECONDS

        chunks_received = []

        capture = AudioCapture(
            audio_config=MagicMock(sample_rate=16000, channels=1, block_ms=30, block_size=480),
            vad_config=MagicMock(pre_roll_s=0.25, silence_timeout_s=2.0),
            on_chunk_ready=lambda a: chunks_received.append(a),
        )

        short_samples = int(16000 * MIN_CHUNK_DURATION_SECONDS * 0.5)
        capture._vad.current_chunk = [np.zeros(short_samples, dtype=np.float32)]

        capture._finalize_chunk(force=True)
        assert len(chunks_received) == 1


# ── Output error message tests ──────────────────────────────────


class TestOutputErrorMessages:
    """Verify user-facing error messages are actionable."""

    def test_clipboard_failure_error_message(self):
        """When clipboard and typing both fail, error should mention Accessibility."""
        from dictate.output import TyperOutput

        output = TyperOutput()

        with patch("dictate.output.pyperclip") as mock_clip:
            mock_clip.PyperclipException = type("PyperclipException", (Exception,), {})
            mock_clip.copy.side_effect = mock_clip.PyperclipException("no clipboard")

            output._controller = MagicMock()
            output._controller.type.side_effect = Exception("typing failed")

            with pytest.raises(RuntimeError, match="Accessibility"):
                output.output("test text")


# ── Whisper import error test ───────────────────────────────────


class TestWhisperImportError:
    """Verify helpful error when mlx_whisper is not installed."""

    def test_whisper_missing_raises_helpful_error(self):
        """Should raise ImportError with install instructions."""
        import sys
        from unittest.mock import patch

        whisper_config = MagicMock()
        whisper_config.model = "mlx-community/whisper-large-v3-turbo"
        whisper_config.language = None

        from dictate.transcribe import WhisperTranscriber

        transcriber = WhisperTranscriber(whisper_config)

        with patch.dict(sys.modules, {"mlx_whisper": None}):
            with pytest.raises(ImportError, match="mlx-whisper"):
                transcriber.load_model()
