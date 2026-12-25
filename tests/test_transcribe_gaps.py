"""Tests targeting uncovered paths in transcribe.py — dedup edge cases,
download progress callbacks, duplicate detection, and LLM output postprocessing."""

from unittest.mock import MagicMock, patch

import pytest


class TestDedupTranscription:
    """_dedup_transcription — word-level deduplication edge cases."""

    def test_case_insensitive_dedup(self):
        """Dedup is case-insensitive, preserves original case."""
        from dictate.transcribe import _dedup_transcription
        text = "Hello World hello world"
        result = _dedup_transcription(text)
        assert result == "Hello World"


class TestPipelineLoadModels:
    """TranscriptionPipeline.load_models — download and progress paths."""

    def _make_pipeline(self, whisper_model="mlx-community/whisper-small",
                       llm_model=None, has_fast_cleaner=False):
        from dictate.transcribe import TranscriptionPipeline

        mock_whisper = MagicMock()
        mock_whisper._config = MagicMock()
        mock_whisper._config.model = whisper_model

        mock_cleaner = MagicMock()
        if llm_model:
            mock_cleaner._config = MagicMock()
            mock_cleaner._config.model = llm_model
        else:
            mock_cleaner._config = None

        pipeline = TranscriptionPipeline.__new__(TranscriptionPipeline)
        from dictate.config import LLMConfig
        pipeline._llm_config = LLMConfig()
        pipeline._whisper = mock_whisper
        pipeline._cleaner = mock_cleaner
        pipeline._fast_cleaner = MagicMock() if has_fast_cleaner else None
        pipeline._is_loaded = False
        pipeline._loading = False
        return pipeline

    def test_whisper_cached_loads_directly(self):
        """When Whisper cached, loads without downloading."""
        pipeline = self._make_pipeline()
        progress = []

        with patch("dictate.config.is_model_cached", return_value=True):
            pipeline.preload_models(on_progress=lambda m: progress.append(m))

        pipeline._whisper.load_model.assert_called_once()
        assert any("Loading" in p for p in progress)

    def test_whisper_download_with_progress(self):
        """Downloads Whisper with progress callbacks."""
        pipeline = self._make_pipeline()
        progress = []

        def mock_download(model, progress_callback=None):
            if progress_callback:
                progress_callback(50.0)

        with patch("dictate.config.is_model_cached", return_value=False):
            with patch("dictate.model_download.download_model", side_effect=mock_download):
                pipeline.preload_models(on_progress=lambda m: progress.append(m))

        assert any("Downloading" in p for p in progress)
        assert any("50%" in p for p in progress)

    def test_whisper_download_failure_raises(self):
        """RuntimeError when Whisper download fails."""
        pipeline = self._make_pipeline()

        with patch("dictate.config.is_model_cached", return_value=False):
            with patch("dictate.model_download.download_model", side_effect=RuntimeError("fail")):
                with pytest.raises(RuntimeError):
                    pipeline.preload_models()

    def test_fast_cleaner_loaded(self):
        """Fast cleaner model loaded when configured."""
        pipeline = self._make_pipeline(has_fast_cleaner=True)
        progress = []

        with patch("dictate.config.is_model_cached", return_value=True):
            pipeline.preload_models(on_progress=lambda m: progress.append(m))

        pipeline._fast_cleaner.load_model.assert_called_once()
        assert any("fast local" in p for p in progress)

    def test_llm_download_with_progress(self):
        """Downloads LLM model when not cached."""
        pipeline = self._make_pipeline(llm_model="mlx-community/some-llm")
        progress = []

        def mock_download(model, progress_callback=None):
            if progress_callback:
                progress_callback(75.0)

        call_count = [0]
        def mock_is_cached(model):
            call_count[0] += 1
            return call_count[0] == 1  # First call (Whisper) = True, second (LLM) = False

        with patch("dictate.config.is_model_cached", side_effect=mock_is_cached):
            with patch("dictate.model_download.download_model", side_effect=mock_download):
                pipeline.preload_models(on_progress=lambda m: progress.append(m))

        assert any("Downloading LLM" in p for p in progress)

    def test_llm_download_failure_keeps_speech_recognition(self):
        """Dictation still works when only the LLM download fails."""
        pipeline = self._make_pipeline(llm_model="mlx-community/some-llm")

        call_count = [0]
        def mock_is_cached(model):
            call_count[0] += 1
            return call_count[0] == 1  # Whisper cached, LLM not

        with patch("dictate.config.is_model_cached", side_effect=mock_is_cached):
            with patch("dictate.model_download.download_model", side_effect=RuntimeError("LLM fail")):
                pipeline.preload_models()

        pipeline._whisper.load_model.assert_called_once()
        assert pipeline.cleanup_available is False


class TestTempWavContext:
    """_temp_wav_context — temp file creation and cleanup."""

    def test_disk_full_raises_runtime_error(self):
        """OSError during write raises RuntimeError."""
        from dictate.transcribe import _temp_wav_context
        import numpy as np

        audio = np.zeros(1600, dtype=np.int16)
        with patch("dictate.transcribe.wav_write", side_effect=OSError("No space")):
            with pytest.raises(RuntimeError, match="disk full"):
                with _temp_wav_context(audio, 16000) as path:
                    pass


class TestParakeetTranscriber:
    """ParakeetTranscriber edge cases."""

    def test_load_model_already_loaded_noop(self):
        """load_model is a no-op when model already loaded."""
        from dictate.transcribe import ParakeetTranscriber

        t = ParakeetTranscriber.__new__(ParakeetTranscriber)
        t._model = MagicMock()
        t._config = MagicMock()

        # Should return immediately without importing anything
        t.load_model()
