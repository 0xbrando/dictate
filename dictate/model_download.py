"""Model download utilities with progress tracking for HuggingFace models."""

from __future__ import annotations

import logging
import os
import threading
from typing import Callable

from huggingface_hub import snapshot_download
from huggingface_hub.utils import disable_progress_bars

logger = logging.getLogger(__name__)

# Model size approximations (in GB) for known models
MODEL_SIZES: dict[str, float] = {
    # Whisper models
    "mlx-community/whisper-large-v3-turbo": 1.5,
    # LLM models — instruction models (preferred for text cleanup)
    "mlx-community/Qwen2.5-1.5B-Instruct-4bit": 0.95,
    "mlx-community/Qwen2.5-3B-Instruct-4bit": 1.8,
    "mlx-community/Qwen3.5-2B-4bit": 1.75,
    "mlx-community/Qwen3.5-4B-MLX-4bit": 3.1,
    # LLM models — reasoning models (Qwen3, have <think> overhead)
    "mlx-community/Qwen3-0.6B-4bit": 0.34,
    "mlx-community/Qwen3-1.7B-4bit": 1.1,
    # Parakeet models
    "mlx-community/parakeet-tdt-0.6b-v3": 0.5,
    # Qwen3-ASR STT
    "mlx-community/Qwen3-ASR-0.6B-8bit": 1.0,
}

# Lock to prevent concurrent downloads of the same model
_download_locks: dict[str, threading.Lock] = {}
_locks_mutex = threading.Lock()


def get_model_size(hf_repo: str) -> str:
    """Return approximate size string for known models.
    
    Args:
        hf_repo: HuggingFace repository name (e.g., 'mlx-community/Qwen2.5-3B-Instruct-4bit')
        
    Returns:
        Size string like '1.8GB' or 'Unknown'
    """
    size_gb = MODEL_SIZES.get(hf_repo)
    if size_gb is None:
        return "Unknown"
    return f"{size_gb:.1f}GB"


def get_model_size_gb(hf_repo: str) -> float | None:
    """Return approximate size in GB for known models.
    
    Args:
        hf_repo: HuggingFace repository name
        
    Returns:
        Size in GB or None if unknown
    """
    return MODEL_SIZES.get(hf_repo)


class ProgressTracker:
    """Custom progress tracker for HuggingFace downloads."""
    
    def __init__(self, callback: Callable[[float], None] | None = None) -> None:
        self.callback = callback
        self._last_reported_percent = -1.0
        
    def report_completion(self) -> None:
        """Report 100% completion."""
        if self.callback and self._last_reported_percent < 100.0:
            self.callback(100.0)
            self._last_reported_percent = 100.0


def download_model(
    hf_repo: str, 
    progress_callback: Callable[[float], None] | None = None,
    cache_dir: str | None = None,
) -> None:
    """Download a model from HuggingFace with progress tracking.
    
    This function downloads all files for a given model repository using
    snapshot_download with a custom progress tracker.
    
    Args:
        hf_repo: HuggingFace repository name (e.g., 'mlx-community/Qwen2.5-3B-Instruct-4bit')
        progress_callback: Optional callback function called with progress percentage (0-100)
        cache_dir: Optional cache directory (defaults to HuggingFace default)
        
    Raises:
        Exception: If download fails
    """
    # Get or create a lock for this model to prevent concurrent downloads
    with _locks_mutex:
        if hf_repo not in _download_locks:
            _download_locks[hf_repo] = threading.Lock()
        model_lock = _download_locks[hf_repo]
    
    # Use a single with statement for proper lock management
    # This avoids potential deadlock from multiple acquire/release cycles
    with model_lock:
        # Check if already cached (another thread may have downloaded it)
        from dictate.config import is_model_cached
        if is_model_cached(hf_repo):
            logger.info("Model %s is already cached", hf_repo)
            if progress_callback:
                progress_callback(100.0)
            return
        
        logger.info("Starting download for %s", hf_repo)
        
        # Create progress tracker
        tracker = ProgressTracker(progress_callback)
        
        # Disable default HF progress bars
        disable_progress_bars()
        
        # Download with progress tracking via a custom wrapper
        # Since snapshot_download doesn't have a direct byte callback,
        # we'll use the tqdm_class approach
        from tqdm.auto import tqdm

        class ProgressTqdm(tqdm):
            """Keep tqdm's full protocol, including HF/Xet total/n/refresh."""

            def __init__(inner_self, *args, **kwargs):
                kwargs["disable"] = True
                inner_self.counts_bytes = kwargs.get("unit") == "B"  # another bar counts files
                super().__init__(*args, **kwargs)

            def update(inner_self, n: int = 1):
                inner_self.n += n
                # The total grows as files start. Small settings files finish first, which would read as 99%.
                if progress_callback and inner_self.counts_bytes and (inner_self.total or 0) > 100_000_000:
                    # Closing one file is not completion of the whole model.
                    percent = min(99.0, 100.0 * inner_self.n / inner_self.total)
                    if percent > tracker._last_reported_percent:
                        tracker._last_reported_percent = percent
                        progress_callback(percent)

        try:
            # Use HF token from env if available (for gated/private models)
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            snapshot_download(
                repo_id=hf_repo,
                cache_dir=cache_dir,
                tqdm_class=ProgressTqdm,
                token=token,
            )
            tracker.report_completion()
            logger.info("Download completed for %s", hf_repo)
        except Exception as e:
            logger.exception("Download failed for %s", hf_repo)
            raise


def is_download_in_progress(hf_repo: str) -> bool:
    """Check if a download is currently in progress for the given model.
    
    Args:
        hf_repo: HuggingFace repository name
        
    Returns:
        True if download is in progress, False otherwise
    """
    with _locks_mutex:
        lock = _download_locks.get(hf_repo)
        if lock is None:
            return False
        # Try to acquire the lock without blocking
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
            return False  # Lock was free, no download in progress
        return True  # Lock is held, download in progress
