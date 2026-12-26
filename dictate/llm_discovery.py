"""LLM endpoint discovery for local models."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from dictate.api_http import api_urlopen

logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "localhost:11434"
API_TIMEOUT_SECONDS = 5


@dataclass
class DiscoveredModel:
    """Result of LLM endpoint discovery."""

    name: str
    endpoint: str
    is_available: bool


def _normalize_endpoint(endpoint: str) -> str:
    """Normalize endpoint to host:port format."""
    endpoint = endpoint.strip()
    # Remove protocol prefix if present
    if endpoint.startswith("http://"):
        endpoint = endpoint[7:]
    elif endpoint.startswith("https://"):
        endpoint = endpoint[8:]
    # Remove trailing slash and path
    endpoint = endpoint.split("/")[0]
    return endpoint


def _endpoint_url(endpoint: str, path: str) -> str:
    """Build URL with http for localhost, https for remote."""
    host = endpoint.split(":")[0]
    scheme = "http" if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") else "https"
    return f"{scheme}://{endpoint}{path}"


def _try_openai_models(endpoint: str) -> DiscoveredModel | None:
    """Try to get model info from OpenAI-compatible /v1/models endpoint."""
    try:
        url = _endpoint_url(endpoint, "/v1/models")
        req = urllib.request.Request(url, method="GET")
        with api_urlopen(req, timeout=API_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read())

        # Extract model name from response
        if isinstance(data, dict) and "data" in data:
            models = data["data"]
            if models and len(models) > 0:
                # Get first model's id
                model_name = models[0].get("id", "")
                if model_name:
                    return DiscoveredModel(
                        name=model_name,
                        endpoint=endpoint,
                        is_available=True,
                    )
        elif isinstance(data, list) and len(data) > 0:
            # Some servers return a plain list
            model_name = data[0].get("id", "")
            if model_name:
                return DiscoveredModel(
                    name=model_name,
                    endpoint=endpoint,
                    is_available=True,
                )
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        logger.debug("OpenAI endpoint not reachable at %s", endpoint)
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.warning("Unexpected response from OpenAI endpoint %s: %s", endpoint, e)
    except Exception as e:
        logger.debug("OpenAI discovery failed at %s: %s", endpoint, e)
    return None


def _can_clean_text(model: dict[str, Any]) -> bool:
    """Skip embedding models, and cloud models that would send dictation off this Mac."""
    if "completion" not in model.get("capabilities", ["completion"]):
        return False
    is_cloud = (model.get("remote_host") or model.get("remote_model")
                or model["name"].removesuffix(":latest").endswith("cloud"))
    return not is_cloud or os.environ.get("DICTATE_ALLOW_REMOTE_API") == "1"


def _try_ollama_tags(endpoint: str) -> DiscoveredModel | None:
    """Pick a model from Ollama's /api/tags list. None means this isn't Ollama, or it has no models."""
    try:
        url = _endpoint_url(endpoint, "/api/tags")
        req = urllib.request.Request(url, method="GET")
        with api_urlopen(req, timeout=API_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read())

        # Ollama returns { "models": [ { "name": "...", ... }, ... ] }
        if isinstance(data, dict) and "models" in data:
            models = [m for m in data["models"] if m.get("name")]
            if models:
                # Thinking can use up the reply limit, so those models come last.
                usable = sorted(filter(_can_clean_text, models),
                                key=lambda m: "thinking" in m.get("capabilities", []))
                return DiscoveredModel(
                    name=usable[0]["name"] if usable else "",
                    endpoint=endpoint,
                    is_available=bool(usable),
                )
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        logger.debug("Ollama endpoint not reachable at %s", endpoint)
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.warning("Unexpected response from Ollama endpoint %s: %s", endpoint, e)
    except Exception as e:
        logger.debug("Ollama discovery failed at %s: %s", endpoint, e)
    return None


def discover_llm(endpoint: str | None = None) -> DiscoveredModel:
    """Discover what LLM is running at the given endpoint.

    Tries Ollama /api/tags first, because its /v1/models doesn't say which
    models can chat or run in the cloud. Then OpenAI-compatible /v1/models.

    Args:
        endpoint: The endpoint to check (host:port). Defaults to localhost:11434.

    Returns:
        DiscoveredModel with name and availability status.
    """
    if endpoint is None:
        endpoint = DEFAULT_ENDPOINT

    endpoint = _normalize_endpoint(endpoint)

    result = _try_ollama_tags(endpoint)
    if result:
        logger.info("Discovered Ollama model: %s", result.name or "none that can be used")
        return result

    # LM Studio, vLLM, etc.
    result = _try_openai_models(endpoint)
    if result:
        logger.info("Discovered OpenAI-compatible model: %s", result.name)
        return result

    # Nothing found
    logger.debug("No LLM found at %s", endpoint)
    return DiscoveredModel(
        name="",
        endpoint=endpoint,
        is_available=False,
    )


def _clean_model_name(raw: str) -> str:
    """Shorten a raw model ID to a clean display name.

    "qwen3-coder-next:latest" -> "Qwen3 Coder Next"
    "mlx-community/Qwen2.5-7B-Instruct-4bit" -> "Qwen2.5 7B Instruct"
    """
    name = raw.split("/")[-1]          # strip org prefix
    name = name.split(":")[0]          # strip :latest / :30b tags
    # Remove common suffixes that add noise
    for suffix in ("-4bit", "-8bit", "-mxfp4", "-MLX", "-GGUF", "-Instruct"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    # Dashes/underscores to spaces, title case
    name = name.replace("-", " ").replace("_", " ")
    return name.strip()
