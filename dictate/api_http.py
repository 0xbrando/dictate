"""Outbound text API boundary: loopback only, no proxies or redirects."""
from __future__ import annotations

import re
import urllib.error
import urllib.request
from urllib.parse import urlsplit


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.URLError("API redirects are disabled to protect transcript privacy")


def is_local_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        return (
            parsed.scheme in ("http", "https")
            and re.fullmatch(r"(localhost|127[.]0[.]0[.]1|\[::1\])(:[0-9]+)?", parsed.netloc.lower()) is not None
            and parsed.port != 0
        )
    except ValueError:
        return False


def local_endpoint(endpoint: str) -> str:
    """Return a local server origin or an empty string for blocked settings."""
    endpoint = endpoint.strip()
    if "://" not in endpoint:
        endpoint = "http://" + endpoint
    if not is_local_url(endpoint):
        return ""
    parsed = urlsplit(endpoint)
    return f"{parsed.scheme}://{parsed.netloc}"


def allows_cleanup(url: str, model: str) -> bool:
    # Ollama can route cloud-tagged models through a local server.
    return is_local_url(url) and "cloud" not in model.lower()


def api_urlopen(request: urllib.request.Request, timeout: float):
    if not is_local_url(request.full_url):
        raise urllib.error.URLError("Remote text API blocked. Use a server on this Mac.")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return opener.open(request, timeout=timeout)
