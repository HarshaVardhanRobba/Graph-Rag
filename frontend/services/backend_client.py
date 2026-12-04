"""3B.1.1: thin HTTP helpers. The UI talks to the API only, never to a database."""

import os
from urllib.parse import quote

import httpx

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8002")
API_KEY = os.getenv("API_KEY") or None  # sent as X-API-Key when the API requires one

GET_TIMEOUT = 30.0
POST_TIMEOUT = 120.0  # /ask makes several model calls


def _headers() -> dict[str, str]:
    return {"X-API-Key": API_KEY} if API_KEY else {}


def _error(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except ValueError:
            detail = exc.response.text
        return f"{exc.response.status_code}: {detail}"
    return f"API unreachable ({type(exc).__name__})"


def api_get(path: str, params: dict | None = None) -> tuple[dict | None, str | None]:
    try:
        response = httpx.get(
            f"{API_BASE_URL}{path}", params=params, headers=_headers(), timeout=GET_TIMEOUT
        )
        response.raise_for_status()
        return response.json(), None
    except httpx.HTTPError as exc:
        return None, _error(exc)


def api_post(path: str, payload: dict) -> tuple[dict | None, str | None]:
    try:
        response = httpx.post(
            f"{API_BASE_URL}{path}", json=payload, headers=_headers(), timeout=POST_TIMEOUT
        )
        response.raise_for_status()
        return response.json(), None
    except httpx.HTTPError as exc:
        return None, _error(exc)


def path_part(value: str) -> str:
    """3B.4.3: names with '/' or '?' would break the URL path; encode everything."""
    return quote(value, safe="")


def get_backend_health() -> tuple[dict | None, str | None]:
    """Kept for compatibility. /health answers 503 with a body when a database is down."""
    try:
        response = httpx.get(f"{API_BASE_URL}/health", timeout=5.0)
        body = response.json()
        if response.status_code in (200, 503):
            return body, None if response.status_code == 200 else "a database check failed"
        response.raise_for_status()
        return body, None
    except (httpx.HTTPError, ValueError) as exc:
        return None, f"API unreachable ({type(exc).__name__})"
