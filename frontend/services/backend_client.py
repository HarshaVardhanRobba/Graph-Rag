
import os

import httpx


API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://localhost:8000",
)


def get_backend_health():
    """Check whether the FastAPI backend is responding."""

    try:
        response = httpx.get(
            f"{API_BASE_URL}/health",
            timeout=5.0,
        )

        response.raise_for_status()

        return response.json(), None

    except httpx.HTTPError as exc:
        return None, str(exc)
