"""Client for the self-healing LLM gateway (OpenAI-compatible). Every chat call goes here.

The gateway picks the real model and provider; callers only name a request class:
    "fast"  short, cheap calls (router, graph plan, chitchat)
    "smart" the answer and its repair
    "bulk"  deferrable ingestion work (KG extraction), sent through /jobs

Every request carries Authorization (tenant "graph-rag"), X-Feature and a fresh
X-Request-Id. Interactive calls use POST /chat/completions; deferrable ones use
POST /jobs (Idempotency-Key required) and GET /jobs/{job_id}.

Embeddings do NOT go through the gateway: see backend/app/embeddings.py.
"""

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any, Protocol

import httpx

from backend.app.settings import Settings

logger = logging.getLogger(__name__)

RequestClass = str  # "fast" | "smart" | "bulk"


class ChatGateway(Protocol):
    """What the query pipeline and the judge need: GatewayClient.chat. Tests fake it."""

    def chat(
        self, feature: str, request_class: RequestClass, messages: list[dict], **params: Any
    ) -> dict: ...


TERMINAL_OK = "done"
TERMINAL_BAD = ("failed", "dead")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class GatewayError(Exception):
    """Any gateway failure. status_code is None when no HTTP response came back."""

    def __init__(self, message: str, status_code: int | None = None, body: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class GatewayUnavailable(GatewayError):
    """503 (every provider degraded), or the gateway could not be reached at all."""


class GatewayBadRequest(GatewayError):
    """400: the request itself is wrong (bad params, missing header, content filter)."""


class GatewayJobFailed(GatewayError):
    """A job ended as failed or dead. `job` is the gateway's job dict."""

    def __init__(self, message: str, job: dict) -> None:
        super().__init__(message, body=job)
        self.job = job


class GatewayTimeout(GatewayError):
    """wait_for_job gave up before the job finished."""


def _error_message(response: httpx.Response) -> str:
    try:
        error = response.json().get("error", {})
        return error.get("message") or response.text
    except ValueError:
        return response.text


def _raise_for_status(response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    message = f"gateway {response.status_code}: {_error_message(response)}"
    if response.status_code == 503:
        raise GatewayUnavailable(message, 503, response.text)
    if response.status_code == 400:
        raise GatewayBadRequest(message, 400, response.text)
    raise GatewayError(message, response.status_code, response.text)


# ---------------------------------------------------------------------------
# Per-request usage: which provider answered and what it cost (routing_log, Phase 4)
# ---------------------------------------------------------------------------
_usage: ContextVar[list[dict] | None] = ContextVar("gateway_usage", default=None)


@contextlib.contextmanager
def track_usage() -> Iterator[list[dict]]:
    """Collect one record per gateway call made inside the block (same thread/task)."""
    records: list[dict] = []
    token = _usage.set(records)
    try:
        yield records
    finally:
        _usage.reset(token)


def _record_usage(feature: str, request_class: str, provider: str | None, cost: Any) -> None:
    records = _usage.get()
    if records is None:
        return
    try:
        cost_usd = float(cost) if cost is not None else None
    except (TypeError, ValueError):
        cost_usd = None
    records.append(
        {
            "feature": feature,
            "request_class": request_class,
            "provider": provider,
            "cost_usd": cost_usd,
        }
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class GatewayClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._auth = {"Authorization": f"Bearer {api_key}"}
        self._timeout = timeout_s
        self._async_transport = async_transport
        self.http = httpx.Client(
            base_url=self.base_url, headers=self._auth, timeout=timeout_s, transport=transport
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "GatewayClient":
        if not settings.gateway_key:
            raise GatewayBadRequest("GATEWAY_KEY is empty in .env")
        return cls(settings.gateway_url, settings.gateway_key, timeout_s=settings.gateway_timeout_s)

    def _async_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._auth,
            timeout=self._timeout,
            transport=self._async_transport,
        )

    @staticmethod
    def _headers(feature: str, idempotency_key: str | None = None) -> dict[str, str]:
        headers = {"X-Feature": feature, "X-Request-Id": str(uuid.uuid4())}
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    @staticmethod
    def _body(request_class: str, messages: list[dict], params: dict) -> dict:
        return {"model": request_class, "messages": messages, **params}

    def close(self) -> None:
        self.http.close()

    # -- interactive -------------------------------------------------------------------
    def chat(
        self, feature: str, request_class: RequestClass, messages: list[dict], **params: Any
    ) -> dict:
        """POST /chat/completions. Returns the OpenAI-format response dict."""
        try:
            response = self.http.post(
                "/chat/completions",
                json=self._body(request_class, messages, params),
                headers=self._headers(feature),
            )
        except httpx.TransportError as exc:  # unreachable or timed out: same as a 503
            raise GatewayUnavailable(f"gateway unreachable: {exc}") from exc
        _raise_for_status(response)
        _record_usage(
            feature,
            request_class,
            response.headers.get("X-Gateway-Provider"),
            response.headers.get("X-Gateway-Cost-USD"),
        )
        return response.json()

    async def achat(
        self, feature: str, request_class: RequestClass, messages: list[dict], **params: Any
    ) -> dict:
        async with self._async_client() as http:
            try:
                response = await http.post(
                    "/chat/completions",
                    json=self._body(request_class, messages, params),
                    headers=self._headers(feature),
                )
            except httpx.TransportError as exc:
                raise GatewayUnavailable(f"gateway unreachable: {exc}") from exc
        _raise_for_status(response)
        _record_usage(
            feature,
            request_class,
            response.headers.get("X-Gateway-Provider"),
            response.headers.get("X-Gateway-Cost-USD"),
        )
        return response.json()

    # -- deferrable --------------------------------------------------------------------
    def submit_job(
        self,
        feature: str,
        request_class: RequestClass,
        messages: list[dict],
        idempotency_key: str,
        **params: Any,
    ) -> str:
        """POST /jobs. Returns the job id (also for a duplicate Idempotency-Key)."""
        try:
            response = self.http.post(
                "/jobs",
                json=self._body(request_class, messages, params),
                headers=self._headers(feature, idempotency_key),
            )
        except httpx.TransportError as exc:
            raise GatewayUnavailable(f"gateway unreachable: {exc}") from exc
        _raise_for_status(response)
        return response.json()["job_id"]

    def wait_for_job(self, job_id: str, poll_s: float = 2, timeout_s: float = 1800) -> dict:
        """Poll GET /jobs/{job_id} until done. Raises GatewayJobFailed on failed/dead."""
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                response = self.http.get(f"/jobs/{job_id}", headers=self._headers("job-poll"))
            except httpx.TransportError as exc:
                raise GatewayUnavailable(f"gateway unreachable: {exc}") from exc
            _raise_for_status(response)
            job = response.json()
            if _job_finished(job_id, job):
                return job
            if time.monotonic() >= deadline:
                raise GatewayTimeout(f"job {job_id} still {job.get('status')} after {timeout_s}s")
            time.sleep(poll_s)

    async def _asubmit_and_wait(
        self,
        http: httpx.AsyncClient,
        job: dict,
        poll_s: float,
        timeout_s: float,
    ) -> dict:
        spec = dict(job)
        feature = spec.pop("feature")
        request_class = spec.pop("request_class")
        messages = spec.pop("messages")
        idempotency_key = spec.pop("idempotency_key")
        try:
            response = await http.post(
                "/jobs",
                json=self._body(request_class, messages, spec),
                headers=self._headers(feature, idempotency_key),
            )
            _raise_for_status(response)
            job_id = response.json()["job_id"]
            deadline = time.monotonic() + timeout_s
            while True:
                response = await http.get(f"/jobs/{job_id}", headers=self._headers(feature))
                _raise_for_status(response)
                finished = response.json()
                if _job_finished(job_id, finished):
                    break
                if time.monotonic() >= deadline:
                    raise GatewayTimeout(f"job {job_id} still {finished.get('status')}")
                await asyncio.sleep(poll_s)
        except httpx.TransportError as exc:
            raise GatewayUnavailable(f"gateway unreachable: {exc}") from exc
        _record_usage(feature, request_class, finished.get("provider"), finished.get("cost_usd"))
        return finished

    async def asubmit_and_wait_many(
        self,
        jobs: list[dict],
        max_in_flight: int = 20,
        poll_s: float = 2,
        timeout_s: float = 1800,
    ) -> list[dict | GatewayError]:
        semaphore = asyncio.Semaphore(max_in_flight)

        async with self._async_client() as http:

            async def one(job: dict) -> dict | GatewayError:
                async with semaphore:
                    try:
                        return await self._asubmit_and_wait(http, job, poll_s, timeout_s)
                    except GatewayUnavailable:
                        raise  # the gateway is down: stop the whole batch
                    except GatewayError as exc:
                        return exc

            return list(await asyncio.gather(*(one(job) for job in jobs)))

    def submit_and_wait_many(
        self,
        jobs: list[dict],
        max_in_flight: int = 20,
        poll_s: float = 2,
        timeout_s: float = 1800,
    ) -> list[dict | GatewayError]:
        """Submit every job (at most max_in_flight at a time) and wait for all of them.

        Each job is {"feature", "request_class", "messages", "idempotency_key", **params}.
        Results come back in input order: the finished job dict, or the GatewayError for
        that job (failed, dead, 400, timeout), so one bad chunk never stops the batch.
        GatewayUnavailable is raised instead, because then nothing else will work either.
        Runs its own event loop: call it from synchronous code, not from inside one.
        """
        if not jobs:
            return []
        return asyncio.run(self.asubmit_and_wait_many(jobs, max_in_flight, poll_s, timeout_s))


def _job_finished(job_id: str, job: dict) -> bool:
    status = job.get("status")
    if status == TERMINAL_OK:
        return True
    if status in TERMINAL_BAD:
        raise GatewayJobFailed(f"job {job_id} {status}: {job.get('error')}", job)
    return False


# ---------------------------------------------------------------------------
# Reading OpenAI-format responses
# ---------------------------------------------------------------------------
def message_of(response: dict) -> dict:
    return response["choices"][0]["message"]


def text_of(response: dict) -> str:
    return (message_of(response).get("content") or "").strip()


def tool_arguments(response: dict) -> str | None:
    """The first tool call's arguments (a JSON string), or None when there is no call."""
    calls = message_of(response).get("tool_calls") or []
    return calls[0]["function"]["arguments"] if calls else None
