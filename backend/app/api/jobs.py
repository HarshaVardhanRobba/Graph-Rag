"""3A.5: background ingest jobs.

Jobs live in memory, so they vanish on restart and aren't shared between API processes.
Only one ingest runs at a time: a second request while one is active gets a 409 (the
spec noted nothing stopped two running at once).
"""

import threading
import uuid

from backend.app.api.models import IngestJob, IngestRequest

MAX_LOG_LINES = 500


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, IngestJob] = {}
        self._lock = threading.Lock()

    def start(self, request: IngestRequest) -> IngestJob | None:
        """A new queued job, or None if another ingest is still active."""
        with self._lock:
            if any(
                job.status in ("queued", "fetching", "ingesting") for job in self._jobs.values()
            ):
                return None
            job = IngestJob(job_id=uuid.uuid4().hex[:12], status="queued", query=request.query)
            self._jobs[job.job_id] = job
            return job

    def get(self, job_id: str) -> IngestJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def update(self, job_id: str, **changes) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for name, value in changes.items():
                setattr(job, name, value)

    def log(self, job_id: str, line: str) -> None:
        with self._lock:
            lines = self._jobs[job_id].log
            lines.append(line)
            del lines[:-MAX_LOG_LINES]
