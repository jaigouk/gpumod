"""Job queue with bounded retries and recorded (never executed) exponential backoff."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

MAX_ATTEMPTS = 4
BACKOFF_BASE = 1.0
BACKOFF_DELAYS: Tuple[float, float, float] = (1.0, 2.0, 4.0)

Processor = Callable[[Dict[str, Any]], Any]


@dataclass
class JobRecord:
    job_id: str
    data: Dict[str, Any]
    attempts: int = 0
    retries: int = 0
    delays: List[float] = field(default_factory=list)
    succeeded: Optional[bool] = None
    last_error: Optional[BaseException] = None
    error_types: List[str] = field(default_factory=list)


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, JobRecord] = {}

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = JobRecord(job_id=job_id, data=data)

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def record(self, job_id: str) -> JobRecord:
        return self._jobs[job_id]

    def retry_count(self, job_id: str) -> int:
        return self._jobs[job_id].retries

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._jobs[job_id].delays)

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def process_job(self, job_id: str, processor: Processor) -> bool:
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(f"unknown job_id: {job_id!r}")
        if not callable(processor):
            raise TypeError("processor must be callable")

        record.attempts = 0
        record.retries = 0
        record.delays = []
        record.error_types = []
        record.succeeded = None

        for attempt in range(MAX_ATTEMPTS):
            record.attempts = attempt + 1
            try:
                processor(record.data)
            except Exception as exc:
                record.last_error = exc
                record.error_types.append(type(exc).__name__)
                if attempt < MAX_ATTEMPTS - 1:
                    record.retries += 1
                    record.delays.append(BACKOFF_DELAYS[attempt])
                continue

            record.succeeded = True
            record.last_error = None
            return True

        record.succeeded = False
        return False