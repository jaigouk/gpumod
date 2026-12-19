from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BACKOFF_BASE_SECONDS = 1


class JobQueue:
    """In-memory job queue with retry tracking (no real sleeping)."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, List[BaseException]] = {}
        self._succeeded: Dict[str, bool] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id}")

        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []

        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except BaseException as exc:
                self._errors[job_id].append(exc)
                if attempt >= MAX_ATTEMPTS:
                    self._succeeded[job_id] = False
                    return False
                self._delays[job_id].append(
                    BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                )
            else:
                self._succeeded[job_id] = True
                return True

        self._succeeded[job_id] = False
        return False

    def retry(self, job_id: str, processor: Callable) -> bool:
        return self.process_job(job_id, processor)

    def retry_count(self, job_id: str) -> int:
        return max(self._attempts.get(job_id, 0) - 1, 0)

    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def errors(self, job_id: str) -> List[BaseException]:
        return list(self._errors.get(job_id, []))

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._succeeded.get(job_id)

    def pending(self) -> List[str]:
        return [jid for jid in self._jobs if jid not in self._succeeded]