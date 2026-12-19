from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple


MAX_ATTEMPTS = 4
BACKOFF_BASE = 1.0


class JobQueue:
    """In-memory FIFO job queue with bounded exponential-backoff retries."""

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_base: float = BACKOFF_BASE,
    ) -> None:
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self._data: Dict[str, dict] = {}
        self._pending: Deque[str] = deque()
        self._queued: set = set()
        self._attempts: Dict[str, int] = defaultdict(int)
        self._delays: Dict[str, List[float]] = defaultdict(list)
        self._errors: Dict[str, Tuple[Exception, int]] = {}

    def add_job(self, job_id: str, data: Any) -> str:
        self._data[job_id] = dict(data)
        if job_id not in self._queued:
            self._pending.append(job_id)
            self._queued.add(job_id)
        return job_id

    def retry(self, job_id: str) -> str:
        if job_id not in self._data:
            raise KeyError(job_id)
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._errors.pop(job_id, None)
        if job_id not in self._queued:
            self._pending.append(job_id)
            self._queued.add(job_id)
        return job_id

    def backoff_delay(self, attempt: int) -> float:
        return self.backoff_base * (2 ** (attempt - 1))

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        if job_id not in self._data:
            raise KeyError(job_id)

        while job_id in self._pending:
            self._pending.remove(job_id)
        self._queued.discard(job_id)

        self._attempts[job_id] = 0
        self._delays[job_id] = []

        for attempt in range(1, self.max_attempts + 1):
            self._attempts[job_id] = attempt
            try:
                processor(self._data[job_id])
            except Exception as exc:
                self._errors[job_id] = (exc, attempt)
                if attempt == self.max_attempts:
                    return False
                self._delays[job_id].append(self.backoff_delay(attempt))
                continue
            return True
        return False

    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        return max(self._attempts.get(job_id, 0) - 1, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[Exception]:
        entry = self._errors.get(job_id)
        return entry[0] if entry else None

    def failed_job_ids(self) -> List[str]:
        return [j for j in self._data if self.retry_count(j) and j in self._errors]

    def pending_ids(self) -> List[str]:
        return list(self._pending)

    def data(self, job_id: str) -> dict:
        if job_id not in self._data:
            raise KeyError(job_id)
        return dict(self._data[job_id])