from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple


class JobQueue:
    """Minimal job queue with retry support (no real sleeping)."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # seconds -> 1s, 2s, 4s

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._history: Dict[str, List[Tuple[int, Exception]]] = {}

    # ------------------------------------------------------------------ add
    def add_job(self, job_id: str, data: Any) -> None:
        if job_id in self._jobs:
            raise KeyError(f"job_id {job_id!r} already exists")
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._history[job_id] = []

    # --------------------------------------------------------------- lookup
    def get_data(self, job_id: str) -> Any:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id {job_id!r}")
        return self._jobs[job_id]

    # -------------------------------------------------------- retry tracking
    def retry(self, job_id: str) -> int:
        """Number of retries recorded for `job_id` (0 if unknown / never retried)."""
        return self._retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        """Backoff delays (seconds) that were recorded, in order, without sleeping."""
        return list(self._delays.get(job_id, []))

    def failures(self, job_id: str) -> List[Tuple[int, Exception]]:
        """[(attempt_number, exception), ...] for each failed attempt."""
        return list(self._history.get(job_id, []))

    # ----------------------------------------------------------- processing
    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id {job_id!r}")
        if not callable(processor):
            raise TypeError("processor must be callable")

        data = self._jobs[job_id]

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception as exc:                      # noqa: BLE001
                self._history[job_id].append((attempt, exc))
                if attempt == self.MAX_ATTEMPTS:
                    return False
                delay = self.BACKOFF_BASE * (2 ** (attempt - 1))  # 1, 2, 4
                self._retry_counts[job_id] += 1
                self._delays[job_id].append(delay)
                # No sleeping: the delay is recorded as data only.
                continue
            return True

        return False  # unreachable, kept for clarity

    # ----------------------------------------------------------------- repr
    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<JobQueue jobs={len(self._jobs)} "
            f"retries={dict(self._retry_counts)}>"
        )


if __name__ == "__main__":
    q = JobQueue()
    q.add_job("a", {"n": 1})
    calls = {"n": 0}

    def flaky(data):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("boom")
        return "ok"

    print(q.process_job("a", flaky))       # True
    print(q.retry("a"))                    # 2
    print(q.delays("a"))                   # [1.0, 2.0]

    q.add_job("b", {})
    print(q.process_job("b", lambda d: (_ for _ in ()).throw(ValueError("x"))))  # False
    print(q.retry("b"), q.delays("b"))    # 3 [1.0, 2.0, 4.0]