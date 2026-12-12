from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BASE_DELAY = 1.0


class JobQueue:
    """Simple job queue with bounded retry and recorded exponential backoff."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._succeeded: Dict[str, bool] = {}
        self._results: Dict[str, Any] = {}

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = dict(data)
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._succeeded[job_id] = False
        self._results[job_id] = None

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Run `processor(data)` with up to 4 total attempts.

        Backoff delays (1s, 2s, 4s) are computed and recorded, never slept.
        Returns True on first success, False if every attempt raised.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        delays: List[float] = []
        attempts = 0
        result: Any = None
        ok = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            attempts = attempt
            try:
                result = processor(data)
                ok = True
                break
            except Exception:
                if attempt < MAX_ATTEMPTS:
                    delays.append(BASE_DELAY * (2 ** (attempt - 1)))

        self._attempts[job_id] = attempts
        self._delays[job_id] = delays
        self._succeeded[job_id] = ok
        self._results[job_id] = result if ok else None
        return ok

    # ------------------------------------------------------- introspection

    def retry_count(self, job_id: str) -> int:
        """Number of attempts made for this job (1 == succeeded immediately)."""
        return self._attempts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        """Backoff delays that would have been slept, in seconds."""
        return list(self._delays.get(job_id, []))

    def total_delay(self, job_id: str) -> float:
        return sum(self.recorded_delays(job_id))

    def succeeded(self, job_id: str) -> bool:
        return bool(self._succeeded.get(job_id, False))

    def result(self, job_id: str) -> Any:
        return self._results.get(job_id)

    def data(self, job_id: str) -> Dict[str, Any]:
        return dict(self._jobs[job_id])

    def job_ids(self) -> List[str]:
        return list(self._jobs)