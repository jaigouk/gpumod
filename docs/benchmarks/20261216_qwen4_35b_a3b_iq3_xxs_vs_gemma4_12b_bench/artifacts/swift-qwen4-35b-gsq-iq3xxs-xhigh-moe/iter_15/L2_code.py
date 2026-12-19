from typing import Any, Callable, Dict, List, Optional

__all__ = ["JobQueue"]


class JobQueue:
    """In-memory job queue with bounded, non-blocking retries."""

    MAX_ATTEMPTS = 4      # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0      # seconds, doubled on each retry -> 1, 2, 4

    def __init__(self) -> None:
        self._data: Dict[str, dict] = {}
        self._retries: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, List[BaseException]] = {}
        self._results: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> None:
        self._data[job_id] = data
        self._retries[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []
        self._results[job_id] = None

    # ------------------------------------------------------------------
    def _delay_for(self, retry_index: int) -> float:
        """retry_index is 0-based: 0 -> 1s, 1 -> 2s, 2 -> 4s."""
        return self.BASE_DELAY * (2 ** retry_index)

    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run `processor(data)` with up to 4 total attempts.

        Returns True on the first attempt that succeeds, False if all 4
        attempts raise. Delays are recorded, never slept.
        """
        if job_id not in self._data:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._data[job_id]
        last_error: Optional[BaseException] = None

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                self._results[job_id] = processor(data)
                return True
            except Exception as exc:  # noqa: BLE001 - processor is untrusted
                last_error = exc
                self._errors[job_id].append(exc)
                if attempt < self.MAX_ATTEMPTS:
                    self._delays[job_id].append(self._delay_for(attempt - 1))
                    self._retries[job_id] = attempt  # retries used so far

        self._retries[job_id] = self.MAX_ATTEMPTS - 1
        self._last_error = last_error
        return False

    # ------------------------------------------------------------------
    def retry_count(self, job_id: str) -> int:
        return self._retries.get(job_id, 0)

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def errors(self, job_id: str) -> List[BaseException]:
        return list(self._errors.get(job_id, []))

    def result(self, job_id: str) -> Any:
        return self._results.get(job_id)