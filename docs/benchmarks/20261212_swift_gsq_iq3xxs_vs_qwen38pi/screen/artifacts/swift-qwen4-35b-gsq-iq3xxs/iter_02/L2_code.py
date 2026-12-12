from typing import Callable, Dict, List, Optional


class JobQueue:
    MAX_ATTEMPTS = 4
    BACKOFF_DELAYS = (1.0, 2.0, 4.0)  # seconds, applied between attempts

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError("unknown job_id: {!r}".format(job_id))

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                self._retry_counts[job_id] = attempt - 1
                if attempt == self.MAX_ATTEMPTS:
                    self._results[job_id] = False
                    return False
                self._delays[job_id].append(self.BACKOFF_DELAYS[attempt - 1])
            else:
                self._retry_counts[job_id] = attempt - 1
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False

    def retry(self, job_id: str, processor: Callable) -> bool:
        return self.process_job(job_id, processor)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def last_result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)