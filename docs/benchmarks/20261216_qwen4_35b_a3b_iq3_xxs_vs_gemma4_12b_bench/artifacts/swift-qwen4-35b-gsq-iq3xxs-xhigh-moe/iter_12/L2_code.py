from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BASE_DELAY = 1


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._results[job_id] = False

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

        for attempt in range(MAX_ATTEMPTS):
            try:
                processor(data)
            except Exception:
                self._retry_counts[job_id] = attempt + 1
                if attempt + 1 < MAX_ATTEMPTS:
                    self._delays[job_id].append(float(BASE_DELAY * (2 ** attempt)))
                continue
            self._results[job_id] = True
            return True

        self._results[job_id] = False
        return False

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)