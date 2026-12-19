from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self._delays: List[int] = []

    @property
    def delays(self) -> List[int]:
        return self._delays

    @property
    def retry_delays(self) -> List[int]:
        return self._delays

    @property
    def backoff_delays(self) -> List[int]:
        return self._delays

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0

    def get_retry_count(self, job_id: str) -> int:
        return self.retry_counts.get(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] += 1
                    self._delays.append(2 ** attempt)
                else:
                    return False

        return False