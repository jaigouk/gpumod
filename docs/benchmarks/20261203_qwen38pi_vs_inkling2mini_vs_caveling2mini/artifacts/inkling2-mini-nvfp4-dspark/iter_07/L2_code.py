from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        backoff = [1, 2, 4]
        delay_log = self.delays.setdefault(job_id, [])
        retries = 0

        for attempt in range(1, 5):
            try:
                processor(data)
                self.retry_counts[job_id] = retries
                return True
            except Exception:
                if attempt == 4:
                    break
                delay_log.append(backoff[attempt - 1])
                retries += 1
                self.retry_counts[job_id] = retries

        return False