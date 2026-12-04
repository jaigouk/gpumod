from typing import Any, Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.backoff_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        delays = [1, 2, 4]  # 1s, 2s, 4s backoff
        retries = 0
        self.backoff_delays.setdefault(job_id, [])

        for attempt in range(4):  # initial attempt + 3 retries
            try:
                processor(data)
                self.retry_counts[job_id] = retries
                return True
            except Exception:
                if attempt < 3:
                    self.backoff_delays[job_id].append(delays[attempt])
                    retries += 1

        self.retry_counts[job_id] = retries
        return False