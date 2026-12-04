from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]

        max_attempts = 4
        backoff = [1, 2, 4]

        self.retry_counts[job_id] = 0
        self.delays[job_id] = []

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    self.retry_counts[job_id] += 1
                    self.delays[job_id].append(backoff[attempt])

        return False