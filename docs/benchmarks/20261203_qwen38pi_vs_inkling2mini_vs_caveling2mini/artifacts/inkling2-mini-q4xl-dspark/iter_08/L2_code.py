from typing import Callable, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delays: List[int] = []
        retries = 0
        self.retry_delays[job_id] = delays
        self.retry_counts[job_id] = 0

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retries
                return True
            except Exception:
                if attempt == 3:
                    return False
                delay = 2 ** attempt
                delays.append(delay)
                retries += 1
                self.retry_counts[job_id] = retries

        return False