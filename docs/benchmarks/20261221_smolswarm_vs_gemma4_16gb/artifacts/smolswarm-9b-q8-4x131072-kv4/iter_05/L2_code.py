from typing import Any, Callable, Dict


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        max_attempts = 4
        backoff = [1, 2, 4]

        for attempt in range(max_attempts):
            if attempt > 0:
                delay = backoff[attempt - 1]
                self.delays[job_id].append(delay)

            try:
                data = self.jobs[job_id]
                processor(data)
                self.retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    self.retry_counts[job_id] = attempt + 1
                else:
                    self.retry_counts[job_id] = attempt
                    return False