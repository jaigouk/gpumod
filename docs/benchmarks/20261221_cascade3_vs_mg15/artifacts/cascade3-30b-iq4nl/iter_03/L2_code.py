from typing import Callable, Any, Dict

class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = 0
                return True
            except Exception:
                if attempt == 3:
                    return False

                delay = 2 ** attempt
                self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                self.retry_delays.setdefault(job_id, []).append(delay)

        return False