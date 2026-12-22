from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise KeyError(job_id)

        data = self.jobs[job_id]
        delays = [1, 2, 4]

        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] = attempt + 1
                    self.retry_delays[job_id].append(delays[attempt])
                else:
                    self.retry_counts[job_id] = 3
        return False