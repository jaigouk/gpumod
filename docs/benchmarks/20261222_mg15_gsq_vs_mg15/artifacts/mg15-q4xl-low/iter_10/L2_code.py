from typing import Callable, Any, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[float]] = {}
        self.delays: Dict[str, List[float]] = self.retry_delays
        self.backoff_delays: Dict[str, List[float]] = self.retry_delays

    def add_job(self, job_id: str, data: Any = None) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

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
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] += 1
                    self.retry_delays[job_id].append(delays[attempt])
        return False