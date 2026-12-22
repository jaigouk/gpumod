from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retries: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}
        self.delays: Dict[str, List[int]] = {}
        self.retry_history: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retries.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])
        self.delays.setdefault(job_id, [])
        self.retry_history.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        delays = [1, 2, 4]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = delays[attempt]
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                    self.retries[job_id] = self.retry_counts[job_id]
                    self.retry_delays.setdefault(job_id, []).append(delay)
                    self.delays.setdefault(job_id, []).append(delay)
                    self.retry_history.setdefault(job_id, []).append(delay)
                else:
                    return False
        return False