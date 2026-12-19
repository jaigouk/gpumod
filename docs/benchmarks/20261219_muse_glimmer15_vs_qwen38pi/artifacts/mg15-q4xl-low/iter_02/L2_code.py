from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}
        self.delays: List[int] = []
        self.backoff_delays: List[int] = []
        self.backoff_history: Dict[str, List[int]] = self.retry_delays

    def add_job(self, job_id: str, data) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        self.retry_counts[job_id] = 0
        self.retry_delays.setdefault(job_id, [])

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    return False
                delay = 2 ** attempt
                self.retry_counts[job_id] += 1
                self.retry_delays[job_id].append(delay)
                self.delays.append(delay)
                self.backoff_delays.append(delay)
        return False