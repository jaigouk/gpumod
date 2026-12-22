from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.job_retry_counts: Dict[str, int] = self.retry_counts
        self.retry_delays: Dict[str, List[int]] = {}
        self.job_retry_delays: Dict[str, List[int]] = self.retry_delays
        self.delays: Dict[str, List[int]] = self.retry_delays
        self.backoff_delays: Dict[str, List[int]] = self.retry_delays

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] += 1
                    self.retry_delays[job_id].append(2 ** attempt)
                else:
                    return False
        return False