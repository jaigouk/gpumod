from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.queue: List[str] = []
        self.retry_counts: Dict[str, int] = {}
        self.retry_history: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[float]] = {}
        self.delays: Dict[str, List[float]] = {}
        self.backoff_delays: Dict[str, List[float]] = {}
        self.retry_attempts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.queue.append(job_id)
        self.retry_counts.setdefault(job_id, 0)
        self.retry_history.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])
        self.delays.setdefault(job_id, [])
        self.backoff_delays.setdefault(job_id, [])
        self.retry_attempts.setdefault(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.retry_history[job_id] = 0
        self.retry_delays[job_id] = []
        self.delays[job_id] = []
        self.backoff_delays[job_id] = []
        self.retry_attempts[job_id] = 0

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 1 * (2 ** attempt)
                    self.retry_counts[job_id] += 1
                    self.retry_history[job_id] += 1
                    self.retry_attempts[job_id] += 1
                    self.retry_delays[job_id].append(delay)
                    self.delays[job_id].append(delay)
                    self.backoff_delays[job_id].append(delay)
                else:
                    return False
        return False