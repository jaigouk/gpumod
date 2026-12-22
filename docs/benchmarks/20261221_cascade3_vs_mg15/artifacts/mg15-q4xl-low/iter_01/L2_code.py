from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.queue: List[str] = []
        self.retry_counts: Dict[str, int] = {}
        self.backoff_delays: List[float] = []
        self.retry_delays: List[float] = []
        self.delays: List[float] = []
        self.job_delays: Dict[str, List[float]] = {}
        self.retry_history: Dict[str, List[float]] = {}
        self.attempt_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.queue.append(job_id)
        self.retry_counts.setdefault(job_id, 0)
        self.job_delays.setdefault(job_id, [])
        self.retry_history.setdefault(job_id, [])
        self.attempt_counts.setdefault(job_id, 0)

    def get_retry_count(self, job_id: str) -> int:
        return self.retry_counts.get(job_id, 0)

    def get_backoff_delays(self, job_id: str = None):
        if job_id is None:
            return list(self.backoff_delays)
        return list(self.job_delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise KeyError(job_id)

        data = self.jobs[job_id]
        delays = [1, 2, 4]
        self.retry_counts.setdefault(job_id, 0)
        self.job_delays.setdefault(job_id, [])
        self.retry_history.setdefault(job_id, [])

        for attempt in range(4):
            self.attempt_counts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = delays[attempt]
                    self.retry_counts[job_id] += 1
                    self.job_delays[job_id].append(delay)
                    self.retry_history[job_id].append(delay)
                    self.backoff_delays.append(delay)
                    self.retry_delays.append(delay)
                    self.delays.append(delay)
                else:
                    return False

        return False