from typing import Callable, Any, Dict


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.queue: Dict[str, Any] = self.jobs
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, list] = {}
        self.backoff_delays: Dict[str, list] = self.delays
        self.retry_delays: Dict[str, list] = self.delays
        self.recorded_delays: Dict[str, list] = self.delays
        self.attempts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Any = None) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])
        self.attempts.setdefault(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        delays = [1, 2, 4]
        retry_count = 0
        self.delays.setdefault(job_id, [])
        self.retry_counts.setdefault(job_id, 0)

        for attempt in range(4):
            self.attempts[job_id] = attempt + 1
            try:
                processor(data)
                self.retry_counts[job_id] = retry_count
                return True
            except Exception:
                if attempt < 3:
                    retry_count += 1
                    self.retry_counts[job_id] = retry_count
                    self.delays[job_id].append(delays[attempt])

        self.retry_counts[job_id] = retry_count
        return False