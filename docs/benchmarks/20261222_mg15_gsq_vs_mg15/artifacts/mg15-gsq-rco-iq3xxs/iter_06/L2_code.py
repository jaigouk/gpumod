from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.retry_counts: dict[str, int] = {}
        self.retry_delays: dict[str, list[int]] = {}
        self.delays: list[int] = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < 3:
                    delay = delays[attempt]
                    self.retry_counts[job_id] = attempt + 1
                    self.retry_delays.setdefault(job_id, []).append(delay)
                    self.delays.append(delay)
                else:
                    self.retry_counts[job_id] = attempt
        return False