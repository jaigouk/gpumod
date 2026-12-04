from typing import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delay_schedule = [1, 2, 4]
        retries = 0
        self.retry_counts[job_id] = 0

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retries
                return True
            except Exception:
                if attempt < 3:
                    delay = delay_schedule[attempt]
                    self.delays.append({"job_id": job_id, "delay": delay})
                    retries += 1

        self.retry_counts[job_id] = retries
        return False