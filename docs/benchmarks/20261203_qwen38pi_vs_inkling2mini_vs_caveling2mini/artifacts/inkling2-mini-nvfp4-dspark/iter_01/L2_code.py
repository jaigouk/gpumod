from typing import Callable


class JobQueue:
    def __init__(self) -> None:
        self.jobs = {}
        self.retry_counts = {}
        self.recorded_delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        backoff = [1, 2, 4]
        retry_count = 0
        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retry_count
                return True
            except Exception:
                if attempt == 3:
                    break
                delay = backoff[attempt]
                self.recorded_delays.append({"job_id": job_id, "delay": delay})
                retry_count += 1
        self.retry_counts[job_id] = retry_count
        return False