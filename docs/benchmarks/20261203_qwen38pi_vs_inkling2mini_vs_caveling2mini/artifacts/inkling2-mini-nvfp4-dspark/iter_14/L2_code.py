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
        delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                pass

            if attempt == 3:
                return False

            self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
            self.recorded_delays.append({
                "job_id": job_id,
                "delay": delays[attempt],
                "retry_count": self.retry_counts[job_id]
            })

        return False