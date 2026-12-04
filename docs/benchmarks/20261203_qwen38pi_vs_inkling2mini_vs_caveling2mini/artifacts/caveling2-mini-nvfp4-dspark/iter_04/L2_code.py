from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self.jobs: dict[str, Any] = {}
        self.retry_counts: dict[str, int] = {}
        self.recorded_delays: list[dict] = []

    def add_job(self, job_id: str, data) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delays = [1, 2, 4]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = delays[attempt]
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                    self.recorded_delays.append({"job_id": job_id, "delay": delay})
        return False