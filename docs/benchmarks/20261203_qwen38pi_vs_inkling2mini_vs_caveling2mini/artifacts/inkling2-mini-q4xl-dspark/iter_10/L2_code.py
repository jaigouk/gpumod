from typing import Any, Callable


class JobQueue:
    def __init__(self) -> None:
        self.jobs: dict[str, dict] = {}
        self.retry_counts: dict[str, int] = {}
        self.recorded_delays: dict[str, list[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        backoff = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                    self.recorded_delays.setdefault(job_id, []).append(backoff[attempt])

        return False