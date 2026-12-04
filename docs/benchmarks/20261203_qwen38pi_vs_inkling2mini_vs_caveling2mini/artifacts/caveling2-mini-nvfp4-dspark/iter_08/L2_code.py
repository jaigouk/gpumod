from typing import Callable, Dict


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self.retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        backoff_delays = (1, 2, 4)

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                if attempt < 3:
                    self.recorded_delays.append(backoff_delays[attempt])

        return False