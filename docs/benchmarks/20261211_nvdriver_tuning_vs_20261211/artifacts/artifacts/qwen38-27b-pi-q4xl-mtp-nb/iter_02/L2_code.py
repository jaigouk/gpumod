from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}
        self._recorded_delays: dict[str, list[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        delays = [1.0, 2.0, 4.0]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = delays[attempt]
                    self._retry_counts[job_id] += 1
                    self._recorded_delays[job_id].append(delay)
                else:
                    self._retry_counts[job_id] += 1

        return False