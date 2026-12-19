from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}
        self._backoff_delays: list[float] = [1.0, 2.0, 4.0]

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job '{job_id}' not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = self._backoff_delays[attempt]
                    # Record the delay as data instead of sleeping
                    self._retry_counts[job_id] = attempt + 1
                    # Store the recorded delays for this job
                    if not hasattr(self, '_recorded_delays'):
                        self._recorded_delays: dict[str, list[float]] = {}
                    if job_id not in self._recorded_delays:
                        self._recorded_delays[job_id] = []
                    self._recorded_delays[job_id].append(delay)

        return False