from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}
        self._delays_recorded: dict[str, list[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays_recorded[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job with id '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        backoff_delays = [1.0, 2.0, 4.0]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the delay without actually sleeping
                    self._delays_recorded[job_id].append(backoff_delays[attempt])
                    self._retry_counts[job_id] += 1
                else:
                    break

        return False