from typing import Any, Callable


class JobQueue:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._retry_counts: dict[str, int] = {}
        self._backoff_delays: list[float] = [1.0, 2.0, 4.0]

    def add_job(self, job_id: str, data: dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")

        data = self._jobs[job_id]
        max_attempts = 4
        attempt = 0

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempt += 1
                if attempt >= max_attempts:
                    break
                # Record the backoff delay (do not actually sleep)
                self._retry_counts[job_id] = attempt
                # The delay would be self._backoff_delays[attempt - 1], but we just track it
                # We store the delays as data in a separate structure or update retry count
        return False