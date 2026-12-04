from typing import Any, Callable, Dict


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job with id '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        attempt = 0

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                if attempt == max_attempts - 1:
                    # Last attempt failed, no more retries
                    self._retry_counts[job_id] = attempt
                    return False
                # Record the backoff delay before next retry
                delay = 2 ** attempt  # 1s, 2s, 4s for attempts 0, 1, 2
                self._backoff_delays[job_id].append(delay)
                self._retry_counts[job_id] = attempt + 1
                attempt += 1

        return False