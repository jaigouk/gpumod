from typing import Callable, Dict, Any, Optional
import threading


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            self._jobs[job_id] = data
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        max_attempts = 4
        delays = [1, 2, 4]  # seconds, recorded but not slept

        with self._lock:
            data = self._jobs.get(job_id)
            if data is None:
                raise KeyError(f"Job {job_id} not found in queue")

        for attempt in range(max_attempts):
            try:
                processor(data)
                with self._lock:
                    self._retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < len(delays):
                    with self._lock:
                        self._retry_counts[job_id] = attempt + 1
                else:
                    with self._lock:
                        self._retry_counts[job_id] = max_attempts
                break

        return False