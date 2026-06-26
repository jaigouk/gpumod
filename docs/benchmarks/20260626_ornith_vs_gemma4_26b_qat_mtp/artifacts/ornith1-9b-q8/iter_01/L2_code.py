from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs.get(job_id)
        if data is None:
            raise KeyError(f"Job {job_id} not found")

        delays = [1, 2, 4]
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                result = processor(data)
                self._retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    self._retry_counts[job_id] = attempt + 1
                    self._jobs[job_id] = {**self._jobs[job_id], 'retry_count': attempt + 1, 'delays': delays[:attempt + 1]}
                else:
                    self._retry_counts[job_id] = max_attempts
                    self._jobs[job_id] = {**self._jobs[job_id], 'retry_count': max_attempts, 'delays': delays}
                    return False

        return False