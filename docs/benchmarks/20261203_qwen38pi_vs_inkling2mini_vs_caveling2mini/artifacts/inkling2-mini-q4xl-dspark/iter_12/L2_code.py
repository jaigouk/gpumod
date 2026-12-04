from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        max_attempts = 4
        backoff_delays = [1, 2, 4]
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

        attempt = 0
        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempt += 1
                if attempt < max_attempts:
                    self._retry_counts[job_id] = attempt
                    self._recorded_delays[job_id].append(backoff_delays[attempt - 1])
        return False

    def get_retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def get_recorded_delays(self, job_id: str) -> List[int]:
        return list(self._recorded_delays.get(job_id, []))