from typing import Callable, Dict, List, Any

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        retries = 0
        delays = []

        for _ in range(4):
            try:
                processor(data)
                self._retry_counts[job_id] = retries
                self._delays[job_id] = delays
                return True
            except Exception:
                retries += 1
                if retries <= 3:
                    delays.append(2 ** (retries - 1))

        self._retry_counts[job_id] = retries
        self._delays[job_id] = delays
        return False