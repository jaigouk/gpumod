from typing import Callable, Dict, List


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_count: Dict[str, int] = {}
        self._delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        retries = self._retry_count.get(job_id, 0)
        delays = self._delays.get(job_id, [])
        backoffs = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                self._retry_count[job_id] = retries
                self._delays[job_id] = delays
                return True
            except Exception:
                if attempt < 3:
                    delays.append(backoffs[attempt])
                    retries += 1

        self._retry_count[job_id] = retries
        self._delays[job_id] = delays
        return False