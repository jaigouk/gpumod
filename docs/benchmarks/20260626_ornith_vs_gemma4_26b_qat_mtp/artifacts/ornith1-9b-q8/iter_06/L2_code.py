from typing import Callable, Dict, Set, Any, Optional


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._completed: Set[str] = set()
        self._retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        if job_id in self._completed:
            raise ValueError(f"Job {job_id} has already been processed")
        self._jobs[job_id] = {"data": data, "retry_count": 0, "delays": []}
        self._completed.add(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._completed:
            raise ValueError(f"Job {job_id} not found in queue")

        job = self._jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(job["data"])
                return True
            except Exception:
                if attempt < len(delays):
                    job["delays"].append(delays[attempt])
                job["retry_count"] = attempt + 1

        return False