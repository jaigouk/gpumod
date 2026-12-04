from typing import Callable, Any, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: List[Dict[str, Any]] = []

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise KeyError(f"Unknown job_id: {job_id!r}")

        data = self.jobs[job_id]
        backoff_delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt >= 3:
                    break
                delay = backoff_delays[attempt]
                self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                self.recorded_delays.append({
                    "job_id": job_id,
                    "attempt": attempt + 1,
                    "delay": delay,
                    "retry_count": self.retry_counts[job_id],
                })

        return False