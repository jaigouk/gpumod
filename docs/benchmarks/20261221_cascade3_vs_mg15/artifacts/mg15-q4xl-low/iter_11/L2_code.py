from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = {
            "job_id": job_id,
            "data": data,
            "retry_count": 0,
            "retries": 0,
            "delays": [],
            "retry_delays": [],
            "attempts": 0,
            "status": "pending",
        }
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        if job_id not in self.jobs:
            return False

        job = self.jobs[job_id]
        data = job["data"]
        max_attempts = 4
        delays = [1, 2, 4]

        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

        for attempt in range(max_attempts):
            job["attempts"] = attempt + 1
            try:
                processor(data)
                job["status"] = "completed"
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = delays[attempt]
                    self.retry_counts[job_id] += 1
                    job["retry_count"] = self.retry_counts[job_id]
                    job["retries"] = self.retry_counts[job_id]
                    self.retry_delays[job_id].append(delay)
                    job["delays"].append(delay)
                    job["retry_delays"] = self.retry_delays[job_id]
                    job["status"] = "retrying"
                else:
                    job["status"] = "failed"

        return False