from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: list = []
        self.delays: list = self.retry_delays
        self.backoff_delays: list = self.retry_delays

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = {
            "job_id": job_id,
            "data": data,
            "retries": 0,
            "retry_count": 0,
            "attempts": 0,
            "delays": [],
            "status": "pending",
        }
        self.retry_counts.setdefault(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job = self.jobs[job_id]
        data = job.get("data") if isinstance(job, dict) else job
        self.retry_counts[job_id] = 0
        if isinstance(job, dict):
            job["retries"] = 0
            job["retry_count"] = 0
            job["attempts"] = 0
            job["delays"] = []
            job["status"] = "processing"

        for attempt in range(4):
            if isinstance(job, dict):
                job["attempts"] = attempt + 1
            try:
                processor(data)
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt  # 1, 2, 4
                    self.retry_counts[job_id] += 1
                    self.retry_delays.append(delay)
                    if isinstance(job, dict):
                        job["retries"] = self.retry_counts[job_id]
                        job["retry_count"] = self.retry_counts[job_id]
                        job["delays"].append(delay)
                        job["last_delay"] = delay
                    continue
                if isinstance(job, dict):
                    job["status"] = "failed"
                return False

            if isinstance(job, dict):
                job["status"] = "completed"
            return True

        return False