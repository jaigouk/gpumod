import time
from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[float]] = {}
        self.retry_delays: Dict[str, List[float]] = self.delays
        self.backoff_delays: Dict[str, List[float]] = self.delays
        self.retry_history: List[Dict[str, Any]] = []

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        max_attempts = 4
        backoff_delays = [1, 2, 4]

        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])

        for attempt in range(max_attempts):
            try:
                processor(data)
                self.retry_counts[job_id] = attempt
                self.retry_history.append({
                    "job_id": job_id,
                    "attempt": attempt + 1,
                    "success": True,
                    "retry_count": attempt,
                    "delays": list(self.delays[job_id]),
                })
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = backoff_delays[attempt]
                    self.delays[job_id].append(delay)
                    self.retry_counts[job_id] = attempt + 1
                    self.retry_history.append({
                        "job_id": job_id,
                        "attempt": attempt + 1,
                        "success": False,
                        "retry_count": attempt + 1,
                        "delay": delay,
                        "delays": list(self.delays[job_id]),
                    })
                else:
                    self.retry_counts[job_id] = max_attempts - 1
                    self.retry_history.append({
                        "job_id": job_id,
                        "attempt": attempt + 1,
                        "success": False,
                        "retry_count": max_attempts - 1,
                        "delays": list(self.delays[job_id]),
                    })

        return False