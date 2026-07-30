from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data.copy()

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job_data = self.jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]
        attempt = 0
        recorded_delays = []

        while attempt < max_attempts:
            try:
                processor(job_data)
                return True
            except Exception:
                recorded_delays.append(delays[attempt])
                attempt += 1

        job_data["delays"] = recorded_delays
        job_data["retry_count"] = attempt
        return False