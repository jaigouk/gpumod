from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = {
            "data": data,
            "retry_count": 0,
            "delays": []
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job_entry = self.jobs[job_id]
        data = job_entry["data"]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    # Calculate exponential backoff: 1s (2^0), 2s (2^1), 4s (2^2)
                    delay = 2 ** attempt
                    job_entry["retry_count"] = attempt + 1
                    job_entry["delays"].append(delay)
                else:
                    job_entry["retry_count"] = 4
                    return False
        return False