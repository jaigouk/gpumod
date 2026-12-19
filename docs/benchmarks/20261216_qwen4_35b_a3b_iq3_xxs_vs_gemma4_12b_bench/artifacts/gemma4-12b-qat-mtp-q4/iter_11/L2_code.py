from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = {
            "data": data,
            "retries": 0,
            "delays": []
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False

        data = job["data"]

        for attempt in range(1, 5):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 4:
                    # Exponential backoff: 2^(0)=1, 2^(1)=2, 2^(2)=4
                    delay = 2 ** (attempt - 1)
                    job["retries"] += 1
                    job["delays"].append(delay)
                else:
                    return False
        return False