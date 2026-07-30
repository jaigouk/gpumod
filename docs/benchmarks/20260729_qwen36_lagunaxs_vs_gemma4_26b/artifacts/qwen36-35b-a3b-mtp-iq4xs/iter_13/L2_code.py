from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job_data = self.jobs[job_id]
        job_data.setdefault("delays", [])
        job_data.setdefault("retry_count", 0)

        for attempt in range(4):
            try:
                processor(job_data)
                return True
            except Exception:
                if attempt == 3:
                    return False
                delay = 2 ** attempt
                job_data["delays"].append(delay)
                job_data["retry_count"] += 1
        return False