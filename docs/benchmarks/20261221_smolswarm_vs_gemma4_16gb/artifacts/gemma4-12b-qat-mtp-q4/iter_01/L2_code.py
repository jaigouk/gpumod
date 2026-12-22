from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = {
            "data": data,
            "retry_count": 0
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job_record = self.jobs[job_id]
        data = job_record["data"]

        if "delays" not in data:
            data["delays"] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    # attempt 0 -> delay 1 (2^0)
                    # attempt 1 -> delay 2 (2^1)
                    # attempt 2 -> delay 4 (2^2)
                    delay = 2 ** attempt
                    data["delays"].append(delay)
                    job_record["retry_count"] += 1
                else:
                    return False
        return False