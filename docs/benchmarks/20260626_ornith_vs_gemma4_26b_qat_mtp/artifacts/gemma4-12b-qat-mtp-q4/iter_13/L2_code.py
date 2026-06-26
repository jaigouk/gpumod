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

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    job_record["retry_count"] += 1
                    # Exponential backoff: 2^(1-1)=1, 2^(2-1)=2, 2^(3-1)=4
                    delay = 2 ** (job_record["retry_count"] - 1)
                    data["next_delay"] = delay
                else:
                    break
        return False