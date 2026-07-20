from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = {
            "data": data,
            "retries": 0
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs[job_id]
        data = job["data"]
        backoff_schedule = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = backoff_schedule[attempt]
                    if "delays" not in data:
                        data["delays"] = []
                    data["delays"].append(delay)
                    job["retries"] += 1
                else:
                    return False
        return False