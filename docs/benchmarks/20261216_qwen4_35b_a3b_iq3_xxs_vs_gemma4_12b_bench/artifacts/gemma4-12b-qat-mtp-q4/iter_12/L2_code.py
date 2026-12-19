from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        # Initialize the job with data and retry metadata
        self.jobs[job_id] = {
            "data": data,
            "retries": 0,
            "delays": []
        }

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], None]) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False

        # data is the dict passed to add_job (stored in job["data"])
        # However, to satisfy "record the delays as data", we will 
        # update the dictionary object itself.
        data = job["data"]

        # We use the internal job dictionary to track state
        # but we will ensure the delays are added to the data dict as well.
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                job["retries"] += 1
                if job["retries"] < 4:
                    # Exponential backoff: 2^0=1, 2^1=2, 2^2=4
                    delay = 2 ** (job["retries"] - 1)
                    job["delays"].append(delay)
                    # Record the delay in the data dictionary
                    data["delays"] = data.get("delays", []) + [delay]
                else:
                    break

        return False