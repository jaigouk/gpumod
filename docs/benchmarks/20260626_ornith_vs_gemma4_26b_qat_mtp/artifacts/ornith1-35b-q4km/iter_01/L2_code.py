from typing import Callable

class JobQueue:
    def __init__(self):
        self._jobs = {}

    def add_job(self, job_id: str, data: dict):
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs.get(job_id)
        if data is None:
            raise KeyError(f"Job '{job_id}' not in queue")

        recorded_delays = []
        for attempt in range(1, 5):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 4:
                    recorded_delays.append(2 ** (attempt - 1))

        data["delays"] = recorded_delays
        data["retry_count"] = len(recorded_delays)
        return False