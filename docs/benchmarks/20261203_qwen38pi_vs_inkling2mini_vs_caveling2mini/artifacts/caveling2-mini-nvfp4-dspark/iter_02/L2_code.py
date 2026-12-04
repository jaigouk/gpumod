from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.recorded_delays = {}

    def add_job(self, job_id, data):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delays = []
        retry_count = 0

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retry_count
                self.recorded_delays[job_id] = delays
                return True
            except Exception:
                if attempt == 3:
                    break
                retry_count += 1
                delays.append(2 ** attempt)

        self.retry_counts[job_id] = retry_count
        self.recorded_delays[job_id] = delays
        return False