from typing import Callable, Dict

def process_job(self, job_id: str, processor: Callable) -> bool:
    data = self.jobs[job_id]
    if not hasattr(self, "retry_counts"):
        self.retry_counts = {}
    if not hasattr(self, "recorded_delays"):
        self.recorded_delays = []

    delays = (1, 2, 4)
    attempts = 0
    while attempts < 4:
        try:
            processor(data)
            return True
        except Exception:
            attempts += 1
            self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
            if attempts < 4:
                self.recorded_delays.append({
                    "job_id": job_id,
                    "delay": delays[attempts - 1],
                    "attempt": attempts,
                })
    return False

JobQueue.process_job = process_job