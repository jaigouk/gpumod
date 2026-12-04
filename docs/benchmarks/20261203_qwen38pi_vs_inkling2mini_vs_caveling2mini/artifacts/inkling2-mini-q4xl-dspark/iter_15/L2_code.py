from typing import Callable, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise ValueError(f"Unknown job_id: {job_id}")

        data = self.jobs[job_id]
        delays = [1, 2, 4]

        self.retry_counts.setdefault(job_id, 0)
        self.recorded_delays.setdefault(job_id, [])

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] += 1
                    self.recorded_delays[job_id].append(delays[attempt])

        return False