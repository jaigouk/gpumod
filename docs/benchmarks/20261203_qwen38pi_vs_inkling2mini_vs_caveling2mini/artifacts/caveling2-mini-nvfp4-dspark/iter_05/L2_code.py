from typing import Callable, Dict, List, Tuple


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: List[Tuple[str, int]] = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delays = [1, 2, 4]
        attempts = 0

        while attempts < 4:
            try:
                processor(data)
                self.retry_counts[job_id] = attempts
                return True
            except Exception:
                attempts += 1
                self.retry_counts[job_id] = attempts
                if attempts < 4:
                    delay = delays[attempts - 1]
                    self.recorded_delays.append((job_id, delay))

        return False