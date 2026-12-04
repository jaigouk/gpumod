from typing import Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delay_schedule = [1, 2, 4]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    break
                self.retry_counts[job_id] += 1
                self.recorded_delays[job_id].append(delay_schedule[attempt])
        return False