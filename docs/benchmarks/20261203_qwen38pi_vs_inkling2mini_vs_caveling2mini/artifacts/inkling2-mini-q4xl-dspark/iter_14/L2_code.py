from typing import Any, Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delays = [1, 2, 4]
        retry_count = 0
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    break
                delay = delays[attempt]
                retry_count += 1
                self.retry_counts[job_id] = retry_count
                self.recorded_delays[job_id].append(delay)

        return False