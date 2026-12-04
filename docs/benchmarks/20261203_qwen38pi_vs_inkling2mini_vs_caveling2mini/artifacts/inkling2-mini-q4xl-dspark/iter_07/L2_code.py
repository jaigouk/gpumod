from typing import Any, Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.recorded_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        data = self.jobs[job_id]
        delays = [1, 2, 4]
        for attempt in range(1, 5):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 4:
                    return False
                delay = delays[attempt - 1]
                self.retry_counts[job_id] += 1
                self.recorded_delays[job_id].append(delay)
        return False