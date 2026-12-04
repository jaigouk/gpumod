from typing import Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.recorded_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        delays = [1, 2, 4]
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    return False
                delay = delays[attempt]
                self.recorded_delays[job_id].append(delay)
                self.retry_counts[job_id] = attempt + 1

        return False