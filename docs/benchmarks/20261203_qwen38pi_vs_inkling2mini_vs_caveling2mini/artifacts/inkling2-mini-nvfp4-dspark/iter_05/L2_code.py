from typing import Any, Callable, Dict, List

class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        delays: List[int] = []
        retry_count = 0
        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retry_count
                self.retry_delays[job_id] = list(delays)
                return True
            except Exception:
                if attempt == 3:
                    self.retry_counts[job_id] = retry_count
                    self.retry_delays[job_id] = list(delays)
                    return False
                delay = 2 ** attempt
                delays.append(delay)
                retry_count += 1
        return False