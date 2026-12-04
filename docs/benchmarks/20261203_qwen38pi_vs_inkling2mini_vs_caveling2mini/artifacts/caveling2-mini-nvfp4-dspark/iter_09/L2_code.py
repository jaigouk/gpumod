from typing import Callable, Dict, Any, List, Tuple


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: List[Tuple[str, int]] = []

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        retry_count = 0

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retry_count
                return True
            except Exception:
                if attempt == 3:
                    break
                delay = 2 ** attempt
                self.delays.append((job_id, delay))
                retry_count += 1

        self.retry_counts[job_id] = retry_count
        return False