from typing import Any, Callable, Dict, List, Tuple

class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: List[Tuple[str, float]] = []

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        data = self.jobs[job_id]
        delays = (1.0, 2.0, 4.0)

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < 3:
                    self.recorded_delays.append((job_id, delays[attempt]))
                    self.retry_counts[job_id] = attempt + 1
                else:
                    self.retry_counts[job_id] = 3

        return False