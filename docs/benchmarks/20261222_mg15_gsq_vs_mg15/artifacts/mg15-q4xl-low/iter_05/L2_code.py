from typing import Callable, Any, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[int]] = {}
        self.backoff_delays: Dict[str, List[int]] = self.delays
        self.delay_history: Dict[str, List[int]] = self.delays
        self.retry_delays: Dict[str, List[int]] = self.delays
        self.backoffs: Dict[str, List[int]] = self.delays

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable[..., Any]) -> bool:
        data = self.jobs[job_id]
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])

        delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] += 1
                    self.delays[job_id].append(delays[attempt])
                else:
                    return False
        return False