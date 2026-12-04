from typing import Any, Callable, Dict, List


class JobQueue:
    MAX_ATTEMPTS = 4
    RETRY_DELAYS = (1, 2, 4)

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(job_id)

        data = self._jobs[job_id]
        retry_count = 0
        recorded_delays: List[int] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
                self.retry_counts[job_id] = retry_count
                self.delays[job_id] = list(recorded_delays)
                return True
            except Exception:
                if attempt >= self.MAX_ATTEMPTS:
                    break
                recorded_delays.append(self.RETRY_DELAYS[attempt - 1])
                retry_count += 1

        self.retry_counts[job_id] = retry_count
        self.delays[job_id] = list(recorded_delays)
        return False